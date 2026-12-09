"""4-bit NF4 quantization (QLoRA) from scratch: quantizer, Triton dequant kernel,
and a 4-bit Linear layer that plugs into PEFT and the patcher.

NF4 ("NormalFloat 4"): pretrained weights are roughly normally distributed, so
instead of 16 evenly spaced levels, NF4 uses the 16 quantiles of a normal
distribution (scaled to [-1, 1]). Each block of 64 weights stores one fp32
scale (absmax) and 64 x 4-bit codes, two codes per byte.

Memory per weight: 4 bits + 32/64 bits (absmax) = 4.5 bits vs 16 for bf16.
Packing layout matches bitsandbytes: first weight in the high nibble.
"""
import torch
import triton
import triton.language as tl
from torch import nn

from .kernels._device import triton_ok

NF4_CODE = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
])
BLOCKSIZE = 64


def quantize_nf4(W: torch.Tensor, blocksize: int = BLOCKSIZE):
    """W (any shape, numel % blocksize == 0) -> (packed uint8 [numel/2], absmax fp32 [numel/blocksize])."""
    flat = W.detach().float().reshape(-1)
    assert flat.numel() % blocksize == 0, f"numel must be a multiple of {blocksize}"
    blocks = flat.view(-1, blocksize)
    absmax = blocks.abs().amax(dim=1)
    normed = blocks / absmax.clamp(min=1e-12)[:, None]
    code = NF4_CODE.to(flat.device)
    mids = (code[1:] + code[:-1]) / 2                      # nearest level = bucket between midpoints
    idx = torch.bucketize(normed.reshape(-1), mids).to(torch.uint8)
    packed = (idx[0::2] << 4) | idx[1::2]
    return packed, absmax


def dequantize_nf4_reference(packed, absmax, shape, dtype=torch.float32, blocksize: int = BLOCKSIZE):
    code = NF4_CODE.to(packed.device)
    idx = torch.stack([packed >> 4, packed & 15], dim=1).reshape(-1).long()
    vals = code[idx].view(-1, blocksize) * absmax[:, None]
    return vals.reshape(shape).to(dtype)


@triton.jit
def _dequant_nf4(PACKED, ABSMAX, CODE, OUT, n_bytes, BLOCKSIZE: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)      # byte index
    mask = offs < n_bytes
    b = tl.load(PACKED + offs, mask=mask, other=0).to(tl.int32)
    hi = b >> 4
    lo = b & 15
    scale = tl.load(ABSMAX + (offs * 2) // BLOCKSIZE, mask=mask, other=0.0)
    v_hi = tl.load(CODE + hi, mask=mask, other=0.0) * scale     # 16-entry table, stays in cache
    v_lo = tl.load(CODE + lo, mask=mask, other=0.0) * scale
    tl.store(OUT + offs * 2, v_hi.to(OUT.dtype.element_ty), mask=mask)
    tl.store(OUT + offs * 2 + 1, v_lo.to(OUT.dtype.element_ty), mask=mask)


_CODE_CACHE = {}


def dequantize_nf4(packed, absmax, shape, dtype=torch.bfloat16, blocksize: int = BLOCKSIZE):
    """Triton dequant: packed uint8 + absmax -> dense tensor of `shape` in `dtype`."""
    if not triton_ok(packed):                                  # CPU without interpreter: plain torch
        return dequantize_nf4_reference(packed, absmax, shape, dtype, blocksize)
    dev = packed.device
    code = _CODE_CACHE.get(dev)
    if code is None:
        code = _CODE_CACHE[dev] = NF4_CODE.to(dev)
    out = torch.empty(shape, dtype=dtype, device=dev)
    n = packed.numel()
    BLOCK = 1024
    _dequant_nf4[(triton.cdiv(n, BLOCK),)](packed, absmax, code, out, n, BLOCKSIZE=blocksize, BLOCK=BLOCK)
    return out


class _Linear4bitFn(torch.autograd.Function):
    """y = x @ W.T + b with W dequantized on the fly - never stored for backward."""

    @staticmethod
    def forward(ctx, x, layer):
        W = layer.finch_dequantize(x.dtype)
        y = x @ W.t()
        ctx.layer = layer
        return y

    @staticmethod
    def backward(ctx, dy):
        W = ctx.layer.finch_dequantize(dy.dtype)            # dequantize again: memory > compute
        return dy @ W, None


class Linear4bit(nn.Linear):
    """Frozen NF4 linear. Subclasses nn.Linear so PEFT can wrap it with LoRA.

    `weight` holds the packed uint8 codes (frozen); the real weight is produced by
    `finch_dequantize(dtype)` only for the duration of a matmul.
    """

    def __init__(self, linear: nn.Linear, blocksize: int = BLOCKSIZE):
        nn.Module.__init__(self)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.blocksize = blocksize
        self.compute_dtype = linear.weight.dtype
        packed, absmax = quantize_nf4(linear.weight, blocksize)
        self.weight = nn.Parameter(packed.view(-1, 1), requires_grad=False)
        self.register_buffer("absmax", absmax)
        self.bias = (nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
                     if linear.bias is not None else None)

    def finch_dequantize(self, dtype=None):
        return dequantize_nf4(self.weight.view(-1), self.absmax, (self.out_features, self.in_features),
                              dtype or self.compute_dtype, self.blocksize)

    def forward(self, x):
        y = _Linear4bitFn.apply(x, self)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, nf4, blocksize={self.blocksize}"


def quantize_model_4bit(model, skip=("lm_head", "embed", "score")):
    """Replace every nn.Linear (except skipped names) with Linear4bit, in place."""
    n = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if type(child) is nn.Linear and not any(s in full for s in skip) \
                    and child.weight.numel() % BLOCKSIZE == 0:
                setattr(module, child_name, Linear4bit(child))
                n += 1
    model._finch_4bit = True
    return n


def model_memory_gb(model):
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        total += t.numel() * t.element_size()
    return total / 1e9
