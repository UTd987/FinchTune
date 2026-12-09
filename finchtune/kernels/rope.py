"""Fused Rotary Position Embedding (RoPE) in Triton: forward + backward.

RoPE (Llama, Qwen, Mistral, Gemma) encodes position by rotating pairs of
features. HF convention ("rotate_half"): split the head dim D into halves
x1 = x[:D/2], x2 = x[D/2:], then for each frequency i:

    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin

Why a custom kernel?
  PyTorch eager does: slice, slice, neg, cat (rotate_half), mul, mul, add.
  That materializes several full-size temporaries for BOTH q and k every layer.
  The fused kernel reads x once and writes y once.

Backward trick:
  A rotation by angle t is undone by a rotation by -t. The Jacobian of a
  rotation is the rotation itself, so its transpose is rotation by -t:
      dx = rotate(dy, -t)  ->  same kernel with sin negated.
  So backward needs NO saved activations - just cos/sin, which we already have.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _rope_kernel(
    X, Y, COS, SIN,
    sx_b, sx_h, sx_s,          # x strides (last dim assumed contiguous)
    sy_b, sy_h, sy_s,
    sc_b, sc_s,                # cos/sin strides (batch stride 0 if shared)
    sin_sign,                  # +1.0 forward, -1.0 backward
    HALF, BLOCK: tl.constexpr,
):
    s = tl.program_id(0)       # one program = one (batch, head, position) row
    h = tl.program_id(1)
    b = tl.program_id(2)
    cols = tl.arange(0, BLOCK)
    mask = cols < HALF

    # cos/sin are [c, c] duplicated halves in HF, so only the first half is read.
    cs_off = b * sc_b + s * sc_s + cols
    cos = tl.load(COS + cs_off, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(SIN + cs_off, mask=mask, other=0.0).to(tl.float32) * sin_sign

    x_row = X + b * sx_b + h * sx_h + s * sx_s
    x1 = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_row + HALF + cols, mask=mask, other=0.0).to(tl.float32)

    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin

    y_row = Y + b * sy_b + h * sy_h + s * sy_s
    tl.store(y_row + cols, y1.to(Y.dtype.element_ty), mask=mask)
    tl.store(y_row + HALF + cols, y2.to(Y.dtype.element_ty), mask=mask)


def _launch(x, cos, sin, sin_sign):
    """x: [B, H, S, D] (any strides, last dim contiguous). cos/sin: [B or 1, S, D]."""
    B, H, S, D = x.shape
    assert D % 2 == 0, "head dim must be even"
    if x.stride(-1) != 1:
        x = x.contiguous()
    if cos.dim() == 2:                      # allow [S, D]
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    cos, sin = cos.contiguous(), sin.contiguous()
    assert cos.shape[0] in (1, B) and cos.shape[1] == S and cos.shape[2] == D
    sc_b = 0 if cos.shape[0] == 1 else cos.stride(0)

    y = torch.empty_like(x)
    HALF = D // 2
    _rope_kernel[(S, H, B)](
        x, y, cos, sin,
        x.stride(0), x.stride(1), x.stride(2),
        y.stride(0), y.stride(1), y.stride(2),
        sc_b, cos.stride(1),
        sin_sign, HALF, BLOCK=triton.next_power_of_2(HALF),
    )
    return y


class _RoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)     # tiny; shared by every layer
        return _launch(x, cos, sin, 1.0)

    @staticmethod
    def backward(ctx, dy):
        cos, sin = ctx.saved_tensors
        return _launch(dy, cos, sin, -1.0), None, None


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate one tensor. x: [B, H, S, D], cos/sin: [B|1, S, D] or [S, D]."""
    return _RoPEFn.apply(x, cos, sin)


def fast_rope(q, k, cos, sin):
    """Drop-in for HF `apply_rotary_pos_emb(q, k, cos, sin)` (unsqueeze_dim=1 layout)."""
    return apply_rope(q, cos, sin), apply_rope(k, cos, sin)


# ---------------- reference (matches HF transformers) ----------------

def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def rope_reference(q, k, cos, sin):
    if cos.dim() == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)          # broadcast over heads
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


def rope_cos_sin(position_ids, head_dim, base=10000.0, dtype=torch.float32):
    """Build HF-style cos/sin: [B, S, D] from position_ids [B, S]."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=position_ids.device).float() / head_dim))
    freqs = position_ids.float()[..., None] * inv_freq          # [B, S, D/2]
    emb = torch.cat((freqs, freqs), dim=-1)                     # [B, S, D]
    return emb.cos().to(dtype), emb.sin().to(dtype)
