"""Fused RMSNorm in Triton: forward + backward.

RMSNorm (used by Llama, Qwen, Mistral, Gemma):
    rstd  = 1 / sqrt(mean(x^2) + eps)
    y     = x * rstd * w

Why a custom kernel?
  PyTorch eager runs ~5 separate ops (pow, mean, add, rsqrt, mul, mul), each
  reading/writing the whole tensor to GPU memory. RMSNorm is memory-bound, so
  fusing them into ONE pass (read x once, write y once) is the whole win.
  The backward is fused the same way, and we only save `rstd` (1 float per row)
  instead of every intermediate.

Backward math (x_hat = x * rstd, g = dy * w):
    dx = rstd * (g - x_hat * mean(g * x_hat))
    dw = sum_over_rows(dy * x_hat)
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _rms_fwd(X, Y, W, RSTD, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)                     # one program = one row
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    var = tl.sum(x * x, axis=0) / N            # accumulate in fp32 for stability
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(RSTD + row, rstd)                 # saved for backward
    y = x * rstd * w
    tl.store(Y + row * stride + cols, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _rms_bwd(DY, X, W, RSTD, DX, DW_PART, stride, n_rows, N,
             rows_per_prog, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                     # one program = a chunk of rows
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros([BLOCK], dtype=tl.float32)

    row_start = pid * rows_per_prog
    for r in range(row_start, row_start + rows_per_prog):
        if r < n_rows:
            x = tl.load(X + r * stride + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY + r * stride + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD + r)
            x_hat = x * rstd
            g = dy * w
            c = tl.sum(g * x_hat, axis=0) / N
            dx = rstd * (g - x_hat * c)
            tl.store(DX + r * stride + cols, dx.to(DX.dtype.element_ty), mask=mask)
            dw_acc += dy * x_hat
    # per-program partial dW; summed on the host. Avoids atomics, stays deterministic.
    tl.store(DW_PART + pid * N + cols, dw_acc, mask=mask)


def _block_size(N: int) -> int:
    block = triton.next_power_of_2(N)
    if block > 65536:
        raise ValueError(f"hidden size {N} too large for single-block RMSNorm")
    return block


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        n_rows, N = x2.shape
        y = torch.empty_like(x2)
        rstd = torch.empty(n_rows, dtype=torch.float32, device=x.device)
        BLOCK = _block_size(N)
        _rms_fwd[(n_rows,)](x2, y, weight, rstd, x2.stride(0), N, eps, BLOCK=BLOCK)
        ctx.save_for_backward(x2, weight, rstd)
        ctx.shape, ctx.BLOCK = shape, BLOCK
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x2, weight, rstd = ctx.saved_tensors
        n_rows, N = x2.shape
        dy2 = dy.reshape(-1, N).contiguous()
        dx = torch.empty_like(x2)
        n_progs = min(n_rows, 128)             # ~SM count on a modern GPU
        rows_per_prog = triton.cdiv(n_rows, n_progs)
        dw_part = torch.empty((n_progs, N), dtype=torch.float32, device=x2.device)
        _rms_bwd[(n_progs,)](dy2, x2, weight, rstd, dx, dw_part, x2.stride(0),
                             n_rows, N, rows_per_prog, BLOCK=ctx.BLOCK)
        dw = dw_part.sum(0).to(weight.dtype)
        return dx.view(ctx.shape), dw, None


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused RMSNorm. Drop-in for `x * rsqrt(mean(x^2) + eps) * weight`."""
    return _RMSNormFn.apply(x, weight, eps)


def rms_norm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Plain PyTorch version (matches HF LlamaRMSNorm). Ground truth for tests."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (out * weight.float()).to(x.dtype)


class FinchRMSNorm(torch.nn.Module):
    """nn.Module wrapper so it can replace a model's RMSNorm layers."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        return rms_norm(x, self.weight, self.eps)
