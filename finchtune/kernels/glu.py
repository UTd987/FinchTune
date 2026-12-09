"""Fused gated activations (SwiGLU / GeGLU) in Triton: forward + backward.

Every Llama-family MLP is:
    out = down_proj( act(gate_proj(x)) * up_proj(x) )
          \_______________  h  _______________/

With e = gate_proj(x) and g = up_proj(x):
    h = act(e) * g
    SwiGLU (Llama, Qwen, Mistral):  act = silu(e) = e * sigmoid(e)
    GeGLU  (Gemma):                 act = gelu(e)  (exact erf, or tanh approx)

Why a custom kernel?
  Eager PyTorch: act(e) -> temp, temp * g -> h. Backward needs act(e) again
  plus act'(e). That is several full [tokens, intermediate] tensors, and the
  intermediate dim is the BIGGEST activation in the model (e.g. 14336 for
  Llama-3-8B, 3.5x hidden). One fused elementwise pass reads e, g once and
  writes h once; the backward recomputes act(e) in registers instead of
  storing it.

Backward (dh = grad of h):
    dg = dh * act(e)
    de = dh * g * act'(e)
"""
import math

import torch
import triton
import triton.language as tl

SILU, GELU, GELU_TANH = 0, 1, 2
_ACTS = {"silu": SILU, "gelu": GELU, "gelu_tanh": GELU_TANH}

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


@triton.jit
def _act_and_grad(e, ACT: tl.constexpr):
    """Return (act(e), act'(e)) in fp32."""
    if ACT == 0:  # silu
        s = tl.sigmoid(e)
        a = e * s
        da = s * (1.0 + e * (1.0 - s))
    elif ACT == 1:  # gelu, exact
        cdf = 0.5 * (1.0 + tl.math.erf(e * 0.7071067811865476))
        pdf = tl.exp(-0.5 * e * e) * 0.3989422804014327
        a = e * cdf
        da = cdf + e * pdf
    else:  # gelu, tanh approximation (Gemma's "gelu_pytorch_tanh")
        k = 0.7978845608028654 * (e + 0.044715 * e * e * e)
        k = tl.minimum(tl.maximum(k, -15.0), 15.0)   # tanh is exactly +-1 in fp32 past here
        t = 2.0 * tl.sigmoid(2.0 * k) - 1.0          # tanh(k), interpreter-safe
        a = 0.5 * e * (1.0 + t)
        dk = 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * e * e)
        da = 0.5 * (1.0 + t) + 0.5 * e * (1.0 - t * t) * dk
    return a, da


@triton.jit
def _glu_fwd(E, G, H, n, ACT: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    e = tl.load(E + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    a, _ = _act_and_grad(e, ACT)
    tl.store(H + offs, (a * g).to(H.dtype.element_ty), mask=mask)


@triton.jit
def _glu_bwd(DH, E, G, DE, DG, n, ACT: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    dh = tl.load(DH + offs, mask=mask, other=0.0).to(tl.float32)
    e = tl.load(E + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    a, da = _act_and_grad(e, ACT)               # recomputed, never stored
    tl.store(DG + offs, (dh * a).to(DG.dtype.element_ty), mask=mask)
    tl.store(DE + offs, (dh * g * da).to(DE.dtype.element_ty), mask=mask)


BLOCK = 1024


def glu_forward(e, g, act_id):
    """Raw fused forward (no autograd). Returns act(e) * g."""
    assert e.shape == g.shape, "gate and up must have the same shape"
    e, g = e.contiguous(), g.contiguous()
    h = torch.empty_like(e)
    n = e.numel()
    _glu_fwd[(triton.cdiv(n, BLOCK),)](e, g, h, n, ACT=act_id, BLOCK=BLOCK)
    return h


def glu_backward(dh, e, g, act_id):
    """Raw fused backward (no autograd). Returns (de, dg)."""
    dh, e, g = dh.contiguous(), e.contiguous(), g.contiguous()
    de, dg = torch.empty_like(e), torch.empty_like(g)
    n = e.numel()
    _glu_bwd[(triton.cdiv(n, BLOCK),)](dh, e, g, de, dg, n, ACT=act_id, BLOCK=BLOCK)
    return de, dg


class _GLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, e, g, act_id):
        ctx.save_for_backward(e, g)
        ctx.act_id = act_id
        return glu_forward(e, g, act_id)

    @staticmethod
    def backward(ctx, dh):
        e, g = ctx.saved_tensors
        de, dg = glu_backward(dh, e, g, ctx.act_id)
        return de, dg, None


def glu(gate: torch.Tensor, up: torch.Tensor, act: str = "silu") -> torch.Tensor:
    """act(gate) * up, fused. act in {"silu", "gelu", "gelu_tanh"}."""
    return _GLUFn.apply(gate, up, _ACTS[act])


def swiglu(gate, up):
    return glu(gate, up, "silu")


def geglu(gate, up, approximate: str = "none"):
    return glu(gate, up, "gelu_tanh" if approximate == "tanh" else "gelu")


def glu_reference(gate, up, act: str = "silu"):
    """Plain PyTorch (what HF LlamaMLP / GemmaMLP compute)."""
    f = {
        "silu": torch.nn.functional.silu,
        "gelu": lambda x: torch.nn.functional.gelu(x, approximate="none"),
        "gelu_tanh": lambda x: torch.nn.functional.gelu(x, approximate="tanh"),
    }[act]
    return f(gate.float()).mul(up.float()).to(gate.dtype)
