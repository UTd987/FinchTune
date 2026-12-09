"""LoRA with hand-written autograd.

LoRA freezes a big weight W [out, in] and learns a low-rank update:
    y = x @ W.T + s * (x @ A.T) @ B.T          A [r, in], B [out, r], s = alpha / r

Why custom autograd?
  * W is frozen: we never compute or store dW (autograd would skip it too, but
    it still keeps more intermediates than needed around the two small matmuls).
  * In the MLP, autograd keeps e = gate(x), g = up(x), act(e) AND h = act(e)*g
    alive for backward. The last two are [tokens, intermediate] - the largest
    tensors in the model. `lora_mlp` saves only x, e, g and recomputes h in the
    backward with the fused GLU kernel.

Supports lora_dropout = 0 only (Unsloth's recommended setting too): dropout
forces an extra saved copy of x per adapter.

A weight getter is used everywhere instead of `.weight` so a 4-bit base layer
(step 7) can dequantize on the fly.
"""
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from .kernels.glu import _ACTS, glu_backward, glu_forward


@dataclass
class LoRAWeights:
    """One adapted linear: frozen base + trainable A, B."""
    get_W: Callable[[], torch.Tensor]     # returns [out, in] in compute dtype
    bias: Optional[torch.Tensor]
    A: Optional[torch.Tensor]             # [r, in]  (None = no adapter on this layer)
    B: Optional[torch.Tensor]             # [out, r]
    scale: float


def _fwd(x, lw: LoRAWeights):
    W = lw.get_W()
    y = x @ W.t()
    if lw.bias is not None:
        y = y + lw.bias
    xa = None
    if lw.A is not None:
        xa = x @ lw.A.t()                                 # [N, r] tiny
        y = y + (xa @ lw.B.t()) * lw.scale
    return y, xa


def _bwd(dy, x, xa, lw: LoRAWeights):
    """Returns dx, dA, dB, dbias."""
    W = lw.get_W()
    dx = dy @ W
    dA = dB = dbias = None
    if lw.A is not None:
        dB = (dy.t() @ xa) * lw.scale                     # [out, r]
        dxa = (dy @ lw.B) * lw.scale                      # [N, r]
        dA = dxa.t() @ x                                  # [r, in]
        dx = dx + dxa @ lw.A
    if lw.bias is not None and lw.bias.requires_grad:
        dbias = dy.sum(0)
    return dx, dA, dB, dbias


def _flat(x):
    return x.reshape(-1, x.shape[-1])


class _LoRALinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, A, B, bias, get_W, scale):
        lw = LoRAWeights(get_W, bias, A, B, scale)
        shape = x.shape
        x2 = _flat(x)
        y, xa = _fwd(x2, lw)
        ctx.save_for_backward(x2, xa, A, B, bias)
        ctx.get_W, ctx.scale, ctx.shape = get_W, scale, shape
        return y.view(*shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        x2, xa, A, B, bias = ctx.saved_tensors
        lw = LoRAWeights(ctx.get_W, bias, A, B, ctx.scale)
        dx, dA, dB, dbias = _bwd(_flat(dy), x2, xa, lw)
        return dx.view(ctx.shape), dA, dB, dbias, None, None


def lora_linear(x, lw: LoRAWeights):
    return _LoRALinearFn.apply(x, lw.A, lw.B, lw.bias, lw.get_W, lw.scale)


class _LoRAMLPFn(torch.autograd.Function):
    """down( act(gate(x)) * up(x) ), every projection optionally LoRA-adapted."""

    @staticmethod
    def forward(ctx, x, gA, gB, uA, uB, dA, dB, gate_W, up_W, down_W, scales, act_id):
        shape = x.shape
        x2 = _flat(x)
        G = LoRAWeights(gate_W, None, gA, gB, scales[0])
        U = LoRAWeights(up_W, None, uA, uB, scales[1])
        D = LoRAWeights(down_W, None, dA, dB, scales[2])
        e, xa_g = _fwd(x2, G)
        g, xa_u = _fwd(x2, U)
        h = glu_forward(e, g, act_id)
        y, ha_d = _fwd(h, D)
        del h                                              # NOT saved: recomputed in backward
        ctx.save_for_backward(x2, e, g, xa_g, xa_u, ha_d, gA, gB, uA, uB, dA, dB)
        ctx.Ws, ctx.scales, ctx.act_id, ctx.shape = (gate_W, up_W, down_W), scales, act_id, shape
        return y.view(*shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        x2, e, g, xa_g, xa_u, ha_d, gA, gB, uA, uB, dA, dB = ctx.saved_tensors
        gate_W, up_W, down_W = ctx.Ws
        s = ctx.scales
        G = LoRAWeights(gate_W, None, gA, gB, s[0])
        U = LoRAWeights(up_W, None, uA, uB, s[1])
        D = LoRAWeights(down_W, None, dA, dB, s[2])

        h = glu_forward(e, g, ctx.act_id)                  # recompute (cheap, elementwise)
        dh, d_dA, d_dB, _ = _bwd(_flat(dy), h, ha_d, D)
        del h
        de, dg = glu_backward(dh, e, g, ctx.act_id)
        dx_g, d_gA, d_gB, _ = _bwd(de, x2, xa_g, G)
        dx_u, d_uA, d_uB, _ = _bwd(dg, x2, xa_u, U)
        dx = (dx_g + dx_u).view(ctx.shape)
        return dx, d_gA, d_gB, d_uA, d_uB, d_dA, d_dB, None, None, None, None, None


def lora_mlp(x, gate: LoRAWeights, up: LoRAWeights, down: LoRAWeights, act: str = "silu"):
    return _LoRAMLPFn.apply(
        x, gate.A, gate.B, up.A, up.B, down.A, down.B,
        gate.get_W, up.get_W, down.get_W, (gate.scale, up.scale, down.scale), _ACTS[act])


# ---------------- reference: what PEFT computes ----------------

def lora_linear_reference(x, lw: LoRAWeights):
    y = x @ lw.get_W().t()
    if lw.bias is not None:
        y = y + lw.bias
    if lw.A is not None:
        y = y + (x @ lw.A.t() @ lw.B.t()) * lw.scale
    return y


def lora_mlp_reference(x, gate, up, down, act="silu"):
    from .kernels.glu import glu_reference
    h = glu_reference(lora_linear_reference(x, gate), lora_linear_reference(x, up), act)
    return lora_linear_reference(h, down)
