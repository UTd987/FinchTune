import pytest
import torch

from finchtune.lora import (
    LoRAWeights, lora_linear, lora_linear_reference, lora_mlp, lora_mlp_reference)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _lw(out_f, in_f, r=4, adapter=True, bias=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(out_f, in_f, generator=g) * 0.1).to(DEVICE)
    A = (torch.randn(r, in_f, generator=g) * 0.1).to(DEVICE).requires_grad_() if adapter else None
    B = (torch.randn(out_f, r, generator=g) * 0.1).to(DEVICE).requires_grad_() if adapter else None
    b = (torch.randn(out_f, generator=g) * 0.1).to(DEVICE).requires_grad_() if bias else None
    return LoRAWeights(lambda: W, b, A, B, scale=2.0)


def _clone(lw):
    c = lambda t: None if t is None else t.detach().clone().requires_grad_()
    return LoRAWeights(lw.get_W, c(lw.bias), c(lw.A), c(lw.B), lw.scale)


def _grads(*ts):
    return [t.grad for t in ts if t is not None]


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("adapter", [False, True])
def test_lora_linear(bias, adapter):
    torch.manual_seed(0)
    x = torch.randn(2, 5, 24, device=DEVICE)
    lw = _lw(16, 24, adapter=adapter, bias=bias)
    dy = torch.randn(2, 5, 16, device=DEVICE)

    x1, l1 = x.clone().requires_grad_(), _clone(lw)
    lora_linear(x1, l1).backward(dy)
    x2, l2 = x.clone().requires_grad_(), _clone(lw)
    lora_linear_reference(x2, l2).backward(dy)

    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-5, atol=1e-5)
    for a, b in zip(_grads(l1.A, l1.B, l1.bias), _grads(l2.A, l2.B, l2.bias)):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("act", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("adapt_down", [True, False])
def test_lora_mlp(act, adapt_down):
    torch.manual_seed(0)
    H, I = 32, 88
    x = torch.randn(3, 7, H, device=DEVICE)
    gate, up = _lw(I, H, seed=1), _lw(I, H, seed=2)
    down = _lw(H, I, seed=3, adapter=adapt_down)
    dy = torch.randn(3, 7, H, device=DEVICE)

    x1, g1, u1, d1 = x.clone().requires_grad_(), _clone(gate), _clone(up), _clone(down)
    y1 = lora_mlp(x1, g1, u1, d1, act)
    y1.backward(dy)
    x2, g2, u2, d2 = x.clone().requires_grad_(), _clone(gate), _clone(up), _clone(down)
    y2 = lora_mlp_reference(x2, g2, u2, d2, act)
    y2.backward(dy)

    torch.testing.assert_close(y1, y2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-4, atol=1e-5)
    for a, b in zip(_grads(g1.A, g1.B, u1.A, u1.B, d1.A, d1.B), _grads(g2.A, g2.B, u2.A, u2.B, d2.A, d2.B)):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
