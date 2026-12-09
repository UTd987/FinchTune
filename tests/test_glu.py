import pytest
import torch

from finchtune.kernels.glu import geglu, glu, glu_reference, swiglu

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ACTS = ["silu", "gelu", "gelu_tanh"]


def _make(shape, scale=3.0):
    torch.manual_seed(0)
    e = torch.randn(shape, device=DEVICE) * scale   # wide range hits sigmoid/erf tails
    g = torch.randn(shape, device=DEVICE)
    return e, g


@pytest.mark.parametrize("act", ACTS)
@pytest.mark.parametrize("shape", [(7,), (3, 1000), (2, 5, 2048), (1, 3, 1025)])
def test_forward(act, shape):
    e, g = _make(shape)
    torch.testing.assert_close(glu(e, g, act), glu_reference(e, g, act), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("act", ACTS)
def test_backward(act):
    e, g = _make((4, 33, 700))
    dh = torch.randn_like(e)

    e1, g1 = e.clone().requires_grad_(), g.clone().requires_grad_()
    glu(e1, g1, act).backward(dh)
    e2, g2 = e.clone().requires_grad_(), g.clone().requires_grad_()
    glu_reference(e2, g2, act).backward(dh)

    torch.testing.assert_close(e1.grad, e2.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(g1.grad, g2.grad, rtol=1e-4, atol=1e-4)


def test_non_contiguous_inputs():
    """HF sometimes produces gate/up as slices of one fused gate_up_proj output."""
    torch.manual_seed(0)
    gate_up = torch.randn(3, 10, 2 * 256, device=DEVICE)
    e, g = gate_up.chunk(2, dim=-1)
    assert not e.is_contiguous()
    torch.testing.assert_close(swiglu(e, g), glu_reference(e, g, "silu"))


def test_aliases():
    e, g = _make((2, 64))
    torch.testing.assert_close(swiglu(e, g), glu(e, g, "silu"))
    torch.testing.assert_close(geglu(e, g), glu(e, g, "gelu"))
    torch.testing.assert_close(geglu(e, g, approximate="tanh"), glu(e, g, "gelu_tanh"))


@pytest.mark.skipif(DEVICE == "cpu", reason="bf16 checked on GPU only")
@pytest.mark.parametrize("act", ACTS)
def test_bf16(act):
    e, g = _make((8, 4096))
    e, g = e.bfloat16(), g.bfloat16()
    torch.testing.assert_close(glu(e, g, act), glu_reference(e, g, act), rtol=2e-2, atol=2e-2)
