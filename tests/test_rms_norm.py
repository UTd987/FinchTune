import pytest
import torch

from finchtune.kernels.rms_norm import FinchRMSNorm, rms_norm, rms_norm_reference

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("shape", [(4, 64), (2, 7, 100), (3, 5, 1024), (1, 4096)])
def test_forward_matches_reference(shape):
    torch.manual_seed(0)
    x = torch.randn(shape, device=DEVICE)
    w = torch.randn(shape[-1], device=DEVICE)
    torch.testing.assert_close(rms_norm(x, w), rms_norm_reference(x, w), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("shape", [(4, 64), (2, 7, 100), (300, 256)])
def test_backward_matches_reference(shape):
    torch.manual_seed(0)
    x = torch.randn(shape, device=DEVICE)
    w = torch.randn(shape[-1], device=DEVICE)
    dy = torch.randn(shape, device=DEVICE)

    x1, w1 = x.clone().requires_grad_(), w.clone().requires_grad_()
    rms_norm(x1, w1).backward(dy)
    x2, w2 = x.clone().requires_grad_(), w.clone().requires_grad_()
    rms_norm_reference(x2, w2).backward(dy)

    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w1.grad, w2.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(DEVICE == "cpu", reason="bf16 path checked on GPU only")
def test_bf16_forward():
    x = torch.randn(8, 2048, device=DEVICE, dtype=torch.bfloat16)
    w = torch.randn(2048, device=DEVICE, dtype=torch.bfloat16)
    torch.testing.assert_close(rms_norm(x, w), rms_norm_reference(x, w), rtol=2e-2, atol=2e-2)


def test_module_wrapper():
    m = FinchRMSNorm(32).to(DEVICE)
    x = torch.randn(2, 3, 32, device=DEVICE)
    assert m(x).shape == x.shape
