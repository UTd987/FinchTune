import pytest
import torch

from finchtune.kernels.cross_entropy import (
    IGNORE_INDEX, cross_entropy, cross_entropy_reference, fused_linear_cross_entropy)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _labels(n, V, ignore_frac=0.3):
    y = torch.randint(0, V, (n,), device=DEVICE)
    y[torch.rand(n, device=DEVICE) < ignore_frac] = IGNORE_INDEX
    return y


@pytest.mark.parametrize("n,V", [(5, 17), (16, 4096), (9, 10000)])  # 10000 > one block: online lse
def test_ce_forward_backward(n, V):
    torch.manual_seed(0)
    logits = torch.randn(n, V, device=DEVICE) * 5
    y = _labels(n, V)

    a = logits.clone().requires_grad_()
    la = cross_entropy(a, y)
    la.backward()
    b = logits.clone().requires_grad_()
    lb = cross_entropy_reference(b, y)
    lb.backward()

    torch.testing.assert_close(la, lb, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-6)


def test_ce_all_ignored_is_zero():
    logits = torch.randn(4, 50, device=DEVICE, requires_grad=True)
    y = torch.full((4,), IGNORE_INDEX, device=DEVICE)
    loss = cross_entropy(logits, y)
    loss.backward()
    assert loss.item() == 0.0 and logits.grad.abs().sum() == 0


def test_ce_3d_input():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 33, device=DEVICE)
    y = _labels(12, 33).view(2, 6)
    torch.testing.assert_close(cross_entropy(logits, y), cross_entropy_reference(logits, y))


@pytest.mark.parametrize("chunk", [1, 7, 64, 4096])
def test_fused_linear_ce(chunk):
    torch.manual_seed(0)
    N, H, V = 37, 32, 301
    hidden = torch.randn(N, H, device=DEVICE)
    W = torch.randn(V, H, device=DEVICE) * 0.2
    y = _labels(N, V)

    h1, w1 = hidden.clone().requires_grad_(), W.clone().requires_grad_()
    l1 = fused_linear_cross_entropy(h1, w1, y, chunk_size=chunk)
    (l1 * 2.5).backward()                               # non-unit upstream grad
    h2, w2 = hidden.clone().requires_grad_(), W.clone().requires_grad_()
    l2 = cross_entropy_reference(h2 @ w2.t(), y)
    (l2 * 2.5).backward()

    torch.testing.assert_close(l1, l2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h1.grad, h2.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(w1.grad, w2.grad, rtol=1e-4, atol=1e-5)


def test_fused_linear_ce_frozen_weight():
    """LoRA case: lm_head frozen, only hidden needs grad."""
    torch.manual_seed(0)
    hidden = torch.randn(2, 5, 16, device=DEVICE, requires_grad=True)
    W = torch.randn(40, 16, device=DEVICE)
    y = _labels(10, 40).view(2, 5)
    fused_linear_cross_entropy(hidden, W, y, chunk_size=3).backward()
    h2 = hidden.detach().clone().requires_grad_()
    cross_entropy_reference(h2 @ W.t(), y).backward()
    torch.testing.assert_close(hidden.grad, h2.grad, rtol=1e-4, atol=1e-5)
