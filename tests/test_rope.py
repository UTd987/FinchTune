import pytest
import torch

from finchtune.kernels.rope import fast_rope, rope_cos_sin, rope_reference

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _make(B, H, Hkv, S, D, shared_pos=True, transposed=False):
    torch.manual_seed(0)
    if transposed:  # real HF case: projections come out [B, S, H, D], then .transpose(1, 2)
        q = torch.randn(B, S, H, D, device=DEVICE).transpose(1, 2)
        k = torch.randn(B, S, Hkv, D, device=DEVICE).transpose(1, 2)
    else:
        q = torch.randn(B, H, S, D, device=DEVICE)
        k = torch.randn(B, Hkv, S, D, device=DEVICE)
    if shared_pos:
        pos = torch.arange(S, device=DEVICE)[None]                  # [1, S]
    else:
        pos = torch.stack([torch.arange(S, device=DEVICE) + 7 * i for i in range(B)])  # packed / offset
    cos, sin = rope_cos_sin(pos, D)
    return q, k, cos, sin


@pytest.mark.parametrize("B,H,Hkv,S,D", [(1, 4, 4, 8, 64), (2, 8, 2, 33, 128), (3, 2, 1, 5, 96)])
@pytest.mark.parametrize("shared_pos", [True, False])
@pytest.mark.parametrize("transposed", [False, True])
def test_forward(B, H, Hkv, S, D, shared_pos, transposed):
    q, k, cos, sin = _make(B, H, Hkv, S, D, shared_pos, transposed)
    q1, k1 = fast_rope(q, k, cos, sin)
    q2, k2 = rope_reference(q, k, cos, sin)
    torch.testing.assert_close(q1, q2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k1, k2, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("transposed", [False, True])
def test_backward(transposed):
    q, k, cos, sin = _make(2, 4, 2, 17, 64, shared_pos=False, transposed=transposed)
    dq, dk = torch.randn_like(q), torch.randn_like(k)

    qa, ka = q.detach().clone().requires_grad_(), k.detach().clone().requires_grad_()
    oq, ok = fast_rope(qa, ka, cos, sin)
    ((oq * dq).sum() + (ok * dk).sum()).backward()

    qb, kb = q.detach().clone().requires_grad_(), k.detach().clone().requires_grad_()
    rq, rk = rope_reference(qb, kb, cos, sin)
    ((rq * dq).sum() + (rk * dk).sum()).backward()

    torch.testing.assert_close(qa.grad, qb.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ka.grad, kb.grad, rtol=1e-5, atol=1e-5)


def test_rotation_preserves_norm():
    """RoPE is a rotation: vector length per head must not change."""
    q, k, cos, sin = _make(1, 2, 2, 10, 64)
    q1, _ = fast_rope(q, k, cos, sin)
    torch.testing.assert_close(q1.norm(dim=-1), q.norm(dim=-1), rtol=1e-5, atol=1e-5)


def test_cos_sin_2d_accepted():
    q, k, cos, sin = _make(1, 2, 2, 6, 32)
    q1, _ = fast_rope(q, k, cos[0], sin[0])
    q2, _ = rope_reference(q, k, cos, sin)
    torch.testing.assert_close(q1, q2)


@pytest.mark.skipif(DEVICE == "cpu", reason="bf16 checked on GPU only")
def test_bf16():
    q, k, cos, sin = _make(2, 8, 8, 64, 128)
    q, k = q.bfloat16(), k.bfloat16()
    cos, sin = cos.bfloat16(), sin.bfloat16()
    q1, _ = fast_rope(q, k, cos, sin)
    q2, _ = rope_reference(q, k, cos, sin)
    torch.testing.assert_close(q1, q2, rtol=2e-2, atol=2e-2)
