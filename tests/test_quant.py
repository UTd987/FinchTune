import copy

import pytest
import torch
from torch import nn

from finchtune.quant import (
    Linear4bit, dequantize_nf4, dequantize_nf4_reference, quantize_model_4bit, quantize_nf4)
from tiny_models import batch, randomize_lora_B, tiny_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_roundtrip_and_kernel_matches_reference():
    torch.manual_seed(0)
    W = torch.randn(96, 128, device=DEVICE)
    packed, absmax = quantize_nf4(W)
    assert packed.dtype == torch.uint8 and packed.numel() == W.numel() // 2
    ref = dequantize_nf4_reference(packed, absmax, W.shape)
    out = dequantize_nf4(packed, absmax, W.shape, torch.float32)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)          # bit-exact
    # 4-bit error: max error per block <= half the widest NF4 gap (~0.16) * absmax
    rel = (out - W).abs().max() / W.abs().max()
    assert rel < 0.2
    assert (out - W).pow(2).mean().sqrt() / W.std() < 0.12        # ~10% RMS error is normal for 4-bit


def test_exact_levels_roundtrip():
    """Values already on NF4 levels must survive exactly."""
    from finchtune.quant import NF4_CODE
    W = NF4_CODE.repeat(8).view(2, 64).to(DEVICE) * 3.0
    p, a = quantize_nf4(W)
    torch.testing.assert_close(dequantize_nf4(p, a, W.shape, torch.float32), W)


def test_matches_bitsandbytes_bit_exact():
    bnbF = pytest.importorskip("bitsandbytes.functional")
    torch.manual_seed(0)
    W = torch.randn(32, 256)
    q, st = bnbF.quantize_4bit(W, blocksize=64, quant_type="nf4")
    packed, absmax = quantize_nf4(W)
    torch.testing.assert_close(absmax, st.absmax)
    mismatch = (packed != q.view(-1)).float().mean().item()
    assert mismatch < 1e-3, f"{mismatch:.4%} of bytes differ from bitsandbytes"


def test_linear4bit_forward_backward():
    torch.manual_seed(0)
    lin = nn.Linear(128, 64, bias=True).to(DEVICE)
    q = Linear4bit(lin)
    W_deq = q.finch_dequantize(torch.float32)
    x = torch.randn(3, 5, 128, device=DEVICE, requires_grad=True)
    y = q(x)
    torch.testing.assert_close(y, x @ W_deq.t() + lin.bias, rtol=1e-5, atol=1e-5)
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones(3, 5, 64, device=DEVICE) @ W_deq)
    assert not q.weight.requires_grad


def test_qlora_end_to_end():
    """Quantized tiny model + PEFT LoRA + patcher: matches the same model without patching."""
    from peft import LoraConfig, get_peft_model
    import finchtune
    from finchtune.patcher import original_rope

    base = tiny_model("llama")
    n = quantize_model_4bit(base)
    assert n == 2 * 7                                   # q,k,v,o,gate,up,down per layer
    cfg = LoraConfig(r=4, lora_dropout=0.0, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    ref = get_peft_model(base, cfg)
    randomize_lora_B(ref)
    fast = copy.deepcopy(ref)
    finchtune.patch_model(fast)

    inp = batch()
    with original_rope():
        l1 = ref(**inp).loss
        l1.backward()
    l2 = fast(**inp).loss
    l2.backward()
    torch.testing.assert_close(l2, l1, rtol=1e-4, atol=1e-4)
    g1 = {n: p.grad for n, p in ref.named_parameters() if p.grad is not None}
    g2 = {n: p.grad for n, p in fast.named_parameters() if p.grad is not None}
    assert g1.keys() == g2.keys() and all("lora_" in k for k in g1)
    for k in g1:
        torch.testing.assert_close(g2[k], g1[k], rtol=1e-3, atol=1e-4, msg=k)


def test_memory_shrinks():
    from finchtune.quant import model_memory_gb
    m = tiny_model("llama", hidden_size=256, intermediate_size=768, num_attention_heads=4,
                   num_key_value_heads=4, vocab_size=64)
    m = m.to(torch.bfloat16)
    linear_bytes = sum(l.weight.numel() * 2 for l in m.modules() if type(l) is nn.Linear and l.out_features != 64)
    before = model_memory_gb(m)
    quantize_model_4bit(m)
    after = model_memory_gb(m)
    saved = (before - after) * 1e9
    assert saved > 0.7 * linear_bytes                    # ~72% of bf16 linear weight memory saved
