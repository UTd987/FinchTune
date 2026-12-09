import copy

import pytest
import torch

from finchtune import patch_model
from finchtune.patcher import original_rope
from tiny_models import batch, randomize_lora_B, tiny_model

KINDS = ["llama", "qwen2", "qwen3", "mistral"]


def _loss_and_grads(model, inputs):
    model.zero_grad(set_to_none=True)
    out = model(**inputs)
    out.loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return out.loss.detach(), grads


def _compare(ref, fast, inputs, tol=1e-4):
    with original_rope():                         # reference must use HF's own RoPE
        l1, g1 = _loss_and_grads(ref, inputs)
    l2, g2 = _loss_and_grads(fast, inputs)
    torch.testing.assert_close(l2, l1, rtol=tol, atol=tol)
    assert g1.keys() == g2.keys() and len(g1) > 0
    for n in g1:
        torch.testing.assert_close(g2[n], g1[n], rtol=1e-3, atol=1e-4, msg=n)


@pytest.mark.parametrize("kind", KINDS)
def test_full_finetune_matches(kind):
    ref = tiny_model(kind)
    fast = copy.deepcopy(ref)
    stats = patch_model(fast)
    assert stats["rms_norm"] > 0 and stats["mlp"] == 2 and stats["loss"]
    assert stats["rope_modules"] >= 1
    _compare(ref, fast, batch())


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("patch_before_peft", [False, True])
def test_lora_matches_peft(kind, patch_before_peft):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    ref = get_peft_model(tiny_model(kind), copy.deepcopy(cfg))
    randomize_lora_B(ref)
    if patch_before_peft:
        base = tiny_model(kind)
        patch_model(base)
        fast = get_peft_model(base, copy.deepcopy(cfg))
        randomize_lora_B(fast)
        patch_model(fast)
    else:
        fast = copy.deepcopy(ref)
        patch_model(fast)
    stats = patch_model(fast)            # idempotent
    assert stats.get("lora_linear", 0) == 0
    _compare(ref, fast, batch())


def test_generation_unchanged():
    ref = tiny_model("llama")
    fast = copy.deepcopy(ref)
    patch_model(fast)
    ids = batch(B=1, pad_last=0)["input_ids"][:, :8]
    with original_rope():
        a = ref.generate(ids, max_new_tokens=6, do_sample=False)
    b = fast.generate(ids, max_new_tokens=6, do_sample=False)
    assert torch.equal(a, b)


def test_num_items_in_batch():
    """Grad-accumulation path: loss = sum / global token count."""
    ref = tiny_model("llama")
    fast = copy.deepcopy(ref)
    patch_model(fast)
    inp = batch()
    with original_rope():
        l_ref = ref(**inp, num_items_in_batch=torch.tensor(100)).loss
    l_fast = fast(**inp, num_items_in_batch=torch.tensor(100)).loss
    torch.testing.assert_close(l_fast, l_ref, rtol=1e-4, atol=1e-4)


def test_fast_paths_actually_run(monkeypatch):
    """Guard against silent fallbacks: every finch kernel must be hit in a LoRA step."""
    from peft import LoraConfig, get_peft_model
    import finchtune.patcher as P

    calls = {}
    for name in ["rms_norm", "fast_rope", "lora_mlp", "lora_linear", "fused_linear_cross_entropy"]:
        fn = getattr(P, name)

        def wrapped(*a, _fn=fn, _n=name, **k):
            calls[_n] = calls.get(_n, 0) + 1
            return _fn(*a, **k)
        monkeypatch.setattr(P, name, wrapped)

    model = get_peft_model(tiny_model("qwen2"), LoraConfig(
        r=4, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    patch_model(model)
    model(**batch()).loss.backward()
    L = 2
    assert calls["rms_norm"] == 2 * L + 1
    assert calls["fast_rope"] == L
    assert calls["lora_mlp"] == L
    assert calls["lora_linear"] == 4 * L          # q, k, v, o (qwen2 has qkv bias)
    assert calls["fused_linear_cross_entropy"] == 1


def test_cpu_model_falls_back_without_interpreter(monkeypatch):
    """A patched model on CPU must run HF code, not crash, when Triton can't run (GPU box, no interpreter)."""
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    ref = tiny_model("llama").cpu()
    fast = copy.deepcopy(ref)
    patch_model(fast)
    inp = {k: v.cpu() for k, v in batch().items()}
    with original_rope():
        expected = ref(**inp).loss
    torch.testing.assert_close(fast(**inp).loss, expected, rtol=1e-4, atol=1e-4)
