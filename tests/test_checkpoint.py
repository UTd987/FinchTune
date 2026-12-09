import copy

import pytest
import torch

import finchtune
from finchtune.checkpoint import enable_offloaded_checkpointing
from finchtune.patcher import original_rope
from tiny_models import batch, randomize_lora_B, tiny_model

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _grads(model, inp):
    model.zero_grad(set_to_none=True)
    loss = model(**inp).loss
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _lora_model(kind="llama"):
    from peft import LoraConfig, get_peft_model
    m = get_peft_model(tiny_model(kind), LoraConfig(r=4, lora_dropout=0.0, task_type="CAUSAL_LM",
                                                    target_modules=TARGETS))
    randomize_lora_B(m)
    return m


@pytest.mark.parametrize("patched", [False, True])
def test_lora_grads_match_no_checkpointing(patched):
    ref = _lora_model()
    ck = copy.deepcopy(ref)
    ck.train(); ref.train()                         # checkpointing only active in train mode
    n = enable_offloaded_checkpointing(ck)
    assert n == 2
    if patched:
        finchtune.patch_model(ck)
    inp = batch()
    with original_rope():
        l1, g1 = _grads(ref, inp)
    l2, g2 = _grads(ck, inp)
    torch.testing.assert_close(l2, l1, rtol=1e-4, atol=1e-4)
    assert g1.keys() == g2.keys() and len(g1) == 2 * 7 * 2
    for k in g1:
        torch.testing.assert_close(g2[k], g1[k], rtol=1e-3, atol=1e-5, msg=k)


def test_full_finetune_grads_match():
    ref = tiny_model("qwen2").train()
    ck = copy.deepcopy(ref).train()
    enable_offloaded_checkpointing(ck)
    inp = batch()
    l1, g1 = _grads(ref, inp)
    l2, g2 = _grads(ck, inp)
    torch.testing.assert_close(l2, l1)
    assert "model.embed_tokens.weight" in g2          # grads flow through checkpointed layers
    for k in g1:
        torch.testing.assert_close(g2[k], g1[k], rtol=1e-4, atol=1e-6, msg=k)


def test_checkpoint_actually_used(monkeypatch):
    import finchtune.checkpoint as C
    calls = {"fwd": 0}
    orig = C._OffloadedCheckpoint.forward

    def counting(ctx, *a):
        calls["fwd"] += 1
        return orig(ctx, *a)
    monkeypatch.setattr(C._OffloadedCheckpoint, "forward", staticmethod(counting))
    m = _lora_model().train()
    enable_offloaded_checkpointing(m)
    m(**batch()).loss.backward()
    assert calls["fwd"] == 2                            # once per decoder layer


def test_eval_mode_skips_checkpointing():
    m = tiny_model("llama")
    enable_offloaded_checkpointing(m)
    with torch.no_grad():
        m(**batch())                                    # no error, no checkpoint in eval/no-grad
