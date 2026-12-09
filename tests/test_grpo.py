import pytest
import torch

from finchtune.rl.grpo import GRPOConfig, GRPOLoop, group_advantages, grpo_loss, token_logprobs
from finchtune.patcher import original_rope
from tiny_models import DEVICE, randomize_lora_B, sp_tokenizer, tiny_model

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def test_group_advantages():
    r = torch.tensor([1., 0., 0., 1., 5., 5., 5., 5.])
    a = group_advantages(r, 4)
    assert torch.allclose(a[:4].mean(), torch.tensor(0.), atol=1e-6)
    assert torch.allclose(a[4:], torch.zeros(4))            # identical rewards: no signal
    assert a[0] > 0 and a[1] < 0
    torch.testing.assert_close(group_advantages(r, 4, scale=False)[:4], torch.tensor([.5, -.5, -.5, .5]))


def test_on_policy_gradient_is_policy_gradient():
    """ratio == 1, no KL: d loss / d logp = -A / n_tokens (for 'grpo' per-sequence mean)."""
    torch.manual_seed(0)
    old = torch.randn(3, 5)
    logp = old.clone().requires_grad_()
    A = torch.tensor([1.0, -2.0, 0.5])
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]])
    loss, m = grpo_loss(logp, old, A, mask, beta=0.0)
    loss.backward()
    expected = -(A[:, None] * mask) / mask.sum(1, keepdim=True) / 3
    torch.testing.assert_close(logp.grad, expected)
    assert m["clip_frac"] == 0


def test_clipping_stops_gradient():
    old = torch.zeros(1, 2)
    logp = torch.tensor([[0.5, -0.5]], requires_grad=True)   # ratios e^.5=1.65 (clipped up), e^-.5=.61
    loss, m = grpo_loss(logp, old, torch.tensor([1.0]), torch.ones(1, 2), beta=0.0)
    loss.backward()
    assert logp.grad[0, 0] == 0                              # A>0 and ratio > 1+eps: no push further
    assert logp.grad[0, 1] != 0                              # A>0 and ratio < 1: still pushed up
    assert m["clip_frac"] == 0.5


def test_kl_zero_at_reference_and_positive_elsewhere():
    old = torch.randn(2, 4)
    _, m0 = grpo_loss(old, old, torch.zeros(2), torch.ones(2, 4), ref_logp=old, beta=1.0)
    assert m0["kl"] == pytest.approx(0.0, abs=1e-7)
    _, m1 = grpo_loss(old, old, torch.zeros(2), torch.ones(2, 4), ref_logp=old + 0.3, beta=1.0)
    assert m1["kl"] > 0


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo"])
def test_loss_types_run(loss_type):
    x = torch.randn(2, 3, requires_grad=True)
    loss, _ = grpo_loss(x, x.detach(), torch.tensor([1., -1.]), torch.ones(2, 3), loss_type=loss_type)
    loss.backward()
    assert torch.isfinite(x.grad).all()


def test_token_logprobs_matches_full_softmax():
    model = tiny_model("llama")
    ids = torch.randint(0, 320, (2, 12), device=DEVICE)
    am = torch.ones_like(ids)
    with original_rope():
        lp = token_logprobs(model, ids, am, logits_to_keep=5, chunk=3)
    with torch.no_grad(), original_rope():
        full = torch.log_softmax(model(input_ids=ids, attention_mask=am).logits.float(), -1)
    ref = full[:, -6:-1].gather(-1, ids[:, -5:, None]).squeeze(-1)
    torch.testing.assert_close(lp, ref, rtol=1e-5, atol=1e-5)


def _policy(seed=0):
    from peft import LoraConfig, get_peft_model
    m = get_peft_model(tiny_model("llama", bos_token_id=1, eos_token_id=2, seed=seed),
                       LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM",
                                  target_modules=TARGETS))
    randomize_lora_B(m)
    return m


def test_loop_runs_and_updates_lora(tmp_path):
    tok = sp_tokenizer(tmp_path)
    model = _policy()
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    loop = GRPOLoop(model, tok, [lambda p, c: [float(len(x)) for x in c]],
                    GRPOConfig(group_size=4, max_new_tokens=6, lr=1e-3, log=None))
    with original_rope():                                      # unpatched model: skip slow CPU interpreter
        stats = loop.step(["kari tofin", "zen ka"])
    assert all(k in stats for k in ["loss", "reward", "kl", "clip_frac", "grad_norm"])
    assert torch.isfinite(torch.tensor(stats["loss"]))
    changed = sum(not torch.equal(before[n], p) for n, p in model.named_parameters() if p.requires_grad)
    assert changed > 0
    base_frozen = all(not p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)
    assert base_frozen


def test_grpo_actually_learns(tmp_path):
    """Reward = how many 'zen' pieces appear. Mean reward must rise over training."""
    torch.manual_seed(0)
    tok = sp_tokenizer(tmp_path)
    model = _policy(seed=3)

    def zen_reward(prompts, completions):
        return [c.count("zen") / 3.0 for c in completions]

    history = []
    loop = GRPOLoop(model, tok, [zen_reward],
                    GRPOConfig(group_size=8, max_new_tokens=8, lr=2e-2, beta=0.0,
                               log=lambda s: history.append(s["reward"])))
    with original_rope():
        for _ in range(30):
            loop.step(["kari", "tofin lo"])
    early, late = sum(history[:5]) / 5, sum(history[-5:]) / 5
    assert late > early + 0.2, f"reward did not improve: {early:.3f} -> {late:.3f}"


def test_trl_grpo_trainer_with_patched_model(tmp_path):
    """TRL's full GRPOTrainer runs on a finchtune-patched LoRA model."""
    from datasets import Dataset
    import finchtune
    from finchtune.rl import make_trl_grpo_trainer

    tok = sp_tokenizer(tmp_path)
    model = _policy()
    finchtune.patch_model(model)
    ds = Dataset.from_dict({"prompt": ["kari", "tofin lo", "zen ka", "mi so"]})

    def zen(completions, **kw):
        return [c.count("zen") / 3 for c in completions]

    trainer = make_trl_grpo_trainer(
        model, tok, [zen], ds, output_dir=str(tmp_path / "out"), per_device_train_batch_size=4,
        num_generations=4, max_completion_length=6, max_steps=2, report_to="none", logging_steps=1,
        use_cpu=not torch.cuda.is_available(), bf16=False, learning_rate=1e-3)
    out = trainer.train()
    assert torch.isfinite(torch.tensor(out.training_loss))
