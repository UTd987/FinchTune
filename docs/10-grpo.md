# 10 · GRPO: reinforcement learning without a critic

## The idea (DeepSeekMath, R1)
1. For each prompt, **sample a group** of G completions.
2. **Score** them with reward functions (correct answer? right format? length?).
3. A completion's **advantage** is its reward relative to its own group: `A = (r − mean) / std`.
4. Push up the likelihood of above-average completions and push down below-average ones. Use PPO's clipped ratio so a single update can't move too far.

There's no value network: the group *is* the baseline. That halves memory compared with PPO.

## The loss (`finchtune/rl/grpo.py::grpo_loss`)
```
ratio = exp(logp − logp_old)
loss  = −min(ratio·A, clip(ratio, 1−ε_low, 1+ε_high)·A)  +  β·KL
KL    = exp(ref − logp) − (ref − logp) − 1        # "k3": ≥ 0, unbiased
```

Three ways to average the per-token loss (`loss_type`):

| | normaliser | why |
|---|---|---|
| `grpo` | per-sequence mean, then mean over sequences | original paper; long answers get less weight per token |
| `dapo` | sum over all tokens / total tokens | every token counts equally (default here) |
| `dr_grpo` | sum / (B × T) | constant normaliser, removes the length bias entirely |

- **DAPO's "clip-higher":** `ε_high = 0.28 > ε_low = 0.2`. This lets low-probability good tokens grow faster, which keeps exploration alive.
- **Dr. GRPO:** set `scale_rewards=False` to skip dividing by std.

## The free reference model
- The KL term needs the original model's log-probs.
- With LoRA, that's the same model with **adapters disabled** (`model.disable_adapter()`), so no second copy is kept in memory.

## Memory: `token_logprobs`
- Log-probs of completion tokens come from the backbone once.
- The LM head runs in **token chunks under checkpoint**, so only one `[chunk, vocab]` logits block exists in both forward and backward.

## Two ways to train
- **`GRPOLoop`:** about 100 readable lines covering generate → reward → advantages → old/ref log-probs → clipped update. Use it to learn and hack.
- **`make_trl_grpo_trainer`:** the same patched model in TRL's `GRPOTrainer`, for vLLM generation, multi-GPU and logging. Tested with a finchtune-patched model.

## Proof it learns (`tests/test_grpo.py::test_grpo_actually_learns`)
- A tiny random model is rewarded for emitting the word "zen".
- Mean reward climbs from about 0.27 to about 0.9 in 30 steps on CPU.
- The tests also check the math directly: the on-policy gradient equals `−A/n`, clipping zeroes the gradient exactly where it should, and KL is 0 at the reference.

## Exercises
1. Write a math reward: parse `\boxed{...}` and compare it to the answer. Add a format reward for `<think>...</think>`.
2. Set `updates_per_batch=4` and watch `clip_frac` rise. Why does clipping only matter then?
3. Implement GSPO (sequence-level ratio) as a 4th `loss_type`.
