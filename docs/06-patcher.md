# 06 · Patching a Hugging Face model

## The idea
Don't rewrite the model; swap pieces of it at runtime. `finchtune.patch_model(model)` walks the module tree and replaces `forward` **on each instance**:

| Piece | Detected by | Replaced with |
|---|---|---|
| RMSNorm | class name ends in `RMSNorm` (not Gemma) | `rms_norm` kernel |
| RoPE | `apply_rotary_pos_emb` in the model's modeling module | `fast_rope` |
| Gated MLP | has `gate_proj`, `up_proj`, `down_proj` | `lora_mlp` (or `glu` if no LoRA) |
| PEFT LoRA Linear | has `base_layer` + `lora_A` | `lora_linear` |
| CausalLM forward | `labels` passed | backbone → `fused_linear_cross_entropy` |

## Rules that keep it safe
- **Fall back, never guess.** Every patched forward checks its assumptions on each call (LoRA dropout 0, one active adapter, no DoRA, full rotary, no bias in the MLP, no logit softcapping). Anything else runs the original HF code.
- **Resolve layers at call time.** The MLP patch looks up `gate_proj` etc. on each call, so patching **before or after** `get_peft_model` both work. Re-calling `patch_model` only picks up new LoRA layers.
- **Generation is untouched.** Without `labels`, the original forward runs, and the patched RoPE and RMSNorm still give the same tokens (tested).
- **Gradient accumulation** is handled: `num_items_in_batch` (the global token count) is passed through to the loss.
- **Instance-level, except RoPE.** RoPE is a module-level function in HF, so it's replaced in that module. `finchtune.patcher.original_rope()` switches it back temporarily; the tests use it so the reference really is HF's code.

## How it's tested (`tests/test_patcher.py`)
- Tiny random Llama, Qwen2, Qwen3 and Mistral models (no downloads).
- **Full fine-tune:** loss and *every* parameter gradient match unpatched HF.
- **LoRA:** loss and every LoRA gradient match plain PEFT, whether patched before or after PEFT.
- **Greedy generation** is identical.
- **`test_fast_paths_actually_run`** counts calls into each kernel, so a silent fallback fails the test.

## Step 0: the baseline (`benchmarks/bench_train.py`)
The same LoRA run (r=16, all linears, gradient checkpointing, AdamW) is done twice, plain HF+PEFT vs finchtune, reporting tokens/s and peak GPU memory. On a GPU:
```bash
python benchmarks/bench_train.py --model Qwen/Qwen2.5-0.5B --batch 4 --seq 1024
```
That number is the v0.1 launch bar.

## Exercises
1. Add Gemma support: RMSNorm with `(1 + w)` and `gelu_tanh`. Which tests need a new tiny config?
2. TRL's SFTTrainer brings its own fused LM head (`fused_lm_head=True`), and our forward steps aside for it. Compare its memory with ours.
3. Patch attention's `q, k, v` LoRA projections as one fused op that reads `x` once.
