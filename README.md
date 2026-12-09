# finchtune 🐦

**Fast LLM fine-tuning you can read in a weekend.**

Unsloth proved that hand-written GPU kernels make fine-tuning ~2x faster with far less memory. It is also 330k+ lines.
finchtune aims for the same core wins in **under 5k lines**, where every kernel comes with:

- a plain PyTorch reference it is tested against
- a benchmark that shows the speedup
- a short write-up in `docs/` explaining the math

Darwin's finches adapted to their environment. Fine-tuning adapts a model. Hence the name.

## Status

| # | Milestone | Status |
|---|-----------|--------|
| 0 | **Baseline bench**: HF+PEFT vs finchtune LoRA training (`bench_train.py`) | ✅ (run on GPU for numbers) |
| 1 | **Fused RMSNorm** (fwd + bwd) | ✅ |
| 2 | **Fused RoPE** (fwd + bwd, GQA, packed positions) | ✅ |
| 3 | **Fused SwiGLU / GeGLU** (silu, gelu, gelu-tanh; fwd + bwd) | ✅ |
| 4 | **Chunked cross-entropy** (Triton CE + fused linear CE, no full logits) | ✅ |
| 5 | **Fused LoRA** (linear + MLP, custom autograd, recomputes big activations) | ✅ |
| 6 | **Model patcher** (Llama, Mistral, Qwen2, Qwen3; verified vs HF/PEFT grads) | ✅ |
| 7 | **4-bit QLoRA** (NF4 quantizer + Triton dequant, bit-exact vs bitsandbytes) | ✅ |
| 8 | **Offloaded gradient checkpointing** (layer inputs in pinned CPU RAM) | ✅ |
| 9 | **Export**: LoRA / merged safetensors / GGUF (llama.cpp output == HF, tested) | ✅ |
| 10 | **GRPO** (own readable loop + TRL wrapper; learns on a toy reward, tested) | ✅ |
| 11 | `finch` CLI + Colab notebooks | ⬜ |

**v0.1 launch bar:** milestones 0–6. Show a 1B model LoRA on a free Colab T4 that runs measurably faster than plain PEFT.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q                               # runs on CPU via Triton interpreter if no GPU
python benchmarks/bench_rms_norm.py     # needs a CUDA GPU
python benchmarks/bench_rope.py
python benchmarks/bench_glu.py
python benchmarks/bench_cross_entropy.py
python benchmarks/bench_train.py --model Qwen/Qwen2.5-0.5B   # the headline number
```

```python
from finchtune import FinchModel
model, tok = FinchModel.from_pretrained("Qwen/Qwen2.5-0.5B", load_in_4bit=True)  # loads, 4-bit, patches
model = FinchModel.add_lora(model, r=16)                        # LoRA + offloaded checkpointing
loss = model(**batch).loss                                       # fused CE, no full logits
```

Export:

```python
from finchtune.export import save_merged, save_gguf
save_merged(model, tok, "out/merged")               # HF safetensors, LoRA merged
save_gguf(model, tok, "out/gguf", quant="q4_k_m")  # llama.cpp / Ollama / LM Studio
```

Reinforcement learning (GRPO):

```python
from finchtune.rl import GRPOLoop, GRPOConfig
def correct(prompts, completions): return [1.0 if "42" in c else 0.0 for c in completions]
loop = GRPOLoop(model, tok, [correct], GRPOConfig(group_size=8))
for batch in prompt_batches: loop.step(batch)
```

Or patch any HF model you already have: `finchtune.patch_model(model)`.

Individual kernels:

```python
from finchtune.kernels import rms_norm, fast_rope, swiglu
y = rms_norm(x, weight, eps=1e-6)       # drop-in, differentiable
q, k = fast_rope(q, k, cos, sin)        # drop-in for HF apply_rotary_pos_emb
h = swiglu(gate_proj(x), up_proj(x))    # = silu(gate) * up
```

## Layout

```
finchtune/kernels/   Triton kernels (one file each, reference impl alongside)
finchtune/lora.py    LoRA linear + fused LoRA MLP (hand-written autograd)
finchtune/patcher.py swaps kernels into HF models
finchtune/model.py   FinchModel.from_pretrained / add_lora
finchtune/quant.py   NF4 4-bit quantizer, Triton dequant, Linear4bit
finchtune/checkpoint.py  gradient checkpointing with CPU offload
finchtune/export.py  merge LoRA, save safetensors, GGUF via llama.cpp
finchtune/rl/        GRPO: loss, advantages, chunked log-probs, training loop
tests/               correctness vs PyTorch (fwd + bwd)
benchmarks/          speed vs PyTorch eager
docs/                one write-up per kernel: the math, the trick, the gotchas
```

## License

Apache-2.0. Written from scratch. Inspired by the ideas in Unsloth (Apache-2.0), but finchtune is independent and not affiliated with it.
