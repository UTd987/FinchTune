# finchtune 🐦

**Fast LLM fine-tuning you can read in a weekend.**

[![tests](https://github.com/UTd987/FinchTune/actions/workflows/tests.yml/badge.svg)](https://github.com/UTd987/FinchTune/actions/workflows/tests.yml)

Hand-written GPU kernels make LoRA fine-tuning faster and leaner (Unsloth proved it), but production codebases for this run to hundreds of thousands of lines. finchtune does the core of it in **about 2,000 lines of Python + Triton**, and every piece comes with:

- **a reference** in plain PyTorch it is tested against (forward *and* gradients)
- **a benchmark** script
- **a write-up** in [`docs/`](docs/) with the math, the trick, the gotchas, and exercises

Darwin's finches adapted to their environment. Fine-tuning adapts a model. Hence the name.

## Install

```bash
pip install "finchtune[train] @ git+https://github.com/UTd987/FinchTune.git"
finch info
```

Or open a notebook on a free Colab T4:

| Notebook | What it does |
|---|---|
| [01 Quickstart SFT](notebooks/01_quickstart_sft.ipynb) | QLoRA Qwen2.5-0.5B on Alpaca → chat → GGUF |
| [02 Benchmarks](notebooks/02_benchmarks.ipynb) | GPU test suite + every benchmark + HF-vs-finchtune training |
| [03 GRPO on GSM8K](notebooks/03_grpo_gsm8k.ipynb) | reinforcement learning with correctness + format rewards |

## Use it

**Command line**

```bash
finch train --model Qwen/Qwen2.5-0.5B-Instruct --data my_data.jsonl --4bit \
            --out runs/my-model --save lora gguf:q4_k_m
finch export --base Qwen/Qwen2.5-0.5B-Instruct --adapter runs/my-model/lora --save merged
```

`--data` takes a local `.jsonl/.json/.csv/.parquet` file or a Hub dataset whose rows are `{"messages": [...]}`, `{"prompt", "completion"}` or `{"text"}`.

**Python**

```python
from finchtune import FinchModel
model, tok = FinchModel.from_pretrained("Qwen/Qwen2.5-0.5B", load_in_4bit=True)  # NF4 + patched kernels
model = FinchModel.add_lora(model, r=16)       # LoRA + CPU-offloaded gradient checkpointing
loss = model(**batch).loss                      # fused linear cross-entropy, no full logits
```

Works with TRL's `SFTTrainer` / `GRPOTrainer`. Pass `gradient_checkpointing=False` there, since finchtune's is already on. To patch any HF model you already have, call `finchtune.patch_model(model)`.

**Export**

```python
from finchtune.export import save_lora, save_merged, save_gguf
save_lora(model, "out/lora")                        # adapters only
save_merged(model, tok, "out/merged")               # HF safetensors, LoRA merged (also from 4-bit)
save_gguf(model, tok, "out/gguf", quant="q4_k_m")  # llama.cpp / Ollama / LM Studio
```

**Reinforcement learning (GRPO)**

```python
from finchtune.rl import GRPOLoop, GRPOConfig
def correct(prompts, completions): return [1.0 if "42" in c else 0.0 for c in completions]
loop = GRPOLoop(model, tok, [correct], GRPOConfig(group_size=8))
for prompts in prompt_batches:
    loop.step(prompts)
```

## What's inside

| # | Piece | Where | Write-up |
|---|---|---|---|
| 1 | Fused RMSNorm (fwd + bwd) | `kernels/rms_norm.py` | [01](docs/01-rms-norm.md) |
| 2 | Fused RoPE (GQA, packed positions, stride-aware) | `kernels/rope.py` | [02](docs/02-rope.md) |
| 3 | Fused SwiGLU / GeGLU (silu, gelu, gelu-tanh) | `kernels/glu.py` | [03](docs/03-glu.md) |
| 4 | Chunked cross-entropy + fused linear CE | `kernels/cross_entropy.py` | [04](docs/04-cross-entropy.md) |
| 5 | LoRA with hand-written autograd, fused LoRA MLP | `lora.py` | [05](docs/05-lora.md) |
| 6 | HF model patcher (Llama, Mistral, Qwen2, Qwen3) | `patcher.py` | [06](docs/06-patcher.md) |
| 7 | 4-bit NF4 quantizer + Triton dequant (QLoRA) | `quant.py` | [07](docs/07-nf4.md) |
| 8 | Gradient checkpointing with CPU offload | `checkpoint.py` | [08](docs/08-offloaded-checkpointing.md) |
| 9 | Export: LoRA, merged, GGUF | `export.py` | [09](docs/09-export.md) |
| 10 | GRPO: loss variants, readable loop, TRL wrapper | `rl/grpo.py` | [10](docs/10-grpo.md) |
| 11 | `finch` CLI + Colab notebooks | `cli.py`, `notebooks/` | this README |

## Benchmarks (Tesla T4, free Colab)

**LoRA training, same model, data and settings** (`bench_train.py`, Qwen2.5-0.5B, r=16, batch 4 × 1024 tokens):

| | tokens/s | peak GPU memory |
|---|---|---|
| HF + PEFT | 599 | 8.77 GB |
| **finchtune** | **617** | **2.88 GB** |
| | 1.03x | **3.0x less** |

First-step loss is identical (13.4601 vs 13.4600). Today the win is **memory, not speed**: at this size the matmuls dominate. Use the freed memory for bigger batches or longer context.

**Kernels vs PyTorch eager** (bf16):

| Kernel | forward | backward | memory |
|---|---|---|---|
| RMSNorm (hidden 1k–8k) | 9.6–10.1x | 10–17x | about 230 GB/s, ~70% of T4 peak |
| RoPE (Llama-3-8B heads, seq 512–4k) | 4.2–4.8x | 6.8–7.8x | |
| SwiGLU / GeGLU (8k × 14336) | 6.7–6.9x | 5.4x | 3.29 → 0.94 GB |
| Linear + cross-entropy (8k tokens × 128k vocab) | fwd+bwd 1.06x | | **12.6 → 1.4 GB** (standard nearly OOMs on 15 GB) |

These numbers were measured in **bf16, which the T4 only emulates**. The benchmarks now pick fp16 on pre-Ampere GPUs (`finchtune.hardware.default_dtype()`); T4 numbers will be updated after a re-run. Reproduce: [`notebooks/02_benchmarks.ipynb`](notebooks/02_benchmarks.ipynb).

## What's verified (and what isn't yet)

Verified by the test suite (110+ tests). The **full suite passes on a Tesla T4** with compiled Triton kernels (111 passed; the 3 GGUF tests skip there without llama.cpp), and on CPU in CI:
- Every kernel matches PyTorch in forward and backward.
- Patched Llama, Mistral, Qwen2 and Qwen3 match unpatched HF/PEFT on loss and every gradient, in full fine-tune and LoRA, patched before or after PEFT. Greedy generation is identical.
- A guard test fails if any fast path silently falls back to HF code.
- NF4 quantization is **bit-identical to bitsandbytes**.
- Offloaded checkpointing gives the same gradients as no checkpointing.
- A GGUF export run in **llama.cpp produces the same greedy text as HF**. That covers the Q/K permutation and the tokenizer.
- GRPO **learns**: on a toy reward, mean reward goes from 0.27 to about 0.9 in 30 steps.
- The CLI trains, saves and re-exports, end to end.

**Not yet:** a training speedup. Kernels are 4–17x faster in isolation, but end-to-end LoRA training is at parity on a 0.5B model. CI runs the tests on CPU through Triton's interpreter. On a GPU, the same tests run the compiled kernels.

## Develop

```bash
git clone https://github.com/UTd987/FinchTune && cd FinchTune
pip install -e ".[train,dev]"
pytest -q                                   # CPU works (Triton interpreter); GPU runs compiled kernels
python benchmarks/bench_train.py --model Qwen/Qwen2.5-0.5B   # GPU: HF+PEFT vs finchtune
```

GGUF tests need llama.cpp: `python -c "from finchtune.export import install_llama_cpp; install_llama_cpp()"`, or set `FINCHTUNE_LLAMA_CPP` to point at a checkout. Without it, they skip.

## License

Apache-2.0. Written from scratch. Inspired by ideas popularised by Unsloth, QLoRA, Liger Kernel, DeepSeek (GRPO) and DAPO; not affiliated with any of them.
