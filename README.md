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
| 0 | Baseline: plain PEFT + TRL LoRA run, record speed/VRAM | ⬜ |
| 1 | **Fused RMSNorm** (fwd + bwd) | ✅ |
| 2 | Fused RoPE | ⬜ |
| 3 | Fused SwiGLU / GeGLU | ⬜ |
| 4 | Chunked cross-entropy (never materialize full logits) | ⬜ |
| 5 | Fused LoRA MLP w/ custom autograd | ⬜ |
| 6 | Model patcher: swap layers into HF Llama/Qwen | ⬜ |
| 7 | 4-bit QLoRA (NF4 dequant kernel) | ⬜ |
| 8 | Smart gradient checkpointing (CPU offload) | ⬜ |
| 9 | Export: merge LoRA → safetensors / GGUF | ⬜ |
| 10 | GRPO (RL) on top of TRL | ⬜ |
| 11 | `finch` CLI + Colab notebooks | ⬜ |

**v0.1 launch bar:** milestones 0–6. Show a 1B model LoRA on a free Colab T4 that runs measurably faster than plain PEFT.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q                               # runs on CPU via Triton interpreter if no GPU
python benchmarks/bench_rms_norm.py     # needs a CUDA GPU
```

```python
from finchtune.kernels import rms_norm
y = rms_norm(x, weight, eps=1e-6)       # drop-in, differentiable
```

## Layout

```
finchtune/kernels/   Triton kernels (one file each, reference impl alongside)
tests/               correctness vs PyTorch (fwd + bwd)
benchmarks/          speed vs PyTorch eager
docs/                one write-up per kernel: the math, the trick, the gotchas
```

## License

Apache-2.0. Written from scratch. Inspired by the ideas in Unsloth (Apache-2.0), but finchtune is independent and not affiliated with it.
