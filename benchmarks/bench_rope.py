"""Benchmark fused RoPE vs HF-style eager. Needs a CUDA GPU.

    python benchmarks/bench_rope.py

Config mimics Llama-3-8B attention: 32 q heads, 8 kv heads (GQA), head_dim 128.
"""
import torch
import triton

from finchtune.kernels.rope import fast_rope, rope_cos_sin, rope_reference

assert torch.cuda.is_available(), "Benchmark needs a CUDA GPU (try free Colab T4)."

B, H, HKV, D = 4, 32, 8, 128
from finchtune.hardware import default_dtype
DTYPE = default_dtype()                     # bf16 on Ampere+, fp16 on T4 (bf16 is emulated there)
print(f"dtype: {DTYPE}")


def setup(S, grad):
    q = torch.randn(B, S, H, D, device="cuda", dtype=DTYPE).transpose(1, 2).requires_grad_(grad)
    k = torch.randn(B, S, HKV, D, device="cuda", dtype=DTYPE).transpose(1, 2).requires_grad_(grad)
    pos = torch.arange(S, device="cuda")[None]
    cos, sin = rope_cos_sin(pos, D, dtype=DTYPE)
    return q, k, cos, sin


def bench(S, fn, backward=False):
    q, k, cos, sin = setup(S, backward)
    if not backward:
        return triton.testing.do_bench(lambda: fn(q, k, cos, sin))
    oq, ok = fn(q, k, cos, sin)
    gq, gk = torch.randn_like(oq), torch.randn_like(ok)
    return triton.testing.do_bench(
        lambda: torch.autograd.backward((oq, ok), (gq, gk), retain_graph=True), grad_to_none=[q, k])


print(f"{'seq':>6} | {'fwd eager':>10} {'fwd finch':>10} {'speedup':>7} | "
      f"{'bwd eager':>10} {'bwd finch':>10} {'speedup':>7}")
for S in [512, 1024, 2048, 4096]:
    fe, ff = bench(S, rope_reference), bench(S, fast_rope)
    be, bf = bench(S, rope_reference, True), bench(S, fast_rope, True)
    print(f"{S:>6} | {fe:>8.3f}ms {ff:>8.3f}ms {fe/ff:>6.2f}x | {be:>8.3f}ms {bf:>8.3f}ms {be/bf:>6.2f}x")
