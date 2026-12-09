"""Benchmark fused SwiGLU/GeGLU vs PyTorch eager. Needs a CUDA GPU.

    python benchmarks/bench_glu.py

Shape mimics Llama-3-8B MLP: 4 x 2048 tokens, intermediate size 14336.
Also reports peak memory for fwd+bwd, the main win.
"""
import torch
import triton

from finchtune.kernels.glu import glu, glu_reference

assert torch.cuda.is_available(), "Benchmark needs a CUDA GPU (try free Colab T4)."

TOKENS, INTER = 4 * 2048, 14336
from finchtune.hardware import default_dtype
DTYPE = default_dtype()                     # bf16 on Ampere+, fp16 on T4 (bf16 is emulated there)
print(f"dtype: {DTYPE}")


def inputs(grad):
    e = torch.randn(TOKENS, INTER, device="cuda", dtype=DTYPE, requires_grad=grad)
    g = torch.randn(TOKENS, INTER, device="cuda", dtype=DTYPE, requires_grad=grad)
    return e, g


def time_fwd(fn, act):
    e, g = inputs(False)
    return triton.testing.do_bench(lambda: fn(e, g, act))


def time_bwd(fn, act):
    e, g = inputs(True)
    h = fn(e, g, act)
    dh = torch.randn_like(h)
    return triton.testing.do_bench(lambda: h.backward(dh, retain_graph=True), grad_to_none=[e, g])


def peak_mem_gb(fn, act):
    e, g = inputs(True)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn(e, g, act).backward(torch.ones(TOKENS, INTER, device="cuda", dtype=DTYPE))
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 1e9


print(f"{'act':>9} | {'fwd eager':>10} {'fwd finch':>10} {'x':>5} | "
      f"{'bwd eager':>10} {'bwd finch':>10} {'x':>5} | {'mem eager':>9} {'mem finch':>9}")
for act in ["silu", "gelu", "gelu_tanh"]:
    fe, ff = time_fwd(glu_reference, act), time_fwd(glu, act)
    be, bf = time_bwd(glu_reference, act), time_bwd(glu, act)
    me, mf = peak_mem_gb(glu_reference, act), peak_mem_gb(glu, act)
    print(f"{act:>9} | {fe:>8.3f}ms {ff:>8.3f}ms {fe/ff:>4.1f}x | "
          f"{be:>8.3f}ms {bf:>8.3f}ms {be/bf:>4.1f}x | {me:>7.2f}GB {mf:>7.2f}GB")
