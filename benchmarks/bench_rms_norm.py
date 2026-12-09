"""Benchmark fused RMSNorm vs PyTorch eager. Needs a CUDA GPU.

    python benchmarks/bench_rms_norm.py

Reports time and effective memory bandwidth (GB/s). RMSNorm is memory-bound,
so GB/s close to your GPU's peak = kernel is doing its job.
"""
import torch
import triton

from finchtune.kernels.rms_norm import rms_norm, rms_norm_reference

assert torch.cuda.is_available(), "Benchmark needs a CUDA GPU (try free Colab T4)."

ROWS = 4 * 2048                     # batch 4 x seq 2048 tokens
from finchtune.hardware import default_dtype
DTYPE = default_dtype()                     # bf16 on Ampere+, fp16 on T4 (bf16 is emulated there)
print(f"dtype: {DTYPE}")


def bench(N, fn, backward=False):
    x = torch.randn(ROWS, N, device="cuda", dtype=DTYPE, requires_grad=backward)
    w = torch.ones(N, device="cuda", dtype=DTYPE, requires_grad=backward)
    if backward:
        y = fn(x, w)
        dy = torch.randn_like(y)
        return triton.testing.do_bench(lambda: y.backward(dy, retain_graph=True), grad_to_none=[x, w])
    return triton.testing.do_bench(lambda: fn(x, w))


def gbps(N, ms, passes):
    return passes * ROWS * N * torch.finfo(DTYPE).bits // 8 / (ms * 1e-3) / 1e9


print(f"{'hidden':>7} | {'fwd torch':>10} {'fwd finch':>10} {'speedup':>7} | "
      f"{'bwd torch':>10} {'bwd finch':>10} {'speedup':>7} | finch fwd GB/s")
for N in [1024, 2048, 4096, 8192]:
    ft, ff = bench(N, rms_norm_reference), bench(N, rms_norm)
    bt, bf = bench(N, rms_norm_reference, True), bench(N, rms_norm, True)
    print(f"{N:>7} | {ft:>8.3f}ms {ff:>8.3f}ms {ft/ff:>6.2f}x | "
          f"{bt:>8.3f}ms {bf:>8.3f}ms {bt/bf:>6.2f}x | {gbps(N, ff, 2):>8.0f}")
