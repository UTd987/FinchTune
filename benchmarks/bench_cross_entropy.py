"""Peak memory + time: fused linear CE vs standard (logits then CE). Needs CUDA.

    python benchmarks/bench_cross_entropy.py

Shape mimics Llama-3-8B head: hidden 4096, vocab 128256, 8192 tokens.
"""
import torch
import triton

from finchtune.kernels.cross_entropy import cross_entropy_reference, fused_linear_cross_entropy

assert torch.cuda.is_available(), "Benchmark needs a CUDA GPU."
N, H, V = 8192, 4096, 128256
from finchtune.hardware import default_dtype
DTYPE = default_dtype()                     # bf16 on Ampere+, fp16 on T4 (bf16 is emulated there)
print(f"dtype: {DTYPE}")


def standard(h, w, y):
    return cross_entropy_reference(h @ w.t(), y)


def fused(h, w, y):
    return fused_linear_cross_entropy(h, w, y, chunk_size=1024)


def run(fn):
    h = torch.randn(N, H, device="cuda", dtype=DTYPE, requires_grad=True)
    w = torch.randn(V, H, device="cuda", dtype=DTYPE) * 0.02           # frozen, LoRA-style
    y = torch.randint(0, V, (N,), device="cuda")
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn(h, w, y).backward()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 1e9
    ms = triton.testing.do_bench(lambda: fn(h, w, y).backward(), grad_to_none=[h])
    return ms, peak


for name, fn in [("standard", standard), ("finch fused", fused)]:
    ms, peak = run(fn)
    print(f"{name:>12}: {ms:8.1f} ms fwd+bwd | peak extra memory {peak:6.2f} GB")
