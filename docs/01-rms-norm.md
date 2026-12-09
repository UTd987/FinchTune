# 01 · Fused RMSNorm

## What it is
`y = x / sqrt(mean(x²) + eps) * w`. This is LayerNorm without mean-centering or bias. Every Llama-family block calls it twice, plus once at the end.

## Why fuse
- In PyTorch eager, this is about 6 kernels: pow, mean, add, rsqrt, mul, mul. Each one is a full round-trip to GPU memory.
- The math is cheap and memory traffic is the cost, so the kernel is **memory-bound**.
- Fused, the kernel reads `x` once and writes `y` once, which is about 3–6x less traffic.
- For the backward pass, it saves only `rstd`, a single float per row. Eager autograd keeps every intermediate tensor.

## The kernel (`finchtune/kernels/rms_norm.py`)
- **Forward:** one Triton program per row. It loads the row, sums squares in fp32, computes `rstd`, writes `y`, and stores `rstd`.
- **Backward:** with `x̂ = x·rstd` and `g = dy·w`:
  - `dx = rstd · (g − x̂ · mean(g·x̂))`
  - `dw = Σ_rows dy·x̂`
- **dw trick:** each program loops over a chunk of rows and accumulates a partial `dw` in registers. The host then sums those partials. This needs no atomics and gives deterministic results.

## Gotchas
- **Accumulate in fp32**, even when inputs are bf16. Summing 4096 squares in bf16 loses precision.
- **`BLOCK` must be a power of 2** that is ≥ the hidden size. Mask out the tail.
- **Gemma** uses `(1 + w)` in place of `w`. Add a flag when you patch Gemma.

## Exercises
1. Derive the `dx` formula yourself. Hint: `rstd` depends on every element of `x`.
2. Replace the partial-sum `dw` with `tl.atomic_add`. Benchmark it and check whether results stay bit-identical between runs.
3. Fuse the residual add (`x = x + residual`, then norm). This is Unsloth's `fused_add_rms_layernorm`.
