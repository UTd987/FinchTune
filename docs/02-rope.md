# 02 · Fused RoPE

## What it is
Rotary Position Embedding encodes a token's position by **rotating** its query and key vectors.
- The head dim `D` is split into `D/2` pairs, and each pair rotates by the angle `pos · θᵢ`, where `θᵢ = base^(−2i/D)`.
- Since `q·k` depends only on the angle *difference*, attention scores end up depending on **relative** position.

HF's "rotate_half" layout pairs feature `i` with feature `i + D/2`:
```
y1 = x1·cos − x2·sin
y2 = x2·cos + x1·sin
```

## Why fuse
- Eager PyTorch runs slice, slice, neg, cat, mul, mul and add. That creates several full-size temporary tensors, for both `q` and `k`, in every layer.
- The fused kernel reads `x` once and writes `y` once.

## The kernel (`finchtune/kernels/rope.py`)
- **Grid:** `(seq, heads, batch)`, so each program rotates one head-vector.
- Only the first half of `cos`/`sin` is loaded, because HF stores them duplicated as `[c, c]`.
- **Stride-aware:** it works directly on the transposed `[B,S,H,D] → [B,H,S,D]` view HF produces, with no `.contiguous()` copy.
- **Per-batch positions:** `cos`/`sin` can have shape `[B,S,D]` (packed or offset sequences) or `[1,S,D]` (shared). A batch stride of 0 handles broadcasting.

## Backward: the elegant part
- A rotation is an orthogonal matrix, so its transpose (which is what the backward pass needs) equals its inverse, which is rotation by `−θ`.
- So: `dx = rope(dy, cos, −sin)`. The **same kernel** runs with `sin` negated.
- No activations need saving. Only `cos`/`sin` are kept, and every layer already shares them.

## Gotchas
- **Two layouts exist.** HF uses rotate-half (`i ↔ i+D/2`). The original paper and Meta's code use interleaved pairs (`2i ↔ 2i+1`). Loading weights trained in one layout with the other's RoPE silently breaks the model.
- **Precision:** compute `cos`/`sin` in fp32 for long contexts. bf16 angles drift at large positions.
- **Scaled variants:** Llama-3.1, YaRN and NTK scaling only change how `cos`/`sin` are built. The kernel stays the same.

## Exercises
1. Prove that `rope(q, m)·rope(k, n)` depends only on `m − n`. Then check it numerically with `rope_cos_sin`.
2. Fuse q and k into one launch (grid over `H + Hkv` heads). This is what Unsloth does. Benchmark the gain.
3. Make it in-place (write `y` into `x`'s memory). When is that safe under autograd?
4. Add the interleaved layout behind a flag, and test it against a reference you write yourself.
