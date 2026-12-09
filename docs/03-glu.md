# 03 · Fused SwiGLU / GeGLU

## What it is
Every Llama-family MLP is `down(act(gate(x)) * up(x))`. The middle part is the gated activation:

```
h = act(e) * g        e = gate(x), g = up(x)
```

| Model family | act | name |
|---|---|---|
| Llama, Qwen, Mistral | `silu(e) = e·σ(e)` | SwiGLU |
| Gemma | `gelu(e)` (tanh approx) | GeGLU |
| some encoders / T5 v1.1 | `gelu(e)` (exact, erf) | GeGLU |

## Why fuse
- `e` and `g` are `[tokens, intermediate]`, and the intermediate size is ~3.5× hidden (14336 for Llama-3-8B). These are **the largest activations in the model**.
- Eager runs `act(e)` (a full temp) and then multiplies by `g`. Autograd also keeps `act(e)` alive for the backward pass.
- The fused kernel reads `e` and `g`, writes `h`, and keeps only `e` and `g` for backward. It **recomputes** `act(e)` and `act'(e)` in registers, because recomputing is cheaper than a memory round-trip.

## Derivatives (in the kernel's `_act_and_grad`)
- **Product rule:** `dg = dh · act(e)` and `de = dh · g · act'(e)`
- **silu:** with `s = σ(e)`, `silu'(e) = s·(1 + e·(1 − s))`
- **gelu exact:** `gelu'(e) = Φ(e) + e·φ(e)`, where Φ is the normal CDF and φ its PDF
- **gelu tanh:** with `k = √(2/π)(e + 0.044715e³)` and `t = tanh(k)`, `gelu'(e) = ½(1+t) + ½e(1−t²)·√(2/π)(1 + 3·0.044715e²)`

## Gotchas
- **Compute in fp32**, then cast back. `σ` and `erf` lose precision fast in bf16.
- **`tanh` via `2σ(2k) − 1`** keeps the code portable, including in Triton's CPU interpreter. Clamp `k` to ±15 to avoid `exp` overflow (tanh is already exactly ±1 there).
- **Gemma's activation is gelu *tanh*** (`gelu_pytorch_tanh`). Using exact gelu gives silently slightly-wrong outputs.
- **Fused `gate_up_proj`** (Phi-3 and others) gives `e`, `g` as non-contiguous halves of one tensor. This version copies them. A stride-aware version could skip the copy.

## Exercises
1. Derive `silu'` from `σ' = σ(1 − σ)`.
2. **Unsloth's memory trick:** write `de` and `dg` *into the buffers of `e` and `g`* (in-place backward). Why is that safe here? Measure the peak-memory drop.
3. Make the kernel stride-aware so fused `gate_up_proj` halves need no copy.
4. Add `relu²` (used in some recent models) as a 4th activation, with tests.
