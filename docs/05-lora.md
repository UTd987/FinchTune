# 05 · LoRA with hand-written autograd

## LoRA in one line
`y = x·Wᵀ + s·(x·Aᵀ)·Bᵀ`
- `W` is frozen.
- `A` (`r×in`) and `B` (`out×r`) are trained, with `s = α/r`.
- `B` starts at zero, so training starts from the base model exactly.

## Backward, by hand (`finchtune/lora.py::_bwd`)
With `xa = x·Aᵀ` (saved, tiny: `N×r`):
```
dB  = s · dyᵀ · xa
dxa = s · dy · B
dA  = dxaᵀ · x
dx  = dy · W + dxa · A
```
No `dW` is ever formed. Every matmul above is either tiny (rank `r`) or one you'd do anyway.

## The fused MLP (`lora_mlp`)
`y = down( act(gate(x)) * up(x) )`

| Saved for backward | autograd (PEFT) | finchtune |
|---|---|---|
| `x` | ✔ | ✔ |
| `e = gate(x)`, `g = up(x)` | ✔ | ✔ |
| `act(e)` | ✔ | ✘ recomputed in-kernel |
| `h = act(e)·g` | ✔ | ✘ recomputed in backward |
| `x·Aᵀ` per adapter | ✔ | ✔ (tiny) |

The two dropped tensors are `[tokens × intermediate]`. For Llama-3-8B at 8k tokens in bf16 that's ~235 MB each, **per layer**, freed.

**Backward order:**
1. Recompute `h`.
2. Down-proj backward gives `dh`.
3. The fused GLU backward gives `de, dg`.
4. Gate and up backward give `dx`, summed.

## Design choices
- **Weight getter** (`get_W: () -> Tensor`) in place of a weight tensor. In step 7 the base weight is 4-bit, and the getter dequantizes on demand, so the full-precision weight lives only for the duration of one matmul.
- **`lora_dropout = 0` only.** Dropout means saving a second, masked copy of `x` per adapter. Unsloth makes the same call.

## Exercises
1. Count FLOPs: forward + backward of one LoRA linear vs a full fine-tune of the same layer, for `r = 16`, `in = out = 4096`.
2. Add a fused attention-projection path (`q, k, v` share the same `x`, so compute `x` once and save it once).
3. Implement DoRA (magnitude + direction). What extra must backward save?
