# 04 · Chunked cross-entropy

## The problem
The last layer of an LM is `logits = hidden @ W_vocabᵀ`, followed by cross-entropy.
- With Llama-3's 128k vocab and 8192 tokens, `logits` in fp32 is **4.2 GB**.
- The usual softmax/gradient copies on top of it make it **8–12 GB**.
- For small models this is often more memory than the whole model.

## Level 1: Triton CE kernel (`cross_entropy`)
- **Loss per token:** `lse(x) − x[label]`, where `lse = log Σ exp(x)`.
- **Online logsumexp:** the kernel streams the vocab in 4096-wide blocks, keeping a running max `m` and sum `s`. When a block raises the max, it rescales: `s ← s·e^(m_old − m_new) + Σ e^(x − m_new)`. This is the same trick FlashAttention uses.
- **Backward:** `dlogits = softmax − onehot`. That's `exp(x − lse) − [col == label]`, written straight out with no fp32 copy of the logits kept.
- **`-100` labels** give zero loss and zero gradient. The mean is taken over the remaining (valid) tokens, matching HF.

## Level 2: fused linear + CE (`fused_linear_cross_entropy`), the real win
- Logits are never materialized. For each chunk of 1024 tokens:
  1. `logits_c = h_c @ Wᵀ` (only this chunk)
  2. loss contribution
  3. `g = (softmax − onehot) / n_valid`
  4. `grad_h_c = g @ W` and `grad_W += gᵀ @ h_c`
  5. discard `logits_c`
- Gradients are computed **during forward**. `backward()` just scales them by the upstream grad, which is valid because loss is the final scalar.
- **Peak extra memory** = one chunk of logits, roughly 0.5 GB in place of ~10 GB.
- **Trade-off:** forward does backward's matmul work too. If you only need the loss value (eval), call it under `torch.no_grad()`; then `requires_grad` is false and the grad math is skipped.

## Gotchas
- **Labels must already be shifted** (`labels[i]` = target for position `i`). HF shifts internally; the patcher in step 6 does it for you.
- **Mean over *valid* tokens** must use the global count, not per-chunk. Otherwise the loss changes with chunk size.
- **Gemma-2 logit soft-capping** (`tanh(x/c)·c`) must happen *before* lse. This isn't supported yet.

## Exercises
1. Prove the online-lse update is exact. Hint: factor `e^m` out of the sum.
2. Add Gemma-2 soft-capping to both levels, including the backward chain rule.
3. Replace the PyTorch chunk loop's softmax with the Triton kernel. Does it save time?
