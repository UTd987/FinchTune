"""Memory-efficient cross-entropy, two levels.

1. `cross_entropy(logits, labels)` - Triton kernel.
   Each row's softmax normalizer (logsumexp) is computed by streaming over the
   vocab in blocks with an *online* max/sum, so a 256k vocab never needs to fit
   in one block. Backward writes softmax - onehot directly, no fp32 copy of
   the logits is kept.

2. `fused_linear_cross_entropy(hidden, lm_head_weight, labels)` - the big win.
   A normal LM computes logits = hidden @ W.T for ALL tokens at once:
       8192 tokens x 128k vocab x 4 bytes (fp32) = 4.2 GB  for one tensor.
   Here we walk over token chunks: compute that chunk's logits, its loss, and
   immediately its gradients wrt hidden and W, then throw the logits away.
   Peak extra memory = one chunk of logits. Gradients are computed in the
   forward pass and just scaled by grad_output in backward.

Labels follow HF conventions: -100 = ignore. Labels must already be shifted
(labels[i] is the target for position i).
"""
import torch
import triton
import triton.language as tl

IGNORE_INDEX = -100


@triton.jit
def _ce_fwd(LOGITS, LABELS, LOSS, LSE, stride, V, ignore_index, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = LOGITS + row * stride
    label = tl.load(LABELS + row)

    # online logsumexp: keep running max m and running sum s of exp(x - m)
    m = -float("inf")
    s = 0.0
    for start in range(0, V, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(base + cols, mask=cols < V, other=-float("inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    lse = m + tl.log(s)
    tl.store(LSE + row, lse)

    if label == ignore_index:
        tl.store(LOSS + row, 0.0)
    else:
        x_label = tl.load(base + label).to(tl.float32)
        tl.store(LOSS + row, lse - x_label)


@triton.jit
def _ce_bwd(LOGITS, DLOGITS, LABELS, LSE, DLOSS, stride, V, ignore_index, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < V
    label = tl.load(LABELS + row)
    x = tl.load(LOGITS + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    lse = tl.load(LSE + row)
    dloss = tl.load(DLOSS + row)
    dloss = tl.where(label == ignore_index, 0.0, dloss)
    p = tl.exp(x - lse)                                  # softmax
    grad = (p - tl.where(cols == label, 1.0, 0.0)) * dloss
    tl.store(DLOGITS + row * stride + cols, grad.to(DLOGITS.dtype.element_ty), mask=mask)


_BLOCK = 4096


class _CEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels):
        assert logits.dim() == 2 and labels.dim() == 1
        logits = logits.contiguous()
        labels = labels.contiguous()
        n, V = logits.shape
        loss = torch.empty(n, dtype=torch.float32, device=logits.device)
        lse = torch.empty(n, dtype=torch.float32, device=logits.device)
        _ce_fwd[(n,)](logits, labels, loss, lse, logits.stride(0), V, IGNORE_INDEX, BLOCK=_BLOCK)
        ctx.save_for_backward(logits, labels, lse)
        return loss

    @staticmethod
    def backward(ctx, dloss):
        logits, labels, lse = ctx.saved_tensors
        n, V = logits.shape
        dlogits = torch.empty_like(logits)
        _ce_bwd[(n, triton.cdiv(V, _BLOCK))](
            logits, dlogits, labels, lse, dloss.contiguous().float(),
            logits.stride(0), V, IGNORE_INDEX, BLOCK=_BLOCK)
        return dlogits, None


def cross_entropy(logits: torch.Tensor, labels: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """logits [..., V], labels [...]. Mean is over non-ignored tokens (HF behaviour)."""
    V = logits.shape[-1]
    labels = labels.reshape(-1)
    per_token = _CEFn.apply(logits.reshape(-1, V), labels)
    if reduction == "none":
        return per_token
    total = per_token.sum()
    if reduction == "sum":
        return total
    return total / (labels != IGNORE_INDEX).sum().clamp(min=1)


# --------------------------------------------------------------------------
# Fused linear + cross-entropy: never materialize all logits.
# --------------------------------------------------------------------------

class _FusedLinearCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, chunk_size, n_valid):
        # hidden [N, H], weight [V, H], labels [N]
        N = hidden.shape[0]
        need_w = weight.requires_grad
        need_h = hidden.requires_grad
        grad_h = torch.empty_like(hidden) if need_h else None
        grad_w = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device) if need_w else None
        loss = torch.zeros((), dtype=torch.float32, device=hidden.device)
        inv = 1.0 / n_valid

        for start in range(0, N, chunk_size):
            h = hidden[start:start + chunk_size]
            y = labels[start:start + chunk_size]
            logits = (h @ weight.t()).float()             # only this chunk exists
            lse = torch.logsumexp(logits, dim=-1)
            valid = y != IGNORE_INDEX
            y_safe = torch.where(valid, y, 0)
            picked = logits.gather(1, y_safe[:, None]).squeeze(1)
            loss += ((lse - picked) * valid).sum()

            if need_h or need_w:
                # d(mean loss)/d logits = (softmax - onehot) / n_valid, zero on ignored rows
                g = torch.softmax(logits, dim=-1)
                g[torch.arange(g.shape[0], device=g.device), y_safe] -= 1.0
                g *= (valid.float() * inv)[:, None]
                g = g.to(hidden.dtype)
                if need_h:
                    grad_h[start:start + chunk_size] = g @ weight
                if need_w:
                    grad_w += (g.t() @ h).float()
            del logits

        ctx.save_for_backward(grad_h, grad_w)
        ctx.need = (need_h, need_w)
        ctx.w_dtype = weight.dtype
        return loss * inv

    @staticmethod
    def backward(ctx, dloss):
        grad_h, grad_w = ctx.saved_tensors
        need_h, need_w = ctx.need
        gh = grad_h * dloss.to(grad_h.dtype) if need_h else None
        gw = (grad_w * dloss).to(ctx.w_dtype) if need_w else None
        return gh, gw, None, None, None


def fused_linear_cross_entropy(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor,
                               chunk_size: int = 1024, n_valid=None) -> torch.Tensor:
    """Mean CE of (hidden @ weight.T) vs labels, without allocating [N, V] logits.

    hidden [..., H], weight [V, H] (the lm_head weight), labels [...] (already shifted).
    n_valid: divide the summed loss by this instead of the local valid-token count
             (HF's `num_items_in_batch`, needed for correct gradient accumulation).
    """
    H = hidden.shape[-1]
    hidden = hidden.reshape(-1, H)
    labels = labels.reshape(-1).to(hidden.device)
    if n_valid is None:
        n_valid = (labels != IGNORE_INDEX).sum()
    n_valid = max(float(n_valid), 1.0)
    return _FusedLinearCEFn.apply(hidden, weight, labels, chunk_size, n_valid)


def cross_entropy_reference(logits, labels):
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1), ignore_index=IGNORE_INDEX)
