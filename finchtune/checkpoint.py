"""Gradient checkpointing with the saved layer inputs offloaded to CPU RAM.

Normal gradient checkpointing keeps ONE tensor per decoder layer on the GPU:
the layer's input hidden states [batch, seq, hidden]. Everything else is
recomputed in backward. For Llama-3-8B (32 layers) at 8k tokens in bf16 that is
32 x 8192 x 4096 x 2 B = 2.1 GB of GPU memory just for checkpoints.

Here those inputs go to (pinned) CPU memory during forward and come back right
before each layer's backward recompute. GPU holds at most a layer or two.
The copies are asynchronous (pinned + non_blocking) so they overlap compute.

Hooks into HF's own mechanism: every `GradientCheckpointingLayer` calls
`self._gradient_checkpointing_func(partial(forward, self, **kwargs), *args)`;
we set that function to `offloaded_checkpoint`.
"""
import torch


def _to_cpu(t):
    if t.device.type == "cpu":
        return t.detach().clone()
    buf = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
    buf.copy_(t.detach(), non_blocking=True)
    return buf


class _OffloadedCheckpoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, run_fn, _dummy, *args):
        ctx.run_fn = run_fn
        ctx.devices = []
        saved, ctx.tensor_idx, ctx.non_tensors = [], [], list(args)
        for i, a in enumerate(args):
            if torch.is_tensor(a):
                ctx.tensor_idx.append(i)
                ctx.devices.append(a.device)
                ctx.non_tensors[i] = None
                saved.append(_to_cpu(a))
        ctx.cpu_inputs = saved                          # kept on CPU, NOT in save_for_backward
        ctx.input_requires_grad = [torch.is_tensor(a) and a.requires_grad for a in args]
        ctx.fwd_rng = torch.get_rng_state()
        ctx.cuda_rng = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        with torch.no_grad():
            out = run_fn(*args)
        ctx.out_is_tuple = isinstance(out, tuple)
        return out if ctx.out_is_tuple else (out,)

    @staticmethod
    def backward(ctx, *grad_outputs):
        args = list(ctx.non_tensors)
        for i, cpu_t, dev in zip(ctx.tensor_idx, ctx.cpu_inputs, ctx.devices):
            t = cpu_t.to(dev, non_blocking=True).detach()
            t.requires_grad_(ctx.input_requires_grad[i])
            args[i] = t
        ctx.cpu_inputs = None

        # replay with the same RNG so dropout (if any) matches the forward
        cur_rng = torch.get_rng_state()
        cur_cuda = torch.cuda.get_rng_state() if ctx.cuda_rng is not None else None
        torch.set_rng_state(ctx.fwd_rng)
        if ctx.cuda_rng is not None:
            torch.cuda.set_rng_state(ctx.cuda_rng)
        try:
            with torch.enable_grad():
                out = ctx.run_fn(*args)
        finally:
            torch.set_rng_state(cur_rng)
            if cur_cuda is not None:
                torch.cuda.set_rng_state(cur_cuda)
        outs = out if isinstance(out, tuple) else (out,)

        pairs = [(o, g) for o, g in zip(outs, grad_outputs)
                 if torch.is_tensor(o) and o.requires_grad and g is not None]
        if pairs:
            torch.autograd.backward([o for o, _ in pairs], [g for _, g in pairs])
        grads = [a.grad if torch.is_tensor(a) and a.requires_grad else None for a in args]
        return (None, None, *grads)


def offloaded_checkpoint(run_fn, *args):
    # The dummy guarantees the output requires grad even if no input does (e.g. frozen
    # embeddings + LoRA), otherwise backward would never reach the LoRA params inside.
    dummy = torch.empty(0, requires_grad=True)
    out = _OffloadedCheckpoint.apply(run_fn, dummy, *args)
    return out if len(out) > 1 else out[0]


def enable_offloaded_checkpointing(model):
    """Turn on CPU-offloaded checkpointing for every HF decoder layer. Returns #layers.

    Note: don't also set `gradient_checkpointing=True` in Trainer/TRL args - that calls
    HF's `gradient_checkpointing_enable()` and replaces this with the default.
    """
    from transformers.modeling_layers import GradientCheckpointingLayer

    hf = model.get_base_model() if hasattr(model, "get_base_model") else model
    n = 0
    for m in hf.modules():
        if isinstance(m, GradientCheckpointingLayer):
            m.gradient_checkpointing = True
            m._gradient_checkpointing_func = offloaded_checkpoint
            n += 1
    hf.config.use_cache = False
    hf._finch_offload_ckpt = True
    return n
