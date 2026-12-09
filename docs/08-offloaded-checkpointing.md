# 08 · Gradient checkpointing with CPU offload

## Background
- **Without checkpointing:** backward needs every intermediate activation of every layer, so memory grows with `layers × tokens × (lots)`.
- **With checkpointing:** only each decoder layer's *input* is kept. In backward, each layer's forward is re-run to rebuild its intermediates, costing about 30% more compute for a large memory cut.
- **What's still on the GPU:** one `[batch, seq, hidden]` tensor per layer. That's 2.1 GB for Llama-3-8B at 8k tokens, and it scales linearly with context length.

## The trick (`finchtune/checkpoint.py`)
- **Forward:** after a layer runs (under `no_grad`), its input is copied into **pinned CPU memory**, asynchronously. Pinned (page-locked) memory allows true asynchronous DMA.
- **Backward:** the input is copied back to the GPU, the layer is re-run with grad enabled, and `autograd.backward` is called on its outputs. Parameter gradients (LoRA `A`/`B`) accumulate directly, and the input's gradient is returned upstream.
- **RNG state** is saved and restored, so dropout masks match between the forward and the replay.
- **A dummy tensor that requires grad** is passed in. Without it, a LoRA model with frozen embeddings has no input requiring grad, autograd skips the Function, and LoRA gradients silently vanish. (That's why HF tells you to call `enable_input_require_grads()`.)

## Hooking into HF without editing its code
Every HF decoder layer subclasses `GradientCheckpointingLayer`, which calls `self._gradient_checkpointing_func(partial(forward, ...), hidden_states)`. `enable_offloaded_checkpointing(model)` just sets that function on each layer.

**Gotcha:** `TrainingArguments(gradient_checkpointing=True)` makes the Trainer call `model.gradient_checkpointing_enable()`, which overwrites ours with the default. Use `FinchModel.add_lora(...)` (on by default) and leave that flag **off**.

## Tests (`tests/test_checkpoint.py`)
- **LoRA gradients** (patched and unpatched) match a run with no checkpointing.
- **Full fine-tune gradients** match, including the embedding gradient (gradients flow through every checkpointed layer).
- **Called once per layer**, and skipped in eval / `no_grad`.

## Exercises
1. Measure the time cost on a GPU: no checkpointing vs HF checkpointing vs offloaded.
2. Use a separate CUDA stream and events to **prefetch** layer `i−1`'s input while layer `i` is replaying.
3. Offload only every other layer. Plot the memory/speed trade-off.
