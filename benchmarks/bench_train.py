"""Step 0 baseline + the headline number: LoRA training speed and memory,
plain HF + PEFT vs finchtune, same model, same data, same settings.

    python benchmarks/bench_train.py --model Qwen/Qwen2.5-0.5B          # GPU
    python benchmarks/bench_train.py --tiny --steps 3                     # CPU smoke test

Both runs: LoRA r=16 on all linear layers, dropout 0, AdamW, gradient
checkpointing on, bf16 (fp16 on GPUs without bf16). Reports tokens/sec and
peak GPU memory. Random tokens are used so the comparison is pure compute.
"""
import argparse
import copy
import gc
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))


def build(args, finch):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    import finchtune

    if args.tiny:
        from tiny_models import tiny_model
        model = tiny_model("llama", num_hidden_layers=4)
    else:
        from finchtune.hardware import default_dtype
        dtype = default_dtype()                         # fp16 on T4 (bf16 is emulated there)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="cuda")
    model.config.use_cache = False
    enable = getattr(model, "activation_checkpointing_enable", None)
    if enable is not None:                              # transformers >= 5.2x name
        enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    if finch:
        finchtune.patch_model(model)
    model.train()
    return model


def run(args, finch):
    model = build(args, finch)
    device = next(model.parameters()).device
    vocab = model.config.vocab_size
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    g = torch.Generator().manual_seed(0)
    batches = [torch.randint(0, vocab, (args.batch, args.seq), generator=g).to(device)
               for _ in range(args.steps + args.warmup)]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    losses, t0 = [], None
    for i, ids in enumerate(batches):
        if i == args.warmup:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tok_s = args.steps * args.batch * args.seq / dt
    peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan")
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return tok_s, peak, losses


def safe_run(args, finch):
    """run(), but an out-of-memory error is a result ("OOM"), not a crash."""
    oom = False
    try:
        return run(args, finch)
    except torch.cuda.OutOfMemoryError:
        oom = True                                       # leave the except block so the traceback
    finally:                                             # (and the tensors it pins) can be freed
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if oom:
        print(f"{'finchtune' if finch else 'HF + PEFT'}: out of memory")
        return "OOM"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--tiny", action="store_true", help="tiny random model, works on CPU")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--only", choices=["hf", "finch"], default=None, help="run just one side")
    args = ap.parse_args()
    if args.tiny:
        args.batch, args.seq = min(args.batch, 2), min(args.seq, 64)
        args.warmup = min(args.warmup, 1)

    base = safe_run(args, finch=False) if args.only in (None, "hf") else None
    fast = safe_run(args, finch=True) if args.only in (None, "finch") else None
    from finchtune.hardware import default_dtype
    dt = "float32" if args.tiny else str(default_dtype()).replace("torch.", "")
    print(f"\nmodel={'tiny' if args.tiny else args.model} dtype={dt} batch={args.batch} seq={args.seq} steps={args.steps}")
    print(f"{'':>14} {'tokens/s':>10} {'peak GB':>8}")
    for name, r in [("HF + PEFT", base), ("finchtune", fast)]:
        if r == "OOM":
            print(f"{name:>14} {'OUT OF MEMORY':>19}")
        elif r is not None:
            print(f"{name:>14} {r[0]:>10.0f} {r[1]:>8.2f}")
    if isinstance(base, tuple) and isinstance(fast, tuple):
        print(f"{'ratio':>14} {fast[0] / base[0]:>9.2f}x {fast[1] / base[1] if base[1] == base[1] else float('nan'):>7.2f}x")
        print(f"first-step loss  HF {base[2][0]:.4f} | finch {fast[2][0]:.4f}  (should match)")
    if not torch.cuda.is_available():
        print("NOTE: no GPU - finch kernels ran in Triton's CPU interpreter, so speed is meaningless here.")


if __name__ == "__main__":
    main()
