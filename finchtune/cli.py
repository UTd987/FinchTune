"""`finch` command line.

    finch info
    finch train --model Qwen/Qwen2.5-0.5B --data data.jsonl --out runs/my-model --4bit --save gguf:q4_k_m
    finch export --base Qwen/Qwen2.5-0.5B --adapter runs/my-model/lora --out runs/my-model --save merged

Data (--data): a local .jsonl/.json/.csv/.parquet file or a Hugging Face dataset name.
Each row needs ONE of:
    {"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]}   chat
    {"prompt": ..., "completion": ...}                                                       prompt/completion
    {"text": ...}                                                                            plain text
For chat and prompt/completion, loss is only on the assistant/completion tokens.
"""
import argparse
import json
import os
import sys

from .hardware import supports_bf16


def _load_dataset(spec, split="train"):
    from datasets import load_dataset
    ext = os.path.splitext(spec)[1].lower()
    if os.path.exists(spec):
        kind = {".jsonl": "json", ".json": "json", ".csv": "csv", ".parquet": "parquet"}.get(ext)
        if kind is None:
            sys.exit(f"finch: unsupported data file type {ext!r}")
        return load_dataset(kind, data_files=spec, split="train")
    return load_dataset(spec, split=split)


def _parse_save(values):
    out = []
    for v in values:
        kind, _, quant = v.partition(":")
        if kind not in ("lora", "merged", "gguf"):
            sys.exit(f"finch: --save must be lora, merged or gguf[:quant], got {v!r}")
        out.append((kind, quant or "q8_0"))
    return out


def _save_all(model, tok, out_dir, saves):
    from .export import save_gguf, save_lora, save_merged
    import copy
    paths = {}
    # lora first (needs adapters), merged/gguf after (they merge in place)
    for kind, quant in sorted(saves, key=lambda s: s[0] != "lora"):
        if kind == "lora":
            paths["lora"] = save_lora(model, os.path.join(out_dir, "lora"))
    merges = [s for s in saves if s[0] != "lora"]
    for i, (kind, quant) in enumerate(merges):
        m = model if i == len(merges) - 1 else copy.deepcopy(model)
        if kind == "merged":
            paths["merged"] = save_merged(m, tok, os.path.join(out_dir, "merged"))
        else:
            paths[f"gguf:{quant}"] = str(save_gguf(m, tok, os.path.join(out_dir, "gguf"), quant=quant))
    return paths


def cmd_info(args):
    import torch
    import transformers, peft, triton
    from . import __version__
    from .export import find_llama_cpp
    info = {
        "finchtune": __version__, "torch": torch.__version__, "triton": triton.__version__,
        "transformers": transformers.__version__, "peft": peft.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "bf16": supports_bf16(),
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability())) if torch.cuda.is_available() else None,
        "llama.cpp": str(find_llama_cpp() or "not found (finchtune.export.install_llama_cpp())"),
    }
    try:
        import trl
        info["trl"] = trl.__version__
    except ImportError:
        info["trl"] = "not installed (pip install finchtune[train])"
    print(json.dumps(info, indent=2))


def cmd_train(args):
    import torch
    from trl import SFTConfig, SFTTrainer
    from .model import FinchModel

    model, tok = FinchModel.from_pretrained(args.model, load_in_4bit=args.load_in_4bit)
    model = FinchModel.add_lora(model, r=args.r, alpha=args.alpha,
                                use_gradient_checkpointing="finch" if args.checkpointing else False)
    ds = _load_dataset(args.data)
    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    bf16 = supports_bf16()
    fp16 = torch.cuda.is_available() and not bf16
    cfg = SFTConfig(
        output_dir=args.out, per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr,
        num_train_epochs=args.epochs, max_steps=args.max_steps if args.max_steps else -1,
        max_length=args.max_seq_len, packing=args.packing, logging_steps=args.logging_steps,
        lr_scheduler_type="cosine", warmup_steps=args.warmup_steps, optim="adamw_torch", weight_decay=0.0,
        bf16=bf16, fp16=fp16, use_cpu=not torch.cuda.is_available(),
        gradient_checkpointing=False,             # finchtune's offloaded checkpointing is already on
        save_strategy="no", report_to=args.report_to, seed=args.seed,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    result = trainer.train()
    os.makedirs(args.out, exist_ok=True)
    paths = _save_all(model, tok, args.out, _parse_save(args.save))
    summary = {"train_loss": result.training_loss, "steps": result.global_step, "saved": paths}
    with open(os.path.join(args.out, "finch_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def cmd_export(args):
    from peft import PeftModel
    from .model import FinchModel
    base, tok = FinchModel.from_pretrained(args.base, load_in_4bit=args.load_in_4bit, patch=False)
    model = PeftModel.from_pretrained(base, args.adapter)
    paths = _save_all(model, tok, args.out, _parse_save(args.save))
    print(json.dumps(paths, indent=2))


def build_parser():
    p = argparse.ArgumentParser(prog="finch", description="finchtune: fast, readable LLM fine-tuning")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="show environment (GPU, versions, llama.cpp)")

    t = sub.add_parser("train", help="LoRA / QLoRA supervised fine-tuning")
    t.add_argument("--model", required=True)
    t.add_argument("--data", required=True, help="local file or HF dataset name")
    t.add_argument("--out", default="finch_out")
    t.add_argument("--4bit", dest="load_in_4bit", action="store_true", help="QLoRA: NF4 base model")
    t.add_argument("--r", type=int, default=16)
    t.add_argument("--alpha", type=int, default=None)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--epochs", type=float, default=1.0)
    t.add_argument("--max-steps", type=int, default=0)
    t.add_argument("--batch-size", type=int, default=2)
    t.add_argument("--grad-accum", type=int, default=4)
    t.add_argument("--max-seq-len", type=int, default=2048)
    t.add_argument("--max-samples", type=int, default=0)
    t.add_argument("--packing", action="store_true")
    t.add_argument("--no-checkpointing", dest="checkpointing", action="store_false")
    t.add_argument("--logging-steps", type=int, default=10)
    t.add_argument("--warmup-steps", type=int, default=5)
    t.add_argument("--report-to", default="none")
    t.add_argument("--seed", type=int, default=3407)
    t.add_argument("--save", nargs="+", default=["lora"], metavar="KIND",
                   help="any of: lora merged gguf[:q4_k_m|q8_0|f16|...]")

    e = sub.add_parser("export", help="export a saved LoRA adapter")
    e.add_argument("--base", required=True)
    e.add_argument("--adapter", required=True)
    e.add_argument("--out", default="finch_export")
    e.add_argument("--4bit", dest="load_in_4bit", action="store_true")
    e.add_argument("--save", nargs="+", default=["merged"])
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"info": cmd_info, "train": cmd_train, "export": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    main()
