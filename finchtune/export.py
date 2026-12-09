"""Export a fine-tuned model: LoRA adapters, merged safetensors, or GGUF.

    save_lora(model, "out/lora")                     # adapters only (small)
    save_merged(model, tok, "out/merged")            # full HF model, LoRA merged in
    save_gguf(model, tok, "out/gguf", quant="q4_k_m")  # for llama.cpp / Ollama / LM Studio

Merging: W' = W + s * B @ A for every LoRA layer. If the base was 4-bit, W is
dequantized first, so the merged model is 16-bit (the 4-bit rounding of the base
is baked in - same as every QLoRA merge).

GGUF: we write the merged model to a temp dir and run llama.cpp's own
`convert_hf_to_gguf.py` (tracks every architecture's tensor naming and the
Q/K permutation for rotate-half RoPE), then `llama-quantize` for k-quants.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

from .patcher import _lora_parts


def _hf(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _dense_weight(base, dtype):
    if hasattr(base, "finch_dequantize"):
        return base.finch_dequantize(torch.float32).to(dtype)
    return base.weight.detach().to(dtype)


def _new_linear(W, bias, dtype):
    lin = nn.Linear(W.shape[1], W.shape[0], bias=bias is not None, device=W.device, dtype=dtype)
    with torch.no_grad():
        lin.weight.copy_(W)
        if bias is not None:
            lin.bias.copy_(bias.detach().to(dtype))
    return lin


@torch.no_grad()
def merge_lora(model, dtype=torch.bfloat16):
    """Return the underlying HF model with LoRA merged and 4-bit layers made dense. In place."""
    hf = _hf(model)
    replaced = 0
    for parent_name, parent in list(hf.named_modules()):
        if hasattr(parent, "lora_A"):                    # inside a LoRA wrapper: handled by its parent
            continue
        for name, child in list(parent.named_children()):
            parts = _lora_parts(child)
            if parts is not None:
                base, A, B, scale = parts
                W = _dense_weight(base, torch.float32) + scale * (B.float() @ A.float())
                setattr(parent, name, _new_linear(W.to(dtype), base.bias, dtype))
                replaced += 1
            elif hasattr(child, "base_layer") and hasattr(child, "lora_A"):
                raise ValueError(f"{parent_name}.{name}: unsupported LoRA layer (DoRA/dropout/multi-adapter); "
                                 "use PEFT's merge_and_unload()")
            elif hasattr(child, "finch_dequantize"):
                setattr(parent, name, _new_linear(_dense_weight(child, dtype), child.bias, dtype))
                replaced += 1
    hf.to(dtype)
    for attr in ("peft_config", "_hf_peft_config_loaded", "_finch_4bit"):
        if hasattr(hf, attr):
            try:
                delattr(hf, attr)
            except AttributeError:
                pass
    hf._finch_merged = replaced
    return hf


def save_lora(model, out_dir):
    """Adapters only (PEFT format). Loadable with PeftModel.from_pretrained."""
    model.save_pretrained(out_dir)
    return out_dir


def save_merged(model, tokenizer, out_dir, dtype=torch.bfloat16):
    hf = merge_lora(model, dtype)
    hf.config.use_cache = True
    os.makedirs(out_dir, exist_ok=True)
    hf.save_pretrained(out_dir, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
        # transformers 5 saves only tokenizer.json; llama.cpp prefers the original
        # sentencepiece model when there is one (exact vocab scores/types).
        src = getattr(tokenizer, "vocab_file", None) or tokenizer.init_kwargs.get("vocab_file")
        dst = Path(out_dir, "tokenizer.model")
        if src and str(src).endswith(".model") and Path(src).exists() and not dst.exists():
            shutil.copyfile(src, dst)
    return out_dir


# ------------------------------------------------------------------ GGUF

CONVERTER_TYPES = {"f16", "bf16", "q8_0", "f32"}   # convert_hf_to_gguf can emit these directly


def find_llama_cpp(path=None):
    """Locate a llama.cpp checkout: arg > $FINCHTUNE_LLAMA_CPP > ~/.cache/finchtune/llama.cpp."""
    for p in [path, os.environ.get("FINCHTUNE_LLAMA_CPP"),
              os.path.expanduser("~/.cache/finchtune/llama.cpp")]:
        if p and Path(p, "convert_hf_to_gguf.py").exists():
            return Path(p)
    return None


def install_llama_cpp(dest=None, build=True):
    """Clone (and build llama-quantize) into ~/.cache/finchtune/llama.cpp. Needs git + cmake."""
    dest = Path(dest or os.path.expanduser("~/.cache/finchtune/llama.cpp"))
    if not dest.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(dest)],
                       check=True)
    if build and _quantize_bin(dest) is None:
        subprocess.run(["cmake", "-B", "build", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"],
                       cwd=dest, check=True)
        subprocess.run(["cmake", "--build", "build", "-j", str(os.cpu_count() or 2),
                        "--target", "llama-quantize"], cwd=dest, check=True)
    return dest


def _quantize_bin(llama_dir):
    for p in ["build/bin/llama-quantize", "build/bin/Release/llama-quantize.exe", "llama-quantize"]:
        if Path(llama_dir, p).exists():
            return Path(llama_dir, p)
    return None


def save_gguf(model, tokenizer, out_dir, quant="q8_0", llama_cpp_dir=None, dtype=torch.bfloat16,
              keep_merged=False):
    """Merge, convert to GGUF and optionally k-quantize. Returns path of the .gguf file.

    quant: f16 | bf16 | q8_0 | f32 (converter) or any llama-quantize type, e.g. q4_k_m, q5_k_m.
    """
    quant = quant.lower()
    llama = find_llama_cpp(llama_cpp_dir)
    if llama is None:
        raise FileNotFoundError(
            "llama.cpp not found. Run finchtune.export.install_llama_cpp() or set FINCHTUNE_LLAMA_CPP.")
    os.makedirs(out_dir, exist_ok=True)
    merged_dir = Path(out_dir, "merged") if keep_merged else Path(tempfile.mkdtemp(prefix="finch_merged_"))
    try:
        save_merged(model, tokenizer, merged_dir, dtype)
        name = Path(out_dir).resolve().name
        direct = quant if quant in CONVERTER_TYPES else "bf16" if dtype == torch.bfloat16 else "f16"
        gguf_path = Path(out_dir, f"{name}.{direct.upper()}.gguf")
        subprocess.run([sys.executable, str(llama / "convert_hf_to_gguf.py"), str(merged_dir),
                        "--outfile", str(gguf_path), "--outtype", direct], check=True)
        if quant in CONVERTER_TYPES:
            return gguf_path
        qbin = _quantize_bin(llama)
        if qbin is None:
            raise FileNotFoundError(f"{quant} needs llama-quantize; build it with install_llama_cpp().")
        out = Path(out_dir, f"{name}.{quant.upper()}.gguf")
        subprocess.run([str(qbin), str(gguf_path), str(out), quant.upper()], check=True)
        gguf_path.unlink()
        return out
    finally:
        if not keep_merged:
            shutil.rmtree(merged_dir, ignore_errors=True)


def ollama_modelfile(gguf_path, system=None):
    """Minimal Ollama Modelfile next to the GGUF: `ollama create mymodel -f Modelfile`."""
    lines = [f"FROM ./{Path(gguf_path).name}"]
    if system:
        lines.append(f'SYSTEM """{system}"""')
    p = Path(gguf_path).with_name("Modelfile")
    p.write_text("\n".join(lines) + "\n")
    return p
