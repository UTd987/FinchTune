import copy
import os
import random
import subprocess
from pathlib import Path

import pytest
import torch

from finchtune.export import find_llama_cpp, merge_lora, save_gguf, save_lora, save_merged
from finchtune.patcher import original_rope
from tiny_models import batch, randomize_lora_B, tiny_model

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _lora(base, seed=2):
    from peft import LoraConfig, get_peft_model
    m = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, task_type="CAUSAL_LM",
                                        target_modules=TARGETS))
    randomize_lora_B(m, seed)
    return m.eval()


@torch.no_grad()
def _logits(model, ids):
    with original_rope():
        return model(input_ids=ids).logits.float()


@pytest.mark.parametrize("four_bit", [False, True])
def test_merge_matches_adapter_model(four_bit):
    base = tiny_model("llama")
    if four_bit:
        from finchtune.quant import quantize_model_4bit
        quantize_model_4bit(base)
    peft_model = _lora(base)
    ids = batch(B=1, pad_last=0)["input_ids"]
    before = _logits(peft_model, ids)
    merged = merge_lora(copy.deepcopy(peft_model), dtype=torch.float32)
    assert merged._finch_merged == 14
    assert not any(hasattr(m, "lora_A") or hasattr(m, "finch_dequantize") for m in merged.modules())
    torch.testing.assert_close(_logits(merged, ids), before, rtol=1e-4, atol=1e-4)


def test_save_merged_reload(tmp_path):
    from transformers import AutoModelForCausalLM
    peft_model = _lora(tiny_model("qwen2"))
    ids = batch(B=1, pad_last=0)["input_ids"]
    expected = _logits(peft_model, ids)
    save_merged(peft_model, None, tmp_path / "m", dtype=torch.float32)
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path / "m", dtype=torch.float32,
                                                    attn_implementation="eager").eval()
    torch.testing.assert_close(_logits(reloaded, ids), expected, rtol=1e-4, atol=1e-4)


def test_save_lora_reload(tmp_path):
    from peft import PeftModel
    m = _lora(tiny_model("llama"))
    ids = batch(B=1, pad_last=0)["input_ids"]
    expected = _logits(m, ids)
    save_lora(m, tmp_path / "lora")
    assert (tmp_path / "lora" / "adapter_model.safetensors").exists()
    re = PeftModel.from_pretrained(tiny_model("llama"), tmp_path / "lora").eval()
    torch.testing.assert_close(_logits(re, ids), expected)


# ------------------------------------------------------------------ GGUF (needs llama.cpp)

def _sp_tokenizer(tmp):
    spm = pytest.importorskip("sentencepiece")
    from transformers import LlamaTokenizer
    random.seed(0)
    syl = ["ka", "ri", "to", "fin", "ch", "tu", "ne", "lo", "ra", "mi", "so", "pe", "da", "gu", "zen"]
    words = ["".join(random.choice(syl) for _ in range(random.randint(1, 3))) for _ in range(2000)]
    corpus = tmp / "corpus.txt"
    corpus.write_text("\n".join(" ".join(random.choice(words) for _ in range(12)) for _ in range(3000)))
    d = tmp / "tok"
    d.mkdir()
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(d / "tokenizer"), vocab_size=320,
                                   model_type="bpe", bos_id=1, eos_id=2, unk_id=0, pad_id=-1, minloglevel=2)
    return LlamaTokenizer.from_pretrained(str(d))


llama_cpp = find_llama_cpp()
needs_llama = pytest.mark.skipif(llama_cpp is None, reason="llama.cpp not found (set FINCHTUNE_LLAMA_CPP)")


@needs_llama
@pytest.mark.parametrize("quant", ["q8_0", "q4_k_m"])
def test_gguf_export_loads_in_llama_cpp(tmp_path, quant):
    gguf = pytest.importorskip("gguf")
    bins = {p.name: p for p in (llama_cpp / "build" / "bin").glob("llama-*")} if (llama_cpp / "build").exists() else {}
    if quant != "q8_0" and "llama-quantize" not in bins:
        pytest.skip("llama-quantize not built")
    tok = _sp_tokenizer(tmp_path)
    model = _lora(tiny_model("llama", bos_token_id=1, eos_token_id=2))
    path = save_gguf(model, tok, tmp_path / "out", quant=quant, llama_cpp_dir=llama_cpp)
    assert path.exists() and path.suffix == ".gguf"

    r = gguf.GGUFReader(str(path))
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    assert arch == "llama"
    names = {t.name for t in r.tensors}
    assert {"token_embd.weight", "output.weight", "blk.0.attn_q.weight", "blk.1.ffn_down.weight"} <= names
    assert int(r.fields["llama.block_count"].parts[-1][0]) == 2

    runner = bins.get("llama-simple") or bins.get("llama-completion")
    if runner is None:
        pytest.skip("no llama.cpp runner built; GGUF structure verified only")
    out = subprocess.run([str(runner), "-m", str(path), "-n", "8", "kari tofin"],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]


@needs_llama
def test_gguf_f32_generation_matches_hf(tmp_path):
    """End to end: HF greedy == llama.cpp greedy on an f32 GGUF.
    Proves tensor mapping, the Q/K RoPE permutation and the tokenizer all survive export."""
    runner = llama_cpp / "build" / "bin" / "llama-simple"
    if not runner.exists():
        pytest.skip("llama-simple not built")
    tok = _sp_tokenizer(tmp_path)
    model = _lora(tiny_model("llama", bos_token_id=1, eos_token_id=2))
    prompt = "kari tofin zen"
    ids = torch.tensor([[tok.bos_token_id] + tok(prompt).input_ids])   # llama.cpp adds BOS
    with torch.no_grad(), original_rope():
        out = model.generate(input_ids=ids, max_new_tokens=10, do_sample=False)
    hf_text = tok.decode(out[0], skip_special_tokens=True)
    path = save_gguf(model, tok, tmp_path / "out", quant="f32", llama_cpp_dir=llama_cpp)
    r = subprocess.run([str(runner), "-m", str(path), "-n", "10", prompt],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    cpp_text = r.stdout.strip().removeprefix("<s>").strip()
    assert cpp_text == hf_text, f"\nllama.cpp: {cpp_text!r}\nHF:        {hf_text!r}"
