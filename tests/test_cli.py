import json

import pytest
import torch

from finchtune.cli import build_parser, main
from finchtune.patcher import original_rope
from tiny_models import sp_tokenizer, tiny_model


@pytest.fixture()
def tiny_dir(tmp_path):
    """A tiny llama + tokenizer saved like a Hub model."""
    tok = sp_tokenizer(tmp_path)
    model = tiny_model("llama", bos_token_id=1, eos_token_id=2)
    d = tmp_path / "tiny"
    model.save_pretrained(d)
    tok.save_pretrained(d)
    import shutil
    shutil.copy(tmp_path / "tok" / "tokenizer.model", d / "tokenizer.model")
    return d


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def test_info(capsys):
    main(["info"])
    out = json.loads(capsys.readouterr().out)
    assert {"finchtune", "torch", "cuda", "llama.cpp"} <= out.keys()


def test_parser_defaults():
    a = build_parser().parse_args(["train", "--model", "m", "--data", "d.jsonl"])
    assert a.r == 16 and a.save == ["lora"] and a.checkpointing and not a.load_in_4bit


@pytest.mark.parametrize("fmt", ["text", "prompt_completion"])
def test_train_end_to_end(tmp_path, tiny_dir, fmt):
    rows = ([{"text": "kari tofin zen ka lo mi " * 3}] * 8 if fmt == "text"
            else [{"prompt": "kari tofin", "completion": " zen ka lo mi"}] * 8)
    data = _write_jsonl(tmp_path / "data.jsonl", rows)
    out = tmp_path / "run"
    with original_rope():                      # speed: Triton interpreter on CPU is slow
        main(["train", "--model", str(tiny_dir), "--data", str(data), "--out", str(out),
              "--max-steps", "2", "--batch-size", "2", "--grad-accum", "1", "--max-seq-len", "32",
              "--r", "4", "--logging-steps", "1", "--save", "lora", "merged"])
    summary = json.loads((out / "finch_summary.json").read_text())
    assert summary["steps"] == 2 and summary["train_loss"] == summary["train_loss"]  # not NaN
    assert (out / "lora" / "adapter_model.safetensors").exists()
    assert (out / "merged" / "model.safetensors").exists()

    # export command from the saved adapter reproduces the merged model
    main(["export", "--base", str(tiny_dir), "--adapter", str(out / "lora"),
          "--out", str(tmp_path / "exp"), "--save", "merged"])
    from transformers import AutoModelForCausalLM
    a = AutoModelForCausalLM.from_pretrained(out / "merged", dtype=torch.float32)
    b = AutoModelForCausalLM.from_pretrained(tmp_path / "exp" / "merged", dtype=torch.float32)
    for (n, p), (_, q) in zip(a.named_parameters(), b.named_parameters()):
        torch.testing.assert_close(p, q, msg=n)


def test_supports_bf16_uses_compute_capability(monkeypatch):
    """T4 (7.5) reports is_bf16_supported()=True (emulated) but must get fp16."""
    from finchtune import hardware
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    for cap, bf16 in [((7, 5), False), ((8, 0), True), ((8, 9), True), ((9, 0), True), ((6, 1), False)]:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, c=cap: c)
        assert hardware.supports_bf16() is bf16, cap
        assert hardware.default_dtype() == (torch.bfloat16 if bf16 else torch.float16)
