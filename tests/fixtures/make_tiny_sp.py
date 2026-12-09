"""Regenerate tests/fixtures/tiny_sp (needs sentencepiece + protobuf>=7 for the HF conversion)."""
import random
import shutil
import tempfile
from pathlib import Path

import sentencepiece as spm
from transformers import LlamaTokenizer

out = Path(__file__).parent / "tiny_sp"
tmp = Path(tempfile.mkdtemp())
random.seed(0)
syl = ["ka", "ri", "to", "fin", "ch", "tu", "ne", "lo", "ra", "mi", "so", "pe", "da", "gu", "zen"]
words = ["".join(random.choice(syl) for _ in range(random.randint(1, 3))) for _ in range(2000)]
(tmp / "corpus.txt").write_text("\n".join(" ".join(random.choice(words) for _ in range(12)) for _ in range(3000)))
spm.SentencePieceTrainer.train(input=str(tmp / "corpus.txt"), model_prefix=str(tmp / "tokenizer"),
                               vocab_size=320, model_type="bpe", bos_id=1, eos_id=2, unk_id=0, pad_id=-1,
                               minloglevel=2)
tok = LlamaTokenizer.from_pretrained(str(tmp))
shutil.rmtree(out, ignore_errors=True)
tok.save_pretrained(out)
shutil.copy(tmp / "tokenizer.model", out / "tokenizer.model")
print("wrote", out)
