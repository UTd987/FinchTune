# 09 · Exporting: LoRA, merged safetensors, GGUF

## Three outputs (`finchtune/export.py`)
| Function | What you get | Use it for |
|---|---|---|
| `save_lora(model, dir)` | adapters only (MBs) | sharing on the Hub, swapping adapters on one base |
| `save_merged(model, tok, dir)` | full HF model, LoRA baked in | vLLM, TGI, further training |
| `save_gguf(model, tok, dir, quant="q4_k_m")` | one `.gguf` file | llama.cpp, Ollama, LM Studio, phones |

## Merging (`merge_lora`)
For every LoRA layer: `W' = W + s · B·A`, computed in fp32 and then cast.
- **4-bit base:** `W` is dequantized first, so the merged model is 16-bit with the base's 4-bit rounding baked in. Every QLoRA merge works this way.
- **Why not PEFT's `merge_and_unload()`?** It does `base.weight += delta`. On our `Linear4bit`, `weight` holds packed bytes, so that would silently corrupt the model.
- **Tested:** the merged model's logits match the adapter model's, for both 16-bit and 4-bit bases. A model saved with `save_merged` reloads with plain `AutoModelForCausalLM` and gives the same logits.

## GGUF
- **Conversion:** finchtune writes the merged model to a temp dir and runs **llama.cpp's own `convert_hf_to_gguf.py`**.
  - Tensor naming differs per architecture (`model.layers.0.self_attn.q_proj` → `blk.0.attn_q`), and the converter tracks every model.
  - For Llama-family models, the converter **permutes the Q and K weights**. HF uses rotate-half RoPE and llama.cpp uses interleaved pairs (see `docs/02-rope.md`); permuting the rows of Q/K turns one into the other. Hand-rolled exporters get this wrong all the time.
- **Quantization:** `f16`, `bf16`, `q8_0` and `f32` come straight from the converter. K-quants (`q4_k_m`, `q5_k_m`, ...) go through `llama-quantize`.
- **Finding llama.cpp:** a function arg, then `$FINCHTUNE_LLAMA_CPP`, then `~/.cache/finchtune/llama.cpp`. `install_llama_cpp()` clones and builds it there.
- **Tokenizer:** transformers 5 saves only `tokenizer.json`, so `save_merged` also copies the original sentencepiece `tokenizer.model` when one exists. llama.cpp reads exact token scores from it.
- **Ollama:** `ollama_modelfile(path)` writes a `Modelfile`, then run `ollama create mymodel -f Modelfile`.

## Tests (`tests/test_export.py`)
- The GGUF tests train a tiny sentencepiece tokenizer and export a tiny LoRA Llama to `q8_0` and `q4_k_m`.
- They read the file back with `gguf.GGUFReader` (architecture, block count, tensor names).
- When llama.cpp binaries are built, they **load and generate** with it. They skip cleanly when llama.cpp isn't available.

## Exercises
1. Write the Q/K permutation yourself and check it against the converter's output tensors.
2. Export the LoRA adapter alone as a GGUF LoRA (`convert_lora_to_gguf.py`) and apply it at runtime in llama.cpp.
3. Compare perplexity for `q8_0` vs `q4_k_m` vs `q3_k_m` on your fine-tuned model.
