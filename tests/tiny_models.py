"""Tiny random HF models for tests (no downloads)."""
import torch

COMMON = dict(vocab_size=320, hidden_size=64, intermediate_size=176, num_hidden_layers=2,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
              tie_word_embeddings=False)


def tiny_model(kind="llama", seed=0, **over):
    import transformers as T
    cfg_cls = {"llama": T.LlamaConfig, "qwen2": T.Qwen2Config,
               "qwen3": T.Qwen3Config, "mistral": T.MistralConfig}[kind]
    extra = {"head_dim": 16} if kind == "qwen3" else {}
    cfg = cfg_cls(**{**COMMON, **extra, **over})
    torch.manual_seed(seed)
    model = T.AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
    return model.float().eval()


def batch(B=2, S=24, vocab=320, seed=1, pad_last=5):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (B, S), generator=g)
    mask = torch.ones(B, S, dtype=torch.long)
    labels = ids.clone()
    if pad_last:
        mask[-1, -pad_last:] = 0
        labels[-1, -pad_last:] = -100
    labels[:, :3] = -100                          # "prompt" tokens not trained
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def randomize_lora_B(model, seed=2):
    """PEFT inits B=0, which makes A's grad 0; randomize so tests see real gradients."""
    g = torch.Generator().manual_seed(seed)
    for n, p in model.named_parameters():
        if "lora_B" in n:
            with torch.no_grad():
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
