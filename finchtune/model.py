"""User-facing loader: one call to get a patched model + tokenizer, one to add LoRA.

    from finchtune import FinchModel
    model, tok = FinchModel.from_pretrained("Qwen/Qwen2.5-0.5B", load_in_4bit=True)
    model = FinchModel.add_lora(model, r=16)
"""
import torch

from .patcher import patch_model

DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _default_dtype():
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


class FinchModel:
    @staticmethod
    def from_pretrained(name_or_path, dtype=None, load_in_4bit=False, device_map=None,
                        patch=True, **hf_kwargs):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = dtype or _default_dtype()
        if device_map is None:
            device_map = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            name_or_path, dtype=dtype, device_map=device_map, **hf_kwargs)
        if load_in_4bit:
            from .quant import quantize_model_4bit
            quantize_model_4bit(model)
        tok = AutoTokenizer.from_pretrained(name_or_path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if patch:
            patch_model(model)
        return model, tok

    @staticmethod
    def add_lora(model, r=16, alpha=None, target_modules=None, use_gradient_checkpointing="finch",
                 **lora_kwargs):
        """Wrap with PEFT LoRA (dropout 0 for the fast path) and re-patch the new layers.

        use_gradient_checkpointing: "finch" (CPU-offloaded, step 8), True (HF default), or False.
        """
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(
            r=r, lora_alpha=alpha if alpha is not None else r,
            target_modules=target_modules or DEFAULT_TARGETS,
            lora_dropout=lora_kwargs.pop("lora_dropout", 0.0), bias="none",
            task_type="CAUSAL_LM", **lora_kwargs)
        if use_gradient_checkpointing == "finch":
            from .checkpoint import enable_offloaded_checkpointing
            enable_offloaded_checkpointing(model)
        elif use_gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if use_gradient_checkpointing:
            model.enable_input_require_grads()
        model = get_peft_model(model, cfg)
        patch_model(model)
        return model
