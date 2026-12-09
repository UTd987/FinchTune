"""Swap finchtune kernels into a Hugging Face causal LM, in place.

    model = AutoModelForCausalLM.from_pretrained(...)
    finchtune.patch_model(model)          # before or after PEFT, both work

What gets patched (each is checked and skipped if the layer doesn't fit):
  * every *RMSNorm module         -> fused Triton RMSNorm
  * apply_rotary_pos_emb global   -> fused Triton RoPE (full-rotary, rotate-half only)
  * every gated MLP               -> fused LoRA MLP (or fused GLU if no LoRA)
  * every PEFT LoRA Linear        -> hand-written-autograd LoRA linear
  * CausalLM.forward with labels  -> fused linear cross-entropy (no full logits)

Patches are instance-level (no global class edits except the RoPE function in
the model's own modeling module), and every patched path falls back to the
original code when it meets something it does not support.
"""
import contextlib
import functools
import logging
import sys
import types

import torch
from torch import nn

from .kernels._device import triton_ok
from .kernels.cross_entropy import IGNORE_INDEX, fused_linear_cross_entropy
from .kernels.glu import _ACTS, glu
from .kernels.rms_norm import rms_norm
from .kernels.rope import fast_rope
from .lora import LoRAWeights, lora_linear, lora_mlp

log = logging.getLogger("finchtune")

SUPPORTED = {"llama", "mistral", "qwen2", "qwen3"}
_HF_ACTS = {"silu": "silu", "swish": "silu", "gelu": "gelu",
            "gelu_pytorch_tanh": "gelu_tanh", "gelu_new": "gelu_tanh"}


# ---------------------------------------------------------------- RMSNorm

def _patch_rmsnorm(module):
    eps = getattr(module, "variance_epsilon", getattr(module, "eps", None))
    if eps is None or not isinstance(getattr(module, "weight", None), nn.Parameter):
        return False

    original = module.forward

    def forward(self, x):
        if not triton_ok(x):                               # e.g. model on CPU: HF code
            return original(x)
        return rms_norm(x, self.weight, eps)
    module.forward = types.MethodType(forward, module)
    return True


# ---------------------------------------------------------------- RoPE

_ROPE_ON = [True]


@contextlib.contextmanager
def original_rope():
    """Temporarily route the patched RoPE function back to HF's (used by tests)."""
    _ROPE_ON[0] = False
    try:
        yield
    finally:
        _ROPE_ON[0] = True


def _make_rope(original):
    @functools.wraps(original)
    def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        if (not _ROPE_ON[0] or not triton_ok(q) or unsqueeze_dim != 1 or cos.shape[-1] != q.shape[-1]
                or q.dim() != 4):
            return original(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
        return fast_rope(q, k, cos.to(q.dtype), sin.to(q.dtype))
    apply_rotary_pos_emb._finch_original = original
    return apply_rotary_pos_emb


def _patch_rope(model):
    patched = set()
    for m in model.modules():
        mod = sys.modules.get(type(m).__module__)
        fn = getattr(mod, "apply_rotary_pos_emb", None)
        if fn is None or mod.__name__ in patched:
            continue
        if not hasattr(fn, "_finch_original"):          # module-global: may already be patched
            mod.apply_rotary_pos_emb = _make_rope(fn)
        patched.add(mod.__name__)
    return len(patched)                                  # modules where fast RoPE is active


# ---------------------------------------------------------------- LoRA helpers

def _lora_parts(layer):
    """PEFT LoRA Linear -> (base nn.Linear, LoRAWeights) or None if unsupported."""
    if not hasattr(layer, "base_layer") or not hasattr(layer, "lora_A"):
        return None
    if getattr(layer, "merged", False) or getattr(layer, "disable_adapters", False):
        return None
    active = layer.active_adapters
    if len(active) != 1:
        return None
    name = active[0]
    if name not in layer.lora_A:
        return None
    if not isinstance(layer.lora_dropout[name], nn.Identity):
        return None
    if getattr(layer, "use_dora", {}).get(name, False):
        return None
    base = layer.base_layer
    if not isinstance(base, nn.Linear) and not hasattr(base, "finch_dequantize"):
        return None
    return base, layer.lora_A[name].weight, layer.lora_B[name].weight, layer.scaling[name]


def _weights_of(layer, dtype):
    """Any (LoRA-wrapped or plain) linear -> LoRAWeights in compute dtype, or None."""
    parts = _lora_parts(layer)
    if parts is not None:
        base, A, B, scale = parts
        A, B = A.to(dtype), B.to(dtype)            # autograd routes grads back to fp32 params
    elif isinstance(layer, nn.Linear) or hasattr(layer, "finch_dequantize"):
        base, A, B, scale = layer, None, None, 0.0
    else:
        return None
    if hasattr(base, "finch_dequantize"):          # 4-bit base layer (step 7)
        get_W = functools.partial(base.finch_dequantize, dtype)
    else:
        W = base.weight
        get_W = (lambda W=W: W) if W.dtype == dtype else (lambda W=W: W.to(dtype))
    bias = base.bias.to(dtype) if base.bias is not None else None
    return LoRAWeights(get_W, bias, A, B, scale)


# ---------------------------------------------------------------- MLP

def _patch_mlp(module, act):
    original = module.forward

    def forward(self, x):
        if not triton_ok(x):
            return original(x)
        ws = [_weights_of(getattr(self, n), x.dtype) for n in ("gate_proj", "up_proj", "down_proj")]
        if any(w is None for w in ws) or any(w.bias is not None for w in ws):
            return original(x)
        if all(w.A is None for w in ws):                   # no LoRA: just fuse the activation
            g, u, d = (getattr(self, n) for n in ("gate_proj", "up_proj", "down_proj"))
            return d(glu(g(x), u(x), act))
        return lora_mlp(x, *ws, act=act)
    module.forward = types.MethodType(forward, module)


def _patch_lora_linear(layer):
    original = layer.forward

    def forward(self, x, *args, **kwargs):
        lw = _weights_of(self, x.dtype)
        if args or kwargs or lw is None or lw.A is None:
            return original(x, *args, **kwargs)
        return lora_linear(x, lw)
    layer.forward = types.MethodType(forward, layer)


# ---------------------------------------------------------------- loss

def _patch_causal_lm_forward(model):
    original = model.forward
    backbone = getattr(model, model.base_model_prefix, None)
    lm_head = model.get_output_embeddings()
    if backbone is None or not isinstance(lm_head, nn.Linear) or lm_head.bias is not None:
        return False
    if getattr(model.config, "final_logit_softcapping", None):
        return False

    @functools.wraps(original)
    def forward(*args, labels=None, **kwargs):
        if labels is None or args or kwargs.get("fused_lm_head") or kwargs.get("return_dict") is False:
            return original(*args, labels=labels, **kwargs)
        num_items = kwargs.pop("num_items_in_batch", None)
        shift_labels = kwargs.pop("shift_labels", None)
        kwargs.pop("logits_to_keep", None)
        kwargs.pop("use_cache", None)
        out = backbone(use_cache=False, **kwargs)
        h = out.last_hidden_state
        if shift_labels is None:                           # same shift as HF ForCausalLMLoss
            shift_labels = nn.functional.pad(labels, (0, 1), value=IGNORE_INDEX)[..., 1:]
        loss = fused_linear_cross_entropy(h, lm_head.weight.to(h.dtype), shift_labels, n_valid=num_items)
        from transformers.modeling_outputs import CausalLMOutputWithPast
        return CausalLMOutputWithPast(loss=loss, logits=None,
                                      hidden_states=getattr(out, "hidden_states", None),
                                      attentions=getattr(out, "attentions", None))
    model.forward = forward
    return True


# ---------------------------------------------------------------- entry point

def _unwrap(model):
    """PeftModel -> underlying HF CausalLM."""
    if hasattr(model, "get_base_model"):
        return model.get_base_model()
    return model


def patch_model(model, rms_norm=True, rope=True, mlp=True, lora=True, loss=True):
    """Patch in place. Returns a dict of what was patched (counts)."""
    hf = _unwrap(model)
    if getattr(hf, "_finch_patched", False):
        # MLP/loss patches resolve layers at call time; only new LoRA layers need patching
        stats = {"lora_linear": _patch_all_lora(hf) if lora else 0}
        return stats
    mtype = getattr(hf.config, "model_type", "?")
    if mtype not in SUPPORTED:
        log.warning("finchtune: model_type %r is untested; patching what fits.", mtype)
    act = _ACTS_FOR(hf.config)
    stats = {"rms_norm": 0, "rope_modules": 0, "mlp": 0, "lora_linear": 0, "loss": False}

    for m in hf.modules():
        name = type(m).__name__
        if rms_norm and name.endswith("RMSNorm") and "Gemma" not in name:  # Gemma uses (1+w)
            stats["rms_norm"] += _patch_rmsnorm(m)
        elif mlp and act and all(hasattr(m, n) for n in ("gate_proj", "up_proj", "down_proj")):
            _patch_mlp(m, act)
            stats["mlp"] += 1
    if rope:
        stats["rope_modules"] = _patch_rope(hf)
    if loss:
        stats["loss"] = _patch_causal_lm_forward(hf)
    if lora:
        stats["lora_linear"] = _patch_all_lora(hf)
    hf._finch_patched = True
    log.info("finchtune patched: %s", stats)
    return stats


def _patch_all_lora(hf):
    n = 0
    mlp_children = set()
    for m in hf.modules():
        if all(hasattr(m, k) for k in ("gate_proj", "up_proj", "down_proj")):
            mlp_children.update(id(getattr(m, k)) for k in ("gate_proj", "up_proj", "down_proj"))
    for m in hf.modules():
        if id(m) in mlp_children or getattr(m, "_finch_lora", False):
            continue                                       # MLP projections go through lora_mlp
        if _lora_parts(m) is not None:
            _patch_lora_linear(m)
            m._finch_lora = True
            n += 1
    return n


def _ACTS_FOR(config):
    hf_act = getattr(config, "hidden_act", None) or getattr(config, "hidden_activation", None)
    act = _HF_ACTS.get(hf_act)
    return act if act in _ACTS else None
