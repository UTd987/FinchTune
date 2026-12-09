"""GRPO (Group Relative Policy Optimization) from scratch, small enough to read.

The idea (DeepSeekMath / R1): for each prompt, sample a GROUP of G completions,
score them with reward functions, and use each completion's reward relative to
its own group as the advantage. No value network, no critic.

    A_i   = (r_i - mean(r_group)) / (std(r_group) + eps)
    ratio = pi_new(token) / pi_old(token)
    loss  = -min(ratio * A, clip(ratio, 1-eps_lo, 1+eps_hi) * A)  + beta * KL(pi_new || pi_ref)

With LoRA, the reference policy is free: it is the same model with the adapters
switched off (`model.disable_adapter()`), so no second copy of the model is kept.

Pieces:
  group_advantages   rewards -> advantages
  grpo_loss          per-token PPO-clip + k3 KL, three normalisations (grpo / dapo / dr_grpo)
  token_logprobs     log p(token) for completion tokens, chunked so full logits never live at once
  GRPOLoop           a complete minimal training loop (generate -> reward -> update)
"""
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ----------------------------------------------------------------- math

def group_advantages(rewards: torch.Tensor, group_size: int, scale: bool = True, eps: float = 1e-4):
    """rewards [n_prompts * G] (grouped contiguously) -> advantages, same shape.

    scale=False is the Dr. GRPO variant: don't divide by std (avoids over-weighting
    near-uniform groups, e.g. a prompt that is almost always solved).
    """
    r = rewards.view(-1, group_size).float()
    adv = r - r.mean(dim=1, keepdim=True)
    if scale:
        adv = adv / (r.std(dim=1, keepdim=True) + eps)
    return adv.view(-1)


def grpo_loss(logp: torch.Tensor, old_logp: torch.Tensor, advantages: torch.Tensor, mask: torch.Tensor,
              ref_logp: Optional[torch.Tensor] = None, beta: float = 0.04,
              eps_low: float = 0.2, eps_high: float = 0.2, loss_type: str = "grpo"):
    """logp/old_logp/ref_logp/mask: [B, T] over completion tokens; advantages [B].

    loss_type:
      grpo     mean over each sequence's tokens, then over sequences (original paper)
      dapo     sum over all tokens / total tokens (long answers not down-weighted)
      dr_grpo  sum over all tokens / (B * T)   (constant normaliser, unbiased)
    """
    mask = mask.float()
    ratio = torch.exp(logp - old_logp)
    A = advantages[:, None]
    unclipped = ratio * A
    clipped = torch.clamp(ratio, 1 - eps_low, 1 + eps_high) * A
    per_tok = -torch.min(unclipped, clipped)

    kl = torch.zeros_like(per_tok)
    if ref_logp is not None and beta != 0.0:
        d = ref_logp - logp
        kl = torch.exp(d) - d - 1                                    # k3 estimator: >= 0, unbiased
        per_tok = per_tok + beta * kl

    if loss_type == "grpo":
        loss = ((per_tok * mask).sum(1) / mask.sum(1).clamp(min=1)).mean()
    elif loss_type == "dapo":
        loss = (per_tok * mask).sum() / mask.sum().clamp(min=1)
    elif loss_type == "dr_grpo":
        loss = (per_tok * mask).sum() / (mask.shape[0] * mask.shape[1])
    else:
        raise ValueError(loss_type)

    with torch.no_grad():
        n = mask.sum().clamp(min=1)
        is_clipped = ((ratio < 1 - eps_low) & (A < 0)) | ((ratio > 1 + eps_high) & (A > 0))
        metrics = {"clip_frac": ((is_clipped.float() * mask).sum() / n).item(),
                   "kl": ((kl * mask).sum() / n).item()}
    return loss, metrics


# ----------------------------------------------------------------- log-probs

def _chunk_logp(h, W, targets):
    logits = (h @ W.t()).float()
    return logits.gather(-1, targets[:, None]).squeeze(-1) - torch.logsumexp(logits, -1)


def token_logprobs(model, input_ids, attention_mask, logits_to_keep: int, chunk: int = 512,
                   temperature: float = 1.0):
    """log p(input_ids[:, t]) for the last `logits_to_keep` positions. Returns [B, logits_to_keep].

    Runs the backbone once, then the LM head in token chunks under checkpoint, so
    only one chunk of [chunk, vocab] logits exists at a time - in forward AND backward.
    """
    hf = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(hf, hf.base_model_prefix)
    lm_head = hf.get_output_embeddings()
    out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    h = out.last_hidden_state[:, -logits_to_keep - 1:-1, :]          # positions that predict the completion
    targets = input_ids[:, -logits_to_keep:]
    B, T, H = h.shape
    h = h.reshape(-1, H)
    if temperature != 1.0:
        h = h / temperature                                         # == logits / temperature (lm_head is linear, no bias)
    targets = targets.reshape(-1)
    W = lm_head.weight
    parts = []
    for s in range(0, h.shape[0], chunk):
        hs, ts = h[s:s + chunk], targets[s:s + chunk]
        if torch.is_grad_enabled() and hs.requires_grad:
            parts.append(checkpoint(_chunk_logp, hs, W, ts, use_reentrant=False))
        else:
            parts.append(_chunk_logp(hs, W, ts))
    return torch.cat(parts).view(B, T)


# ----------------------------------------------------------------- loop

RewardFn = Callable[[List[str], List[str]], List[float]]


@dataclass
class GRPOConfig:
    group_size: int = 8                 # G completions per prompt
    max_new_tokens: int = 128
    temperature: float = 1.0
    top_p: float = 1.0
    beta: float = 0.04                  # KL weight (0 disables the reference model)
    eps_low: float = 0.2
    eps_high: float = 0.28              # DAPO "clip-higher": lets rare good tokens grow faster
    loss_type: str = "dapo"
    scale_rewards: bool = True
    lr: float = 5e-6
    max_grad_norm: float = 1.0
    updates_per_batch: int = 1          # >1 = reuse samples (ratio != 1, clipping matters)
    reward_weights: Optional[List[float]] = None
    log: Callable = field(default=print)


class GRPOLoop:
    """Minimal GRPO trainer. `model` should be a PEFT LoRA model (reference = adapters off)."""

    def __init__(self, model, tokenizer, reward_fns: List[RewardFn], config: GRPOConfig = None,
                 optimizer=None):
        self.model, self.tok, self.reward_fns = model, tokenizer, reward_fns
        self.cfg = config or GRPOConfig()
        params = [p for p in model.parameters() if p.requires_grad]
        self.opt = optimizer or torch.optim.AdamW(params, lr=self.cfg.lr, weight_decay=0.0)
        self.params = params
        self.step_count = 0
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"                               # generation needs left padding

    def _rewards(self, prompts, completions):
        w = self.cfg.reward_weights or [1.0] * len(self.reward_fns)
        total = torch.zeros(len(completions))
        per_fn = {}
        for fn, wi in zip(self.reward_fns, w):
            r = torch.tensor(fn(prompts, completions), dtype=torch.float32)
            per_fn[getattr(fn, "__name__", "reward")] = r.mean().item()
            total += wi * r
        return total, per_fn

    @torch.no_grad()
    def _sample(self, prompts):
        cfg, model = self.cfg, self.model
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(next(model.parameters()).device)
        ids = enc.input_ids.repeat_interleave(cfg.group_size, 0)
        am = enc.attention_mask.repeat_interleave(cfg.group_size, 0)
        was_training = model.training
        model.eval()
        out = model.generate(input_ids=ids, attention_mask=am, do_sample=True, temperature=cfg.temperature,
                             top_p=cfg.top_p, max_new_tokens=cfg.max_new_tokens,
                             pad_token_id=self.tok.pad_token_id)
        model.train(was_training)
        P = ids.shape[1]
        comp = out[:, P:]
        # completion mask: tokens up to and including the first EOS
        is_eos = comp == self.tok.eos_token_id
        first = torch.where(is_eos.any(1), is_eos.float().argmax(1), torch.full_like(is_eos[:, 0], comp.shape[1], dtype=torch.long))
        cmask = (torch.arange(comp.shape[1], device=comp.device)[None] <= first[:, None]).long()
        full_am = torch.cat([am, cmask], 1)
        texts = self.tok.batch_decode(comp * cmask + self.tok.pad_token_id * (1 - cmask), skip_special_tokens=True)
        return out, full_am, cmask, texts

    def step(self, prompts: List[str]):
        cfg, model = self.cfg, self.model
        seqs, am, cmask, texts = self._sample(prompts)
        rep_prompts = [p for p in prompts for _ in range(cfg.group_size)]
        rewards, per_fn = self._rewards(rep_prompts, texts)
        adv = group_advantages(rewards, cfg.group_size, scale=cfg.scale_rewards).to(seqs.device)
        T = cmask.shape[1]

        with torch.no_grad():
            old = token_logprobs(model, seqs, am, T, temperature=cfg.temperature)
            ref = None
            if cfg.beta != 0.0 and hasattr(model, "disable_adapter"):
                with model.disable_adapter():
                    ref = token_logprobs(model, seqs, am, T, temperature=cfg.temperature)

        model.train()
        for _ in range(cfg.updates_per_batch):
            logp = token_logprobs(model, seqs, am, T, temperature=cfg.temperature)
            loss, m = grpo_loss(logp, old, adv, cmask, ref, cfg.beta, cfg.eps_low, cfg.eps_high, cfg.loss_type)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm)
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
        self.step_count += 1
        stats = {"step": self.step_count, "loss": loss.item(), "reward": rewards.mean().item(),
                 "reward_std": rewards.std().item(), "grad_norm": float(gnorm),
                 "completion_len": cmask.sum(1).float().mean().item(), **m, **per_fn}
        if cfg.log:
            cfg.log(stats)
        return stats


def make_trl_grpo_trainer(model, tokenizer, reward_funcs, train_dataset, **grpo_config_kwargs):
    """Same model, TRL's full-featured GRPOTrainer (vLLM generation, multi-GPU, logging...).

    finchtune's offloaded checkpointing is kept, so TRL's own is turned off.
    """
    from trl import GRPOConfig as TRLConfig, GRPOTrainer

    grpo_config_kwargs.setdefault("output_dir", "grpo_out")
    grpo_config_kwargs["gradient_checkpointing"] = False
    args = TRLConfig(**grpo_config_kwargs)
    return GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=reward_funcs,
                       args=args, train_dataset=train_dataset)
