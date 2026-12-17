"""Conditional next-token law adapters. Every model exposes full log p_t(.) at temperature T."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class CondModel:
    name: str
    vocab: int

    def log_probs(self, histories: list[list[int]], temperature: float = 1.0) -> torch.Tensor:
        raise NotImplementedError


def quantize_weights_(model: torch.nn.Module, bits: int) -> torch.nn.Module:
    """In-place per-tensor linear weight rounding; a stand-in for serving a quantized model."""
    levels = 2**bits - 1
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() < 2:
                continue
            lo, hi = p.min(), p.max()
            step = (hi - lo) / levels
            if step > 0:
                p.copy_(torch.round((p - lo) / step) * step + lo)
    return model


class NanoGPT(CondModel):
    def __init__(self, ckpt_path: str | Path, name: str | None = None, quant_bits: int | None = None):
        from .third_party.nanogpt_model import GPT, GPTConfig

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model = GPT(GPTConfig(**ck["model_args"]))
        self.model.load_state_dict(ck["model"])
        if quant_bits:
            quantize_weights_(self.model, quant_bits)
        self.model.to(DEVICE).eval()
        self.block = self.model.config.block_size
        self.vocab = self.model.config.vocab_size
        self.name = name or Path(ckpt_path).stem

    @torch.no_grad()
    def log_probs(self, histories, temperature=1.0):
        w = min(self.block, max(len(h) for h in histories))
        # Histories shorter than the window are left-padded with a newline token; the
        # streams start with long prompts so this only affects the first few steps.
        ids = [([0] * w + h)[-w:] for h in histories]
        x = torch.tensor(ids, device=DEVICE)
        logits, _ = self.model(x)
        return F.log_softmax(logits[:, -1, :] / temperature, dim=-1)


class HFModel(CondModel):
    def __init__(self, repo: str, name: str | None = None, window: int = 128,
                 quant_bits: int | None = None, pad_id: int = 0):
        from transformers import AutoModelForCausalLM

        self.model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32)
        if quant_bits:
            quantize_weights_(self.model, quant_bits)
        self.model.to(DEVICE).eval()
        self.window = window
        self.pad_id = pad_id
        self.vocab = self.model.config.vocab_size
        self.name = name or repo.split("/")[-1]

    @torch.no_grad()
    def log_probs(self, histories, temperature=1.0):
        h = [x[-self.window:] for x in histories]
        w = max(len(x) for x in h)
        ids = torch.full((len(h), w), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(h), w), dtype=torch.long)
        for i, x in enumerate(h):
            ids[i, w - len(x):] = torch.tensor(x)
            mask[i, w - len(x):] = 1
        ids, mask = ids.to(DEVICE), mask.to(DEVICE)
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos).logits
        return F.log_softmax(logits[:, -1, :].float() / temperature, dim=-1)


class Tempered(CondModel):
    """A cheaper model whose outputs are re-tempered: the DiFR-style evasion of mean-NLL audits."""

    def __init__(self, base: CondModel, tau: float):
        self.base, self.tau = base, tau
        self.vocab, self.name = base.vocab, f"{base.name}@tau{tau}"

    def log_probs(self, histories, temperature=1.0):
        return self.base.log_probs(histories, temperature * self.tau)


def entropy_terms(logp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """H(p) and Var_p(log p) for each row."""
    p = logp.exp()
    h = -(p * logp).sum(-1)
    v = (p * logp.pow(2)).sum(-1) - h.pow(2)
    return h, v.clamp(min=0.0)


LOG2 = math.log(2.0)
