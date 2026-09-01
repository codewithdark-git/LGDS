"""Backbone helpers: read d_model from the actual loaded Qwen3 config at runtime.

PDF Sec 7.1 flags that d_model must be confirmed against the real Qwen3-1.7B
configuration rather than hardcoded. It is 2048 (measured 2026-07-31), so the
exact total of 40,926,208 (Eq. 10) holds for the real backbone; this module still
reads the value from the loaded config instead of assuming it.

BackboneEncoder wraps the frozen Qwen3 backbone as a fixed feature extractor
(PDF Sec 7.2): a problem statement is encoded once, pooled, and projected via
W_proj into the shared latent space.
"""
from __future__ import annotations

import os

import torch
from torch import nn

DEFAULT_BACKBONE = "Qwen/Qwen3-1.7B"


def backbone_d_model(model_name: str = DEFAULT_BACKBONE, token: str | None = None) -> int:
    """Return the model's hidden_size from its config.json (no weights loaded)."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_name, token=token)
    hidden = getattr(cfg, "hidden_size", None)
    if hidden is None:
        raise ValueError(f"config for {model_name} has no hidden_size")
    return int(hidden)


def backbone_config(model_name: str = DEFAULT_BACKBONE, token: str | None = None) -> dict:
    """Return the runtime-relevant backbone config fields for logging."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_name, token=token)
    return {
        "name": model_name,
        "hidden_size": int(cfg.hidden_size),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "vocab_size": int(cfg.vocab_size),
        "model_type": getattr(cfg, "model_type", None),
    }


class BackboneEncoder(nn.Module):
    """Frozen Qwen3 backbone as a fixed feature extractor (PDF Sec 7.2).

    Encodes problem texts and returns the mean-pooled last hidden state
    (B, d_model), which is then projected to the latent space by W_proj. All
    backbone parameters are frozen and never optimized.
    """

    def __init__(self, model_name: str = DEFAULT_BACKBONE, dtype: torch.dtype = torch.bfloat16,
                 token: str | None = None, device: str = "cuda"):
        from transformers import AutoModel, AutoTokenizer

        super().__init__()
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        self.model = AutoModel.from_pretrained(
            model_name, token=token, torch_dtype=dtype, device_map=device
        )
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.d_model = self.model.config.hidden_size

    @torch.no_grad()
    def encode(self, texts: list[str]) -> torch.Tensor:
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                             max_length=512).to(self.model.device)
        out = self.model(**enc)
        last = out.last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(last.dtype)
        return (last * mask).sum(dim=1) / mask.sum(dim=1)  # (B, d_model)

