"""Tiny stand-ins used only by tests / offline smoke runs (``fake_data: true``).
They let the GPT-2 pipeline run end-to-end without downloading GPT-2, its
tokenizer or SAEs. Never used for reported results."""

from __future__ import annotations

import torch
import torch.nn as nn


class FakeTokenizer:
    """Word-hash tokenizer with the subset of the HF call API that TrustLens uses."""

    vocab = 512
    bos_token_id = 0
    eos_token_id = 0

    def _ids(self, text: str) -> list[int]:
        return [1 + (sum(ord(c) * 31 ** i for i, c in enumerate(w)) % (self.vocab - 1)) for w in text.split()]

    def __call__(self, texts, add_special_tokens=False, truncation=True, max_length=None):
        out = []
        for t in texts:
            ids = self._ids(t)
            out.append(ids[:max_length] if truncation and max_length else ids)
        return {"input_ids": out}

    def encode(self, text, add_special_tokens=False):
        return self._ids(text)

    def decode(self, ids):
        return " ".join(f"<{i}>" for i in ids)


def fake_gpt2_like(n_layers: int = 4, d_model: int = 32, n_ctx: int = 64):
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    cfg = HookedTransformerConfig(n_layers=n_layers, d_model=d_model, n_ctx=n_ctx, d_head=8, n_heads=4,
                                  d_mlp=4 * d_model, d_vocab=FakeTokenizer.vocab, act_fn="gelu",
                                  normalization_type="LNPre", seed=0)
    return HookedTransformer(cfg)


class RandomSAE(nn.Module):
    """Minimal SAE with the encode/decode API of sae_lens SAEs (tests only)."""

    def __init__(self, d_in: int, d_sae: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W_enc = nn.Parameter(torch.randn(d_in, d_sae, generator=g) / d_in ** 0.5)
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(self.W_enc.detach().T.clone())
        self.b_dec = nn.Parameter(torch.zeros(d_in))

    def encode(self, x):
        return torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, f):
        return f @ self.W_dec + self.b_dec
