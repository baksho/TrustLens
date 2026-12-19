"""TransformerLens-based classifiers (``[mech]`` extra, transformer_lens==3.9.0).

Both classifiers expose the same hook-friendly interface used by the
mechanistic module:

    final_positions(tokens, lengths)            -> index of the read-out token
    logits_with_hooks(tokens, lengths, hooks)   -> class logits with TL fwd hooks
    run_with_cache(tokens, lengths, names)      -> (logits, ActivationCache)
    unembed_direction(c1, c0)                   -> d_model vector for logit(c1)-logit(c0)

TinyTransformerClassifier: 1-2 layer HookedTransformer trained from scratch;
class logits are read at the final (CLS) position via ``d_vocab_out``.

GPT2Classifier: pretrained GPT-2 small (HookedTransformer.from_pretrained with
TransformerLens' default weight processing, as used when the public GPT-2
SAEs were trained) + a linear head on the final-LN residual at the last real
token. The first ``n_frozen_blocks`` blocks and the embeddings are frozen, so
the residual stream up to ``blocks.<n_frozen_blocks>.hook_resid_pre`` is
exactly the pretrained model's, which keeps pretrained SAEs valid there.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _require_tl():
    try:
        from transformer_lens import HookedTransformer, HookedTransformerConfig
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install the [mech] extra: pip install 'transformer_lens==3.9.0'") from exc
    return HookedTransformer, HookedTransformerConfig


class _TLClassifierBase(nn.Module):
    tl: nn.Module

    @property
    def n_layers(self) -> int:
        return self.tl.cfg.n_layers

    def feature_hook_names(self) -> list[str]:
        return [f"blocks.{l}.hook_resid_post" for l in range(self.n_layers - 1)]

    def forward_with_features(self, tokens, lengths=None):
        names = self.feature_hook_names()
        logits, cache = self.run_with_cache(tokens, lengths, names_filter=lambda n: n in names)
        pos = self.final_positions(tokens, lengths)
        rows = torch.arange(tokens.shape[0], device=tokens.device)
        feats = {f"resid_post_{n.split('.')[1]}": cache[n][rows, pos] for n in names}
        feats["penultimate"] = self.penultimate(tokens, lengths)
        return logits, feats


class TinyTransformerClassifier(_TLClassifierBase):
    def __init__(self, vocab_size: int, n_ctx: int, n_classes: int = 2, n_layers: int = 2,
                 d_model: int = 64, n_heads: int = 4, d_mlp: int = 256, seed: int = 0):
        super().__init__()
        HookedTransformer, HookedTransformerConfig = _require_tl()
        cfg = HookedTransformerConfig(
            n_layers=n_layers, d_model=d_model, n_ctx=n_ctx, d_head=d_model // n_heads,
            n_heads=n_heads, d_mlp=d_mlp, d_vocab=vocab_size, d_vocab_out=n_classes,
            act_fn="relu", normalization_type="LN", seed=seed)
        self.tl = HookedTransformer(cfg)

    def final_positions(self, tokens, lengths=None):
        return torch.full((tokens.shape[0],), tokens.shape[1] - 1, dtype=torch.long, device=tokens.device)

    def forward(self, tokens, lengths=None):
        return self.tl(tokens)[:, -1, :]

    def logits_with_hooks(self, tokens, lengths=None, hooks=()):
        return self.tl.run_with_hooks(tokens, fwd_hooks=list(hooks))[:, -1, :]

    def run_with_cache(self, tokens, lengths=None, names_filter=None):
        out, cache = self.tl.run_with_cache(tokens, names_filter=names_filter)
        return out[:, -1, :], cache

    def penultimate(self, tokens, lengths=None):
        _, cache = self.tl.run_with_cache(tokens, names_filter=lambda n: n == "ln_final.hook_normalized")
        return cache["ln_final.hook_normalized"][:, -1, :]

    def unembed_direction(self, c1: int = 1, c0: int = 0) -> torch.Tensor:
        W_U = self.tl.W_U
        return W_U[:, c1] - W_U[:, c0]

    def embedding_layer(self) -> nn.Module:
        return self.tl.embed


class GPT2Classifier(_TLClassifierBase):
    def __init__(self, n_classes: int = 2, n_frozen_blocks: int = 8, model_name: str = "gpt2",
                 device: str | torch.device | None = None, tl_model: nn.Module | None = None):
        super().__init__()
        HookedTransformer, _ = _require_tl()
        self.tl = tl_model if tl_model is not None else HookedTransformer.from_pretrained(model_name, device=device)
        self.n_frozen_blocks = int(n_frozen_blocks)
        self.head = nn.Linear(self.tl.cfg.d_model, n_classes)
        for name, p in self.tl.named_parameters():
            frozen = (name.startswith("embed") or name.startswith("pos_embed") or name.startswith("unembed")
                      or any(name.startswith(f"blocks.{b}.") for b in range(self.n_frozen_blocks)))
            p.requires_grad_(not frozen)

    # --- interface -----------------------------------------------------------
    def final_positions(self, tokens, lengths):
        return (lengths.to(tokens.device) - 1).clamp(min=0)

    def _readout(self, resid, tokens, lengths):
        rows = torch.arange(tokens.shape[0], device=tokens.device)
        last = resid[rows, self.final_positions(tokens, lengths)]      # (B, d)
        return self.tl.ln_final(last[:, None, :])[:, 0, :]

    def forward(self, tokens, lengths):
        resid = self.tl(tokens, stop_at_layer=self.n_layers)
        return self.head(self._readout(resid, tokens, lengths))

    def logits_with_hooks(self, tokens, lengths, hooks=()):
        resid = self.tl.run_with_hooks(tokens, fwd_hooks=list(hooks), stop_at_layer=self.n_layers)
        return self.head(self._readout(resid, tokens, lengths))

    def run_with_cache(self, tokens, lengths, names_filter=None):
        final = f"blocks.{self.n_layers - 1}.hook_resid_post"

        def keep(name):
            return name == final or (names_filter(name) if names_filter else True)
        _, cache = self.tl.run_with_cache(tokens, names_filter=keep, stop_at_layer=self.n_layers)
        return self.head(self._readout(cache[final], tokens, lengths)), cache

    def penultimate(self, tokens, lengths):
        resid = self.tl(tokens, stop_at_layer=self.n_layers)
        return self._readout(resid, tokens, lengths)

    def unembed_direction(self, c1: int = 1, c0: int = 0) -> torch.Tensor:
        W = self.head.weight
        return W[c1] - W[c0]

    def embedding_layer(self) -> nn.Module:
        return self.tl.embed

    # --- checkpoint only what is trained ---------------------------------------
    def trainable_state_dict(self) -> dict:
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in keep}
