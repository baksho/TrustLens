"""SAE-feature signals on GPT-2 (SAELens pretrained residual-stream SAEs).

Loaded with ``SAE.from_pretrained(release, sae_id)`` (sae_lens 6.x API).
Applied to ``blocks.<L>.hook_resid_pre`` of the classifier's (frozen)
lower layers, where the residual stream equals the pretrained model's.

Per-sample signals for each SAE layer L (valid tokens exclude BOS, whose
norm is atypical, and padding):
  mech_sae<L>_recon_mean   mean relative reconstruction error ||x - x_hat||^2 / ||x||^2
  mech_sae<L>_recon_last   same at the read-out token
  mech_sae<L>_l0_last      number of active features at the read-out token
  mech_sae<L>_rare_mass    mean share of activation mass on features that fire on
                           < ``rare_feature_frequency`` of training tokens
"""

from __future__ import annotations

import numpy as np
import torch


def load_saes(release: str, layers: list[int], device) -> dict[int, torch.nn.Module]:
    from sae_lens import SAE
    return {L: SAE.from_pretrained(release=release, sae_id=f"blocks.{L}.hook_resid_pre", device=str(device)).eval()
            for L in layers}


def _valid_mask(tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    L = tokens.shape[1]
    pos = torch.arange(L, device=tokens.device)[None, :]
    return (pos >= 1) & (pos < lengths.to(tokens.device)[:, None])


class SAESignalExtractor:
    def __init__(self, saes: dict[int, torch.nn.Module], rare_frequency: float = 1e-3):
        self.saes = saes
        self.rare_frequency = rare_frequency
        self.firing_freq: dict[int, torch.Tensor] = {}

    def _acts(self, model, inputs):
        names = [f"blocks.{L}.hook_resid_pre" for L in self.saes]
        _, cache = model.run_with_cache(inputs["tokens"], inputs["lengths"], names_filter=lambda n: n in names)
        return {L: cache[f"blocks.{L}.hook_resid_pre"].float() for L in self.saes}

    @torch.no_grad()
    def fit_frequencies(self, model, batches, max_tokens: int = 200_000) -> None:
        counts = {L: None for L in self.saes}
        n_tok = 0
        for inputs in batches:
            valid = _valid_mask(inputs["tokens"], inputs["lengths"])
            acts = self._acts(model, inputs)
            for L, sae in self.saes.items():
                f = sae.encode(acts[L][valid])
                c = (f > 0).float().sum(0)
                counts[L] = c if counts[L] is None else counts[L] + c
            n_tok += int(valid.sum())
            if n_tok >= max_tokens:
                break
        self.firing_freq = {L: counts[L] / max(1, n_tok) for L in self.saes}

    @torch.no_grad()
    def signals(self, model, inputs) -> dict[str, np.ndarray]:
        tokens, lengths = inputs["tokens"], inputs["lengths"]
        valid = _valid_mask(tokens, lengths).float()
        rows = torch.arange(tokens.shape[0], device=tokens.device)
        last = (lengths.to(tokens.device) - 1).clamp(min=0)
        acts = self._acts(model, inputs)
        out = {}
        for L, sae in self.saes.items():
            x = acts[L]
            f = sae.encode(x)
            x_hat = sae.decode(f)
            rel = (x - x_hat).pow(2).sum(-1) / (x.pow(2).sum(-1) + 1e-8)        # (n, pos)
            denom = valid.sum(1).clamp(min=1)
            out[f"mech_sae{L}_recon_mean"] = ((rel * valid).sum(1) / denom).cpu().numpy()
            out[f"mech_sae{L}_recon_last"] = rel[rows, last].cpu().numpy()
            out[f"mech_sae{L}_l0_last"] = (f[rows, last] > 0).float().sum(-1).cpu().numpy()
            if L in self.firing_freq:
                rare = (self.firing_freq[L] < self.rare_frequency).float().to(f.device)
                mass = f.sum(-1)
                rare_share = (f * rare).sum(-1) / (mass + 1e-8)
                out[f"mech_sae{L}_rare_mass"] = ((rare_share * valid).sum(1) / denom).cpu().numpy()
        return out
