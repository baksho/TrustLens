"""Attribution *units*: the granularity at which explanations are compared,
perturbed and evaluated.

  tabular  one unit per input feature
  image    one unit per p x p patch (all channels)
  tokens   one unit per token position (padding, BOS and the CLS read-out
           position are not valid units)

A UnitSpec converts raw attributions to unit scores, builds masked inputs
(units replaced by the baseline), and produces small perturbations for
explanation-stability tests.
"""

from __future__ import annotations

import torch


class UnitSpec:
    modality = "base"

    def n_units(self, inputs: dict) -> int: ...
    def valid(self, inputs: dict) -> torch.Tensor: ...                      # (n, U) bool
    def to_units(self, attr: torch.Tensor, inputs: dict) -> torch.Tensor: ...  # (n, U)
    def apply_mask(self, inputs: dict, unit_mask: torch.Tensor) -> dict: ...   # mask True -> baseline
    def perturb(self, inputs: dict, gen: torch.Generator) -> dict: ...


class TabularUnits(UnitSpec):
    modality = "tabular"

    def __init__(self, baseline: torch.Tensor, feature_std: torch.Tensor, noise: float):
        self.baseline = baseline.float()          # (D,)
        self.std = feature_std.float()
        self.noise = noise

    def n_units(self, inputs):
        return inputs["x"].shape[1]

    def valid(self, inputs):
        return torch.ones_like(inputs["x"], dtype=torch.bool)

    def to_units(self, attr, inputs):
        return attr

    def apply_mask(self, inputs, unit_mask):
        x = inputs["x"]
        return {"x": torch.where(unit_mask, self.baseline.to(x.device).expand_as(x), x)}

    def perturb(self, inputs, gen):
        x = inputs["x"]
        eps = torch.randn(x.shape, generator=gen, device=gen.device).to(x.device)
        return {"x": x + self.noise * self.std.to(x.device) * eps}


class ImageUnits(UnitSpec):
    modality = "image"

    def __init__(self, height: int, width: int, patch: int, noise: float):
        assert height % patch == 0 and width % patch == 0
        self.h, self.w, self.p, self.noise = height // patch, width // patch, patch, noise

    def n_units(self, inputs):
        return self.h * self.w

    def feature_mask(self, device) -> torch.Tensor:
        """(1, 1, H, W) integer mask for Captum FeatureAblation."""
        ids = torch.arange(self.h * self.w, device=device).view(self.h, self.w)
        return ids.repeat_interleave(self.p, 0).repeat_interleave(self.p, 1)[None, None]

    def valid(self, inputs):
        return torch.ones(inputs["x"].shape[0], self.h * self.w, dtype=torch.bool, device=inputs["x"].device)

    def to_units(self, attr, inputs):
        n = attr.shape[0]
        a = attr.sum(dim=1).view(n, self.h, self.p, self.w, self.p)
        return a.sum(dim=(2, 4)).reshape(n, -1)

    def apply_mask(self, inputs, unit_mask):
        x = inputs["x"]
        n = x.shape[0]
        pix = unit_mask.view(n, self.h, self.w).repeat_interleave(self.p, 1).repeat_interleave(self.p, 2)
        return {"x": torch.where(pix[:, None], torch.zeros_like(x), x)}

    def perturb(self, inputs, gen):
        x = inputs["x"]
        eps = torch.randn(x.shape, generator=gen, device=gen.device).to(x.device)
        return {"x": (x + self.noise * eps).clamp(0, 1)}


class TokenUnits(UnitSpec):
    """Token positions. ``readout`` = "last" (tiny Transformer, CLS at the end)
    or "lengths" (GPT-2, BOS at position 0, right padding)."""

    modality = "tokens"

    def __init__(self, baseline_token: int, readout: str, frac: float,
                 perturb_pool: tuple[int, int] | None = None, protected_tokens: tuple[int, ...] = ()):
        self.baseline_token = int(baseline_token)
        self.readout = readout
        self.frac = frac
        self.perturb_pool = perturb_pool           # (low, high) token ids to sample replacements from
        self.protected = protected_tokens          # never perturbed (e.g. A/B/trigger tokens)

    def n_units(self, inputs):
        return inputs["tokens"].shape[1]

    def valid(self, inputs):
        tok = inputs["tokens"]
        n, L = tok.shape
        pos = torch.arange(L, device=tok.device)[None, :].expand(n, L)
        if self.readout == "last":
            return pos < L - 1
        lengths = inputs["lengths"].to(tok.device)[:, None]
        return (pos >= 1) & (pos < lengths)

    def to_units(self, attr, inputs):
        return attr.sum(dim=-1)

    def baseline_inputs(self, inputs) -> dict:
        tok = inputs["tokens"]
        base = torch.where(self.valid(inputs), torch.full_like(tok, self.baseline_token), tok)
        return {**inputs, "tokens": base}

    def apply_mask(self, inputs, unit_mask):
        tok = inputs["tokens"]
        m = unit_mask & self.valid(inputs)
        return {**inputs, "tokens": torch.where(m, torch.full_like(tok, self.baseline_token), tok)}

    def perturb(self, inputs, gen):
        tok = inputs["tokens"]
        valid = self.valid(inputs)
        for t in self.protected:
            valid &= tok != t
        r = torch.rand(tok.shape, generator=gen, device=gen.device).to(tok.device)
        chosen = valid & (r < self.frac)
        if self.perturb_pool is None:
            repl = torch.full_like(tok, self.baseline_token)
        else:
            lo, hi = self.perturb_pool
            repl = torch.randint(lo, hi, tok.shape, generator=gen, device=gen.device).to(tok.device)
        return {**inputs, "tokens": torch.where(chosen, repl, tok)}
