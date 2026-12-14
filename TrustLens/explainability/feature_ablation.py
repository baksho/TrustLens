"""Perturbation-based attribution: feature (unit) ablation.

Tabular and image inputs use Captum ``FeatureAblation`` (images with a patch
``feature_mask``). Token inputs use an equivalent per-position occlusion
(replace one position with the baseline token), because Captum's ablation
arithmetic is defined for float inputs. Score = drop in the target-class
logit when the unit is replaced by its baseline.
"""

from __future__ import annotations

import torch

from trustlens.explainability.units import ImageUnits, TokenUnits, UnitSpec


@torch.no_grad()
def _token_occlusion(model, inputs: dict, target: torch.Tensor, units: TokenUnits) -> torch.Tensor:
    tok = inputs["tokens"]
    n, L = tok.shape
    valid = units.valid(inputs)
    rows = torch.arange(n, device=tok.device)
    base_logit = model(**inputs).float()[rows, target]
    out = torch.zeros(n, L, device=tok.device)
    for pos in range(L):
        if not valid[:, pos].any():
            continue
        mask = torch.zeros_like(valid)
        mask[:, pos] = True
        masked = units.apply_mask(inputs, mask)
        out[:, pos] = base_logit - model(**masked).float()[rows, target]
    return torch.where(valid, out, torch.zeros_like(out))


def feature_ablation(model, inputs: dict, target: torch.Tensor, units: UnitSpec) -> torch.Tensor:
    """Returns (n, U) unit importance (target-logit drop)."""
    model.eval()
    if isinstance(units, TokenUnits):
        return _token_occlusion(model, inputs, target, units)
    from captum.attr import FeatureAblation
    x = inputs["x"]
    x = x.float() / 255.0 if x.dtype == torch.uint8 else x.float()

    def fwd(xx):
        return model(x=xx).float()
    fa = FeatureAblation(fwd)
    if isinstance(units, ImageUnits):
        attr = fa.attribute(x, baselines=0.0, target=target, feature_mask=units.feature_mask(x.device))
        return units.to_units(attr, {"x": x}) / (units.p * units.p * x.shape[1])  # undo broadcast sum
    baseline = units.baseline.to(x.device)[None, :]
    return fa.attribute(x, baselines=baseline, target=target)
