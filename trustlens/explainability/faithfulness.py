"""Faithfulness of attributions: deletion and insertion curves (Petsiuk et
al., 2018 style) against a random-attribution baseline.

Deletion: progressively replace the most important units (by the
attribution) with the baseline and track the target-class probability; a
faithful attribution makes it fall fast (low area). Insertion: start from the
all-baseline input and restore the most important units first (high area is
good). Areas are the mean over ``n_steps + 1`` equally spaced fractions.
"""

from __future__ import annotations

import torch

from trustlens.explainability.units import UnitSpec


@torch.no_grad()
def _curve(model, inputs, target, units: UnitSpec, scores: torch.Tensor, n_steps: int, mode: str) -> torch.Tensor:
    valid = units.valid(inputs)
    n, U = scores.shape
    s = torch.where(valid, scores, torch.full_like(scores, -float("inf")))
    order = torch.argsort(s, dim=1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(U, device=order.device).expand(n, U))
    n_valid = valid.sum(dim=1, keepdim=True)
    rows = torch.arange(n, device=scores.device)
    probs = []
    for k in range(n_steps + 1):
        top_k = torch.round(n_valid.float() * k / n_steps).long()
        selected = (rank < top_k) & valid
        mask = selected if mode == "deletion" else (valid & ~selected)
        p = torch.softmax(model(**units.apply_mask(inputs, mask)).float(), dim=1)[rows, target]
        probs.append(p)
    return torch.stack(probs, dim=1)          # (n, n_steps + 1)


def deletion_insertion_auc(model, inputs: dict, target: torch.Tensor, units: UnitSpec,
                           scores: torch.Tensor, n_steps: int = 10) -> dict[str, torch.Tensor]:
    d = _curve(model, inputs, target, units, scores, n_steps, "deletion")
    i = _curve(model, inputs, target, units, scores, n_steps, "insertion")
    return {"deletion_auc": d.mean(dim=1), "insertion_auc": i.mean(dim=1),
            "deletion_curve": d, "insertion_curve": i}


def random_scores(units: UnitSpec, inputs: dict, gen: torch.Generator) -> torch.Tensor:
    v = units.valid(inputs)
    return torch.rand(v.shape, generator=gen, device=gen.device).to(v.device)
