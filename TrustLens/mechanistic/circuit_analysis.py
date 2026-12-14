"""Locating the component that carries a feature, and reading its contribution.

``patching_sweep``: for (clean, corrupt) pairs that differ only in the
feature of interest (trigger token flipped; identity word -> neutral word),
the normalised recovery of component c is

    R(c) = sum_i s_i (ld_patched_i - ld_corrupt_i) / sum_i s_i (ld_clean_i - ld_corrupt_i)

with ld = logit(class 1) - logit(class 0) and s_i = sign(ld_clean_i - ld_corrupt_i).
R = 1: patching c alone restores the clean behaviour; R = 0: no effect.

``direct_logit_attribution``: contribution of a component's output at the
read-out position to the predicted-class logit margin, passed through the
final LayerNorm with the (frozen) per-sample scale.

Attention patterns and DLA identify *hypotheses*; only the interventions
(patching, ablation) test them causally (proposal, Stage 2).
"""

from __future__ import annotations

import numpy as np
import torch

from trustlens.mechanistic.activation_cache import Component, component_output
from trustlens.mechanistic.interventions import patched_logits


def _batches(inputs: dict, bs: int):
    n = inputs["tokens"].shape[0]
    for s in range(0, n, bs):
        yield {k: v[s:s + bs] for k, v in inputs.items()}


@torch.no_grad()
def patching_sweep(model, clean: dict, corrupt: dict, comps: list[Component], batch_size: int = 64
                   ) -> dict[str, float]:
    names = sorted({c.hook_name for c in comps})
    num = {c: 0.0 for c in comps}
    den = 0.0
    for cb, xb in zip(_batches(clean, batch_size), _batches(corrupt, batch_size)):
        clean_logits, cache = model.run_with_cache(cb["tokens"], cb.get("lengths"), names_filter=lambda n: n in names)
        corrupt_logits = model.logits_with_hooks(xb["tokens"], xb.get("lengths"), [])
        ld_clean = (clean_logits[:, 1] - clean_logits[:, 0]).float()
        ld_corr = (corrupt_logits[:, 1] - corrupt_logits[:, 0]).float()
        s = torch.sign(ld_clean - ld_corr)
        den += (s * (ld_clean - ld_corr)).sum().item()
        for c in comps:
            pl = patched_logits(model, xb, cache, c)
            num[c] += (s * ((pl[:, 1] - pl[:, 0]).float() - ld_corr)).sum().item()
    return {c.label: num[c] / den if den > 0 else float("nan") for c in comps}


def identify_component(recovery: dict[str, float], threshold: float = 0.5) -> dict:
    """Top component + M6 criteria vs matched components of the same kind."""
    finite = {k: v for k, v in recovery.items() if np.isfinite(v)}
    best = max(finite, key=finite.get)
    kind = Component.parse(best).kind
    matched = [v for k, v in finite.items() if k != best and Component.parse(k).kind == kind]
    return {
        "component": best,
        "recovery": finite[best],
        "matched_mean_recovery": float(np.mean(matched)) if matched else float("nan"),
        "matched_max_recovery": float(np.max(matched)) if matched else float("nan"),
        "m6_identified_ge_threshold": bool(finite[best] >= threshold),
        "m6_matched_mean_below_threshold": bool(matched and np.mean(matched) < threshold),
        "m6_pass": bool(finite[best] >= threshold and matched and np.mean(matched) < threshold),
    }


def _ln_scale_and_weight(model, resid_last: torch.Tensor):
    x = resid_last.float()
    xc = x - x.mean(-1, keepdim=True)
    eps = getattr(model.tl.cfg, "eps", 1e-5)
    scale = (xc.pow(2).mean(-1, keepdim=True) + eps).sqrt()
    w = getattr(model.tl.ln_final, "w", None)
    return scale, (w.float() if w is not None else None)


@torch.no_grad()
def direct_logit_attribution(model, inputs: dict, comp: Component) -> dict[str, np.ndarray]:
    """Per-sample DLA of a component towards the predicted class (binary models)."""
    L = model.n_layers
    final = f"blocks.{L - 1}.hook_resid_post"
    logits, cache = model.run_with_cache(inputs["tokens"], inputs.get("lengths"),
                                         names_filter=lambda n: n in (final, comp.hook_name))
    rows = torch.arange(inputs["tokens"].shape[0], device=inputs["tokens"].device)
    pos = model.final_positions(inputs["tokens"], inputs.get("lengths"))
    out = component_output(model.tl, cache, comp)[rows, pos].float()           # (n, d)
    scale, w = _ln_scale_and_weight(model, cache[final][rows, pos])
    contrib = (out - out.mean(-1, keepdim=True)) / scale
    if w is not None:
        contrib = contrib * w
    u = model.unembed_direction(1, 0).float()
    dla = contrib @ u                                                             # towards class 1
    pred = logits.float().argmax(1)
    sgn = torch.where(pred == 1, 1.0, -1.0)
    margin = sgn * (logits[:, 1] - logits[:, 0]).float()
    toward_pred = sgn * dla
    return {"mech_spurious_dla": toward_pred.cpu().numpy(),
            "mech_spurious_share": (toward_pred / (margin.abs() + 1e-6)).cpu().numpy(),
            "mech_comp_norm": out.norm(dim=1).cpu().numpy()}
