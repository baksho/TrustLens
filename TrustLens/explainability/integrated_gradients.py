"""Integrated Gradients via Captum (``[xai]`` extra).

Tabular / image: ``IntegratedGradients`` on the input (baseline: training
mean for tabular, black image for images).
Tokens: ``LayerIntegratedGradients`` on the token-embedding layer with a
baseline sequence whose valid positions hold a neutral token (PAD for the
synthetic task, BOS/EOS for GPT-2). Attributions are summed over d_model.

Returns unit-level attributions and the completeness gap
|sum(attr) - (f(x) - f(baseline))| / |f(x) - f(baseline)|, where f is the
target-class logit (the completeness axiom says this should be ~0).
"""

from __future__ import annotations

import torch

from trustlens.explainability.units import TokenUnits, UnitSpec


def _require_captum():
    try:
        import captum.attr  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install the [xai] extra: pip install captum") from exc


def _target_logit(model, inputs: dict, target: torch.Tensor) -> torch.Tensor:
    return model(**inputs).float()[torch.arange(len(target)), target]


def integrated_gradients(model, inputs: dict, target: torch.Tensor, units: UnitSpec,
                         n_steps: int = 32, internal_batch_size: int | None = None,
                         baseline_inputs: dict | None = None) -> dict[str, torch.Tensor]:
    _require_captum()
    from captum.attr import IntegratedGradients, LayerIntegratedGradients
    model.eval()
    if isinstance(units, TokenUnits):
        base = units.baseline_inputs(inputs) if baseline_inputs is None else baseline_inputs
        # Extra per-sample inputs (e.g. sequence lengths) go through additional_forward_args so
        # Captum repeats them for every interpolation step of the internal batches.
        keys = sorted(k for k in inputs if k != "tokens")

        def fwd(tokens, *args):
            return model(tokens=tokens, **dict(zip(keys, args))).float()
        lig = LayerIntegratedGradients(fwd, model.embedding_layer())
        attr, delta = lig.attribute(inputs["tokens"], baselines=base["tokens"], target=target, n_steps=n_steps,
                                    additional_forward_args=tuple(inputs[k] for k in keys) or None,
                                    internal_batch_size=internal_batch_size, return_convergence_delta=True)
    else:
        raw = inputs["x"]
        x = raw.float() / 255.0 if raw.dtype == torch.uint8 else raw.float()
        if baseline_inputs is None:
            if units.modality == "tabular":
                bx = units.baseline.to(x.device).expand_as(x)
            else:
                bx = torch.zeros_like(x)
        else:
            bx = baseline_inputs["x"]
        base = {"x": bx}

        def fwd(xx):
            return model(x=xx).float()
        ig = IntegratedGradients(fwd)
        attr, delta = ig.attribute(x, baselines=bx, target=target, n_steps=n_steps,
                                   internal_batch_size=internal_batch_size, return_convergence_delta=True)
        inputs = {"x": x}
    with torch.no_grad():
        gap_total = (_target_logit(model, inputs, target) - _target_logit(model, base, target)).abs()
    unit_attr = units.to_units(attr.detach(), inputs)
    unit_attr = torch.where(units.valid(inputs), unit_attr, torch.zeros_like(unit_attr))
    return {"units": unit_attr.float(), "completeness_gap": (delta.detach().abs() / (gap_total + 1e-8)).float(),
            "inputs": inputs}
