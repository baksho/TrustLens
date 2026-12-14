"""Causal interventions on components: activation patching and mean ablation.

Patching (denoising direction): run the *corrupted* input while overwriting
one component's activation with its value on the *clean* input, at all
positions. Mean ablation: replace a component's activation by its mean over
a reference (in-distribution) set.
"""

from __future__ import annotations

import torch

from trustlens.mechanistic.activation_cache import Component


def _hook_replace(comp: Component, source: torch.Tensor):
    def hook(act, hook):
        src = source.to(act.dtype)
        if comp.kind == "head":
            act[:, :, comp.head, :] = src[:, :, comp.head, :] if src.dim() == 4 else src
        else:
            act[:] = src
        return act
    return hook


@torch.no_grad()
def patched_logits(model, corrupt_inputs: dict, clean_cache, comp: Component) -> torch.Tensor:
    hooks = [(comp.hook_name, _hook_replace(comp, clean_cache[comp.hook_name]))]
    return model.logits_with_hooks(corrupt_inputs["tokens"], corrupt_inputs.get("lengths"), hooks)


@torch.no_grad()
def reference_means(model, ref_inputs_iter, comps: list[Component]) -> dict[Component, torch.Tensor]:
    """Mean activation per component over reference batches.

    Fixed-length inputs: per-position mean, shape (pos, ...). Variable-length
    (GPT-2): one mean over all valid token positions, broadcast to every position.
    """
    names = sorted({c.hook_name for c in comps})
    sums, counts = {}, {}
    for inputs in ref_inputs_iter:
        _, cache = model.run_with_cache(inputs["tokens"], inputs.get("lengths"), names_filter=lambda n: n in names)
        lengths = inputs.get("lengths")
        for n in names:
            a = cache[n].float()
            if lengths is None:
                s, c = a.sum(0), a.shape[0]
            else:
                L = a.shape[1]
                valid = (torch.arange(L, device=a.device)[None, :] < lengths.to(a.device)[:, None])
                valid = valid.view(*valid.shape, *([1] * (a.dim() - 2)))
                s = (a * valid).sum(dim=(0, 1))
                c = valid.sum()
            sums[n] = sums.get(n, 0) + s
            counts[n] = counts.get(n, 0) + c
    means = {n: sums[n] / counts[n] for n in names}
    out = {}
    for c in comps:
        m = means[c.hook_name]
        if c.kind == "head":
            m = m[..., c.head, :]                      # (pos, d_head) or (d_head,)
        out[c] = m
    return out


@torch.no_grad()
def mean_ablated_logits(model, inputs: dict, comp: Component, mean: torch.Tensor) -> torch.Tensor:
    def hook(act, hook):
        m = mean.to(act.dtype).to(act.device)
        if m.dim() == 2:                              # per-position mean (pos, d): align positions
            m = m[: act.shape[1]]
        # m.dim() == 1: one global mean vector, broadcast over batch and positions
        if comp.kind == "head":
            act[:, :, comp.head, :] = m
        else:
            act[:] = m
        return act
    return model.logits_with_hooks(inputs["tokens"], inputs.get("lengths"), [(comp.hook_name, hook)])
