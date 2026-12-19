"""Component definitions and activation collection for TransformerLens classifiers.

A *component* is an attention head (``hook_z`` slice) or an MLP layer
(``hook_mlp_out``). Its *output* in the residual stream at a position is
z_h @ W_O[l, h] for a head and the MLP output for an MLP.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Component:
    kind: str          # "head" | "mlp"
    layer: int
    head: int | None = None

    @property
    def hook_name(self) -> str:
        return f"blocks.{self.layer}.attn.hook_z" if self.kind == "head" else f"blocks.{self.layer}.hook_mlp_out"

    @property
    def label(self) -> str:
        return f"L{self.layer}H{self.head}" if self.kind == "head" else f"L{self.layer}MLP"

    @classmethod
    def parse(cls, label: str) -> "Component":
        layer_part, rest = label[1:].split("H") if "H" in label else (label[1:].replace("MLP", ""), None)
        return cls("head", int(layer_part), int(rest)) if rest is not None else cls("mlp", int(layer_part))


def all_components(tl_model, include_mlps: bool = True) -> list[Component]:
    cfg = tl_model.cfg
    comps = [Component("head", l, h) for l in range(cfg.n_layers) for h in range(cfg.n_heads)]
    if include_mlps and not cfg.attn_only:
        comps += [Component("mlp", l) for l in range(cfg.n_layers)]
    return comps


def component_output(tl_model, cache, comp: Component) -> torch.Tensor:
    """Residual-stream write of the component, shape (batch, pos, d_model)."""
    act = cache[comp.hook_name]
    if comp.kind == "head":
        return act[:, :, comp.head, :] @ tl_model.W_O[comp.layer, comp.head]
    return act


@torch.no_grad()
def collect(model, inputs: dict, hook_names: list[str]) -> tuple[torch.Tensor, dict]:
    """Run the classifier and cache the named hooks. Returns (logits, cache)."""
    names = set(hook_names)
    return model.run_with_cache(inputs["tokens"], inputs.get("lengths"), names_filter=lambda n: n in names)
