"""Batched inference returning logits and (optionally) internal features."""

from __future__ import annotations

import numpy as np
import torch

from trustlens.data.base import Split


@torch.no_grad()
def predict(model: torch.nn.Module, split: Split, device: torch.device, batch_size: int = 512,
            amp: bool = False, layers: list[str] | None = None, index: np.ndarray | None = None
            ) -> dict[str, np.ndarray]:
    """Return {"logits": (n, C)} plus {"feat/<layer>": (n, d)} for requested layers."""
    model.eval()
    n = len(split) if index is None else len(index)
    order = np.arange(len(split)) if index is None else np.asarray(index)
    logits, feats = [], {l: [] for l in (layers or [])}
    use_amp = amp and device.type == "cuda"
    for start in range(0, n, batch_size):
        idx = torch.as_tensor(order[start:start + batch_size], dtype=torch.long)
        inputs = {k: v[idx.to(v.device)].to(device) for k, v in split.inputs.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            if layers:
                out, fdict = model.forward_with_features(**inputs)
                for l in layers:
                    if l not in fdict:
                        raise KeyError(f"Layer '{l}' not produced by model; available {list(fdict)}")
                    feats[l].append(fdict[l].float().cpu().numpy())
            else:
                out = model(**inputs)
        logits.append(out.float().cpu().numpy())
    result = {"logits": np.concatenate(logits).astype(np.float32)}
    for l in feats:
        result[f"feat/{l}"] = np.concatenate(feats[l]).astype(np.float32)
    return result
