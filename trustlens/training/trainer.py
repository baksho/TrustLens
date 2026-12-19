"""Checkpointed, step-resumable training loop for in-memory tensor datasets.

Resume guarantees
-----------------
The data order of epoch e is ``randperm(n, seed=f(run_seed, e))``; the
augmentation and dropout randomness of global step t are seeded with
``f(run_seed, t)``. A checkpoint stores model, optimizer, scheduler, AMP
scaler, epoch, step-within-epoch and history. After a disconnect, training
continues at the next step with exactly the same batches, augmentations and
dropout masks it would have had. On CPU the result is bit-identical to an
uninterrupted run (tested); on GPU it is identical up to cuDNN
non-determinism unless ``deterministic: true`` is set.

Checkpoints are written atomically every ``ckpt_every_minutes`` and at the end
of every epoch. ``max_steps_this_session`` lets a notebook stop cleanly
before a Colab time limit.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from trustlens.data.base import Split
from trustlens.utils.checkpointing import atomic_torch_save, load_torch
from trustlens.utils.seeding import derive_seed, torch_generator


@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 128
    optimizer: str = "adamw"          # "sgd" | "adamw"
    lr: float = 1e-3
    weight_decay: float = 0.0
    momentum: float = 0.9
    nesterov: bool = True
    scheduler: str = "cosine"         # "cosine" | "onecycle" | "constant"
    warmup_frac: float = 0.0
    amp: bool = False                 # fp16 autocast on CUDA
    grad_clip: float | None = None
    label_smoothing: float = 0.0
    ckpt_every_minutes: float = 5.0
    eval_batch_size: int = 512
    deterministic: bool = False
    max_steps_this_session: int | None = None
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        extra = {k: v for k, v in d.items() if k not in cls.__dataclass_fields__}
        return cls(**known, extra=extra)


def _state_dict_for_ckpt(model: nn.Module) -> dict:
    return model.trainable_state_dict() if hasattr(model, "trainable_state_dict") else model.state_dict()


def _load_model_state(model: nn.Module, state: dict) -> None:
    strict = not hasattr(model, "trainable_state_dict")
    missing, unexpected = model.load_state_dict(state, strict=strict)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected[:5]}")


def _make_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, nesterov=cfg.nesterov,
                               weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(f"Unknown optimizer {cfg.optimizer}")


def _make_scheduler(opt, cfg: TrainConfig, total_steps: int):
    warm = int(cfg.warmup_frac * total_steps)

    def factor(step: int) -> float:
        if cfg.scheduler == "constant":
            return 1.0
        if step < warm:
            return (step + 1) / max(1, warm)
        progress = (step - warm) / max(1, total_steps - warm)
        if cfg.scheduler in ("cosine", "onecycle"):
            return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        raise ValueError(f"Unknown scheduler {cfg.scheduler}")
    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def _batch(split: Split, idx: torch.Tensor, device) -> tuple[dict, torch.Tensor]:
    inputs = {k: v[idx.to(v.device)].to(device, non_blocking=True) for k, v in split.inputs.items()}
    return inputs, split.y[idx.to(split.y.device)].to(device, non_blocking=True)


@torch.no_grad()
def evaluate_loss_acc(model: nn.Module, split: Split, device, batch_size: int = 512,
                      amp: bool = False) -> dict[str, float]:
    model.eval()
    total, correct, loss = 0, 0, 0.0
    for start in range(0, len(split), batch_size):
        idx = torch.arange(start, min(start + batch_size, len(split)))
        inputs, y = _batch(split, idx, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(**inputs)
        logits = logits.float()
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return {"loss": loss / total, "acc": correct / total}


def train_model(model: nn.Module, train: Split, val: Split | None, cfg: TrainConfig,
                ckpt_dir: str | Path, run_seed: int, device: torch.device,
                augment: Callable[[torch.Tensor, torch.Generator], torch.Tensor] | None = None,
                augment_key: str = "x", log: Callable[[str], None] = print) -> dict:
    """Train (or resume) a model. Returns the history dict.

    Files in ``ckpt_dir``: ``train_state.pt`` (resumable state) and
    ``final_model.pt`` (weights only, written when training completes).
    """
    ckpt_dir = Path(ckpt_dir)
    state_path, final_path = ckpt_dir / "train_state.pt", ckpt_dir / "final_model.pt"
    model.to(device)
    n = len(train)
    steps_per_epoch = math.ceil(n / cfg.batch_size)
    total_steps = steps_per_epoch * cfg.epochs
    opt = _make_optimizer(model, cfg)
    sched = _make_scheduler(opt, cfg, total_steps)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    epoch, step_in_epoch, history = 0, 0, {"epochs": [], "completed": False}

    if final_path.exists() and state_path.exists():
        st = load_torch(state_path, map_location=device)
        if st.get("history", {}).get("completed"):
            _load_model_state(model, load_torch(final_path, map_location=device))
            log(f"[train] already complete: {final_path}")
            return st["history"]
    if state_path.exists():
        st = load_torch(state_path, map_location=device)
        _load_model_state(model, st["model"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        if use_amp and st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        epoch, step_in_epoch, history = st["epoch"], st["step_in_epoch"], st["history"]
        log(f"[train] resumed at epoch {epoch}, step {step_in_epoch}/{steps_per_epoch}")

    def save_state(ep: int, step: int) -> None:
        atomic_torch_save({"model": _state_dict_for_ckpt(model), "optimizer": opt.state_dict(),
                           "scheduler": sched.state_dict(), "scaler": scaler.state_dict() if use_amp else None,
                           "epoch": ep, "step_in_epoch": step, "history": history,
                           "run_seed": run_seed, "train_config": cfg.__dict__}, state_path)

    if cfg.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    last_save, steps_done_session = time.time(), 0
    while epoch < cfg.epochs:
        model.train()
        perm = torch.randperm(n, generator=torch_generator(derive_seed(run_seed, "perm", epoch)))
        t0, run_loss, run_n = time.time(), 0.0, 0
        for step in range(step_in_epoch, steps_per_epoch):
            global_step = epoch * steps_per_epoch + step
            idx = perm[step * cfg.batch_size:(step + 1) * cfg.batch_size]
            inputs, y = _batch(train, idx, device)
            if augment is not None:
                gen = torch_generator(derive_seed(run_seed, "aug", global_step), device=device)
                inputs[augment_key] = augment(inputs[augment_key], gen)
            torch.manual_seed(derive_seed(run_seed, "dropout", global_step))
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**inputs)
                loss = F.cross_entropy(logits.float(), y, label_smoothing=cfg.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(y)
            run_n += len(y)
            steps_done_session += 1
            if time.time() - last_save > cfg.ckpt_every_minutes * 60:
                save_state(epoch, step + 1)
                last_save = time.time()
                log(f"[train] checkpoint at epoch {epoch} step {step + 1}/{steps_per_epoch}")
            if cfg.max_steps_this_session and steps_done_session >= cfg.max_steps_this_session:
                save_state(epoch, step + 1)
                log(f"[train] stopping early this session after {steps_done_session} steps (state saved)")
                return history
        record = {"epoch": epoch, "train_loss": run_loss / max(1, run_n), "seconds": time.time() - t0}
        if val is not None:
            record.update({f"val_{k}": v for k, v in
                           evaluate_loss_acc(model, val, device, cfg.eval_batch_size, use_amp).items()})
        history["epochs"].append(record)
        log("[train] " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()))
        epoch, step_in_epoch = epoch + 1, 0
        save_state(epoch, 0)
        last_save = time.time()

    history["completed"] = True
    atomic_torch_save(_state_dict_for_ckpt(model), final_path)
    save_state(epoch, 0)
    log(f"[train] complete: {final_path}")
    return history


def load_trained(model: nn.Module, ckpt_dir: str | Path, device) -> nn.Module:
    final_path = Path(ckpt_dir) / "final_model.pt"
    if not final_path.exists():
        raise FileNotFoundError(f"No finished model at {final_path}; run the training notebook first.")
    _load_model_state(model, load_torch(final_path, map_location=device))
    return model.to(device).eval()


def is_trained(ckpt_dir: str | Path) -> bool:
    return (Path(ckpt_dir) / "final_model.pt").exists()
