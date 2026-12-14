"""Figures for the audit report (matplotlib, PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from trustlens.calibration.metrics import reliability_curve  # noqa: E402
from trustlens.uncertainty.selective_prediction import risk_coverage  # noqa: E402

COLORS = ["#2a6f97", "#e07a5f", "#3d405b", "#81b29a", "#f2cc8f", "#9c6644", "#6d597a"]


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def reliability_diagram(conf_by_name: dict[str, tuple[np.ndarray, np.ndarray]], path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    for i, (name, (conf, correct)) in enumerate(conf_by_name.items()):
        _, acc, cf, cnt = reliability_curve(conf, correct.astype(float))
        m = cnt > 0
        ax.plot(cf[m], acc[m], marker="o", ms=3, c=COLORS[i % len(COLORS)], label=name)
    ax.set(xlabel="confidence", ylabel="accuracy", title=title, xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=7)
    return _save(fig, path)


def risk_coverage_plot(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    for i, (name, (correct, signal)) in enumerate(curves.items()):
        cov, risk = risk_coverage(correct, signal)
        ax.plot(cov, risk, c=COLORS[i % len(COLORS)], lw=1.4, label=name)
    ax.set(xlabel="coverage", ylabel="selective risk (error rate)", title=title)
    ax.legend(fontsize=7)
    return _save(fig, path)


def severity_curves(series: dict[str, tuple[list[float], list[float], list[float] | None]], path: Path,
                    title: str, ylabel: str) -> Path:
    """series: name -> (severities, mean values, sd values or None)."""
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    for i, (name, (x, y, sd)) in enumerate(series.items()):
        x, y = np.asarray(x, float), np.asarray(y, float)
        ax.plot(x, y, marker="o", ms=3, c=COLORS[i % len(COLORS)], label=name)
        if sd is not None:
            sd = np.asarray(sd, float)
            ax.fill_between(x, y - sd, y + sd, color=COLORS[i % len(COLORS)], alpha=0.15)
    ax.set(xlabel="shift severity", ylabel=ylabel, title=title)
    ax.legend(fontsize=7)
    return _save(fig, path)


def bar_with_errors(labels: list[str], means: list[float], sds: list[float], path: Path, title: str,
                    ylabel: str, ref_line: float | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(max(4.5, 0.42 * len(labels) + 1.5), 3.8))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=sds, color=COLORS[0], alpha=0.85, capsize=3)
    if ref_line is not None:
        ax.axhline(ref_line, ls="--", c="grey", lw=1)
    ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=7)
    ax.set(title=title, ylabel=ylabel)
    return _save(fig, path)


def deletion_curves(curves: dict[str, np.ndarray], path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    for i, (name, c) in enumerate(curves.items()):
        frac = np.linspace(0, 1, len(c))
        ax.plot(frac, c, c=COLORS[i % len(COLORS)], marker="o", ms=3, label=name)
    ax.set(xlabel="fraction of units removed", ylabel="target probability", title=title)
    ax.legend(fontsize=7)
    return _save(fig, path)


def image_attribution_grid(images: np.ndarray, unit_attr: np.ndarray, grid: tuple[int, int], path: Path,
                           titles: list[str]) -> Path:
    n = len(images)
    fig, axes = plt.subplots(2, n, figsize=(1.7 * n, 3.6))
    axes = np.atleast_2d(axes)
    for i in range(n):
        img = images[i].transpose(1, 2, 0)
        img = img / 255.0 if img.max() > 1 else img
        axes[0, i].imshow(np.clip(img, 0, 1))
        axes[0, i].set_title(titles[i], fontsize=6)
        axes[1, i].imshow(unit_attr[i].reshape(grid), cmap="RdBu_r")
        for a in axes[:, i]:
            a.axis("off")
    return _save(fig, path)
