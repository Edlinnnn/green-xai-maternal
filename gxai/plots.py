"""Consistent, journal-ready figure style (PNG 300 dpi + vector PDF)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .models import MODEL_NAMES  # noqa: E402

PALETTE = ["#2a6f97", "#e07a5f", "#3d9970", "#8d6cab", "#d4a017", "#5c6b73", "#c44536", "#1b998b", "#7f5539"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "font.family": "DejaVu Sans",
})


def color(model: str) -> str:
    keys = list(MODEL_NAMES)
    return PALETTE[keys.index(model) % len(PALETTE)] if model in keys else "#444444"


def label(model: str) -> str:
    return MODEL_NAMES.get(model, model)


def save(fig, folder, name: str) -> None:
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png", bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
