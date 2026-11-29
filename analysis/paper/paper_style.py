"""The agreed figure style for the paper (memory: paper-plot-style, 2026-11-26).

Sober scientific look: serif (Times-like STIX), grayscale plus one accent colour, thin axes, no titles inside
figures (captions carry them), vector PDF at journal column widths.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = 3.5      # single column width, inches
FULL = 7.16    # full text width, inches

INK = "#000000"
DARK = "#404040"
MID = "#808080"
LIGHT = "#bfbfbf"
FAINT = "#e6e6e6"
ACCENT = "#1f5fa8"   # the one accent colour (muted blue)

OUT = Path(__file__).resolve().parent / "output" / "figures"


def apply() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.color": INK,
        "ytick.color": INK,
        "lines.linewidth": 1.0,
        "patch.linewidth": 0.5,
        "grid.color": FAINT,
        "grid.linewidth": 0.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
