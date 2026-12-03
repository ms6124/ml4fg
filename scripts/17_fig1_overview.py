"""Figure 1: overview cartoon of the study (data -> panel selection -> evaluation).

Pure drawing, reads no results. Writes figures/fig1_overview.{pdf,png}, sized for the full
text width of the report (6.5 in).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from retpanel import plotting as P
from retpanel.config import FIGURES

P.setup()
plt.rcParams["axes.grid"] = False
BLUE, ORANGE, GREEN, YELLOW, PINK, DKGREEN, PURPLE, RED = P.SERIES
INK, INK2, LINE = P.TEXT, P.TEXT2, P.MUTED
SEL = YELLOW  # the concrete selector / selected genes, as in the benchmark figure

W, H = 100, 40
fig = plt.figure(figsize=(6.5, 2.75))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, text="", fc="white", ec=LINE, lw=0.8, fs=6.2, color=INK, weight="normal",
        ls="-", r=0.8, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        tx = x + w / 2 if ha == "center" else x + 0.8
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color,
                weight=weight, linespacing=1.15)


def arrow(x0, y0, x1, y1, color=INK2, lw=0.9, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6,
                                 color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))


def matrix(x, y, w, h, nr, nc, rng, hi_cols=(), hi_color=SEL, dim_rest=False):
    """Cells x genes heat-map cartoon; hi_cols are drawn as selected genes."""
    cw, ch = w / nc, h / nr
    vals = rng.gamma(0.6, 1.0, size=(nr, nc))
    vals = vals / vals.max()
    for i in range(nr):
        for j in range(nc):
            hi = j in hi_cols
            if dim_rest and not hi:
                fc = (0.93, 0.93, 0.92)
            else:
                base = np.array(mpl_rgb(hi_color if hi else BLUE))
                lo = 0.45 if hi else 0.15
                fc = 1 - (1 - base) * (lo + (1 - lo) * vals[i, j])
            ax.add_patch(Rectangle((x + j * cw, y + h - (i + 1) * ch), cw, ch, fc=fc, ec="white", lw=0.25))
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=LINE, lw=0.6))


def mpl_rgb(c):
    import matplotlib.colors as mc
    return mc.to_rgb(c)


def title(x, letter, text):
    ax.text(x, H - 1.6, letter, fontsize=8.5, weight="bold", va="center")
    ax.text(x + 2.4, H - 1.6, text, fontsize=7.5, weight="bold", va="center")


rng = np.random.default_rng(3)

# ------------------------------------------------------------------ a. data and tasks
title(0.8, "a", "Atlas data and tasks")
matrix(1.5, 19.5, 16, 14.5, 12, 16, rng)
ax.text(9.5, 35.2, "genes (3,000 HVGs)", ha="center", fontsize=5.6, color=INK2)
ax.text(0.6, 26.75, "cells", ha="center", va="center", rotation=90, fontsize=5.6, color=INK2)
# donor strip: colour = donor fold
fold_cols = [BLUE, ORANGE, GREEN, PINK, PURPLE]
for i in range(12):
    ax.add_patch(Rectangle((18, 34 - (i + 1) * 14.5 / 12), 1.1, 14.5 / 12,
                           fc=fold_cols[(i * 7) % 5], ec="white", lw=0.25))
ax.text(18.55, 35.2, "donor", ha="center", fontsize=5.6, color=INK2)
ax.text(20.3, 26.75, "HRCA snRNA-seq\n104 donors,\n2 labs", fontsize=5.8, va="center", color=INK)

tasks = [("major classes", "9"), ("bipolar (BC) subtypes", "14"),
         ("RGC subtypes", "10"), ("amacrine (AC) subtypes", "71")]
ax.text(1.5, 17.0, "Four classification tasks", fontsize=6.2, weight="bold", va="center")
for i, (t, n) in enumerate(tasks):
    yy = 13.6 - i * 3.5
    box(1.5, yy - 1.4, 26, 2.8, "", fc="white")
    ax.text(2.4, yy, t, fontsize=6, va="center")
    ax.text(26.6, yy, f"{n} classes", fontsize=6, va="center", ha="right", color=INK2)

# ------------------------------------------------------------------ b. choosing k genes
X0 = 33.5
title(X0, "b", "Choose k genes (k = 10–200)")
# concrete selector
box(X0, 15.2, 33.5, 20.2, "", fc="#fdf6e6", ec=SEL, lw=1.0)
ax.text(X0 + 1, 33.9, "Concrete selector (learned)", fontsize=6.4, weight="bold", va="center")
# selection matrix k x genes, one hot-ish rows
sx, sy, sw, sh = X0 + 1.2, 22.0, 9.5, 9.6
nr, nc = 6, 12
for i in range(nr):
    pick = (i * 5 + 2) % nc
    for j in range(nc):
        a = 0.95 if j == pick else rng.uniform(0.0, 0.12)
        fc = 1 - (1 - np.array(mpl_rgb(SEL))) * a
        ax.add_patch(Rectangle((sx + j * sw / nc, sy + sh - (i + 1) * sh / nr), sw / nc, sh / nr,
                               fc=fc, ec="white", lw=0.3))
ax.add_patch(Rectangle((sx, sy), sw, sh, fc="none", ec=LINE, lw=0.6))
ax.text(sx + sw / 2, sy - 1.1, "k rows over 3,000 genes", ha="center", fontsize=5.3, color=INK2)
ax.text(sx + sw / 2, sy - 2.9, "Gumbel-softmax, T: 2 → 0.01", ha="center", fontsize=5.3, color=INK2)
arrow(sx + sw + 0.4, sy + sh / 2, X0 + 13.6, sy + sh / 2)
box(X0 + 13.8, 24.2, 8, 5.2, "MLP\nclassifier", fc="white", fs=5.9)
arrow(X0 + 22.0, 26.8, X0 + 23.6, 26.8)
box(X0 + 23.8, 24.2, 8.7, 5.2, "class-\nbalanced CE", fc="white", fs=5.6)
box(X0 + 13.8, 16.4, 18.7, 4.4, "optional donor adversary\n(gradient reversal, weight λ)",
    fc="white", ls=(0, (2, 1.5)), fs=5.3, color=INK2)
arrow(X0 + 18, 24.1, X0 + 18, 20.9, ls=(0, (2, 1.5)), color=INK2, lw=0.7)

# baselines
ax.text(X0, 12.6, "Baselines, same k", fontsize=6.2, weight="bold", va="center")
base = [("Wilcoxon DE", BLUE), ("top-variance (HVG)", ORANGE), ("random", GREEN),
        ("group-lasso LR", PINK), ("PERSIST", DKGREEN)]
pos = [(X0, 8.6, 11.2), (X0 + 11.8, 8.6, 13.2), (X0 + 25.6, 8.6, 7.9),
       (X0, 4.6, 11.2), (X0 + 11.8, 4.6, 8.6)]
for (t, c), (bx, by, bw) in zip(base, pos):
    box(bx, by, bw, 3.0, t, fc="white", ec=c, lw=1.0, fs=5.6)
ax.text(X0 + 21.2, 6.1, "→ k genes each", fontsize=5.6, va="center", color=INK2)

# ------------------------------------------------------------------ c. evaluation
X1 = 72.0
title(X1, "c", "Score each panel the same way")
matrix(X1, 27.6, 9.5, 6.6, 6, 12, rng, hi_cols=(1, 4, 7, 10), dim_rest=True)
ax.text(X1 + 4.75, 26.4, "k-gene panel", ha="center", fontsize=5.4, color=INK2)
arrow(X1 + 10.0, 30.9, X1 + 12.0, 30.9)
box(X1 + 12.2, 28.2, 15.3, 5.4, "L2 logistic regression\non the k genes only", fc="white", fs=5.6)
arrow(X1 + 19.85, 28.0, X1 + 19.85, 25.6)

tests = ["held-out donors (5 donor-grouped folds)", "held-out lab (train Baylor, test Harvard)",
         "Wang 2022: external atlas, no retraining"]
for i, t in enumerate(tests):
    box(X1, 21.6 - i * 3.6, 27.5, 3.0, t, fc="white", fs=5.5, ha="left")
ax.text(X1 + 13.75, 11.9, "macro auPR, F1, donor-bootstrap 95% CIs", ha="center", fontsize=5.6,
        color=INK)

ax.text(X1, 8.9, "Do the genes make biological sense?", fontsize=6.2, weight="bold", va="center")
checks = [("promoter ATAC\naccessibility", 0, 8.8), ("known-marker\nprecision", 9.3, 8.8),
          ("Azimuth label\nmap", 18.6, 8.9)]
for t, dx, bw in checks:
    box(X1 + dx, 2.9, bw, 4.6, t, fc="white", fs=5.4)

# ------------------------------------------------------------------ flow arrows between panels
arrow(28.6, 26.8, X0 - 0.4, 26.8, color=INK, lw=1.1)
arrow(X0 + 33.9, 26.8, X1 - 0.6, 30.9, color=INK, lw=1.1)
arrow(X0 + 30.5, 7.6, X1 - 0.6, 29.0, color=INK2, lw=0.8, rad=0.25)

FIGURES.mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(FIGURES / f"fig1_overview.{ext}", bbox_inches="tight", pad_inches=0.03)
print("wrote", FIGURES / "fig1_overview.pdf")
