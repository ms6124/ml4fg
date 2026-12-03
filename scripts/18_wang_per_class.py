"""Per-class results on the external Wang 2022 test set (major task).

Macro auPR hides which classes suffer under the shift to Wang nuclei (about half the depth
of HRCA). This reads the per-class auPR already stored in metrics_per_fold.csv (one value
per fold model x seed, each scored on all Wang cells) and reports, per class:
  * Wang auPR for every method and k (mean over fold models and seeds)
  * the drop from held-out HRCA donors to Wang for the same method, k and class
  * the number of Wang cells in the class (rare classes have noisier auPR)

  python scripts/18_wang_per_class.py [--run major_donor_final] [--ks 10 25 50]

Outputs: results/<run>/wang_per_class.csv, figures/final_wang_per_class.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retpanel import plotting as P
from retpanel.config import FIGURES, RESULTS

p = argparse.ArgumentParser()
p.add_argument("--run", default="major_donor_final")
p.add_argument("--ks", type=int, nargs="+", default=[10, 25, 50])
args = p.parse_args()
d = RESULTS / args.run

m = pd.read_csv(d / "metrics_per_fold.csv")
m = m[~m.method.str.endswith("_mlp")]
cls_cols = [c for c in m.columns if c.startswith("auprc[")]
classes = [c[6:-1] for c in cls_cols]

long = m.melt(id_vars=["method", "k", "fold", "split", "seed"], value_vars=cls_cols,
              var_name="cls", value_name="auprc")
long["cls"] = long.cls.str[6:-1]
mean = long.groupby(["split", "method", "k", "cls"]).auprc.agg(["mean", "std"]).reset_index()
wang = mean[mean.split == "wang2022"].drop(columns="split")
held = mean[mean.split == "heldout_donors"].drop(columns=["split", "std"]).rename(columns={"mean": "heldout"})
out = wang.merge(held, on=["method", "k", "cls"], how="left")
out["drop"] = out.heldout - out["mean"]

z = np.load(d / "oof.npz", allow_pickle=True)
n_wang = pd.Series(np.bincount(z["wang_y"], minlength=len(z["wang_classes"])),
                   index=[str(c) for c in z["wang_classes"]])
out["n_wang_cells"] = out.cls.map(n_wang).astype(int)
out = out.rename(columns={"mean": "wang_auprc", "std": "wang_sd"}).round(4)
out.sort_values(["k", "method", "n_wang_cells"], ascending=[True, True, False]).to_csv(
    d / "wang_per_class.csv", index=False)

order = n_wang.sort_values(ascending=False).index.tolist()  # classes by Wang abundance
methods = [x for x in ["concrete", "de", "grouplasso", "persist", "hvg", "random"] if x in set(out.method)]
label = {"concrete": "concrete", "de": "Wilcoxon DE", "grouplasso": "group-lasso LR",
         "persist": "PERSIST", "hvg": "HVG", "random": "random"}
full = out[out.method == "full_lr"].set_index("cls")

print(f"Wang cells per class: {n_wang[order].to_dict()}")
print(f"full LR (3,000 genes) Wang auPR: {full.wang_auprc[order].round(3).to_dict()}")
for k in args.ks:
    t = out[out.k == k].pivot(index="method", columns="cls", values="wang_auprc").reindex(methods)[order]
    print(f"\nk={k}: Wang auPR per class (columns ordered by Wang cell count)")
    print(t.round(3).to_string())

# ------------------------------------------------------------------ figure: heat maps per k
def fmt(v):
    s = f"{v:.2f}"
    return "1.0" if s == "1.00" else s[1:]


P.setup()
plt.rcParams["axes.grid"] = False
fig, axes = plt.subplots(1, len(args.ks) + 1, figsize=(2.15 * (len(args.ks) + 1), 2.6),
                         gridspec_kw={"width_ratios": [1] * len(args.ks) + [0.28]})
cmap = plt.get_cmap("viridis")
for ax, k in zip(axes, args.ks):
    t = out[out.k == k].pivot(index="method", columns="cls", values="wang_auprc").reindex(methods)[order]
    im = ax.imshow(t.values.T, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    for i in range(t.shape[1]):
        for j in range(t.shape[0]):
            v = t.values[j, i]
            if np.isfinite(v):
                ax.text(j, i, fmt(v), ha="center", va="center",
                        fontsize=5.2, color="white" if v < 0.6 else "black")
    ax.set_xticks(range(len(methods)), [label[x] for x in methods], rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(len(order)), [f"{c} ({n_wang[c]:,})" for c in order] if k == args.ks[0] else [],
                  fontsize=6)
    ax.set_title(f"k = {k}", fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
# reference column: full LR on all 3,000 genes
ax = axes[-1]
ax.imshow(full.wang_auprc[order].values[:, None], vmin=0, vmax=1, cmap=cmap, aspect="auto")
for i, c in enumerate(order):
    v = full.wang_auprc[c]
    ax.text(0, i, fmt(v), ha="center", va="center", fontsize=5.2,
            color="white" if v < 0.6 else "black")
ax.set_xticks([0], ["full LR\n3,000"], fontsize=6)
ax.set_yticks([])
ax.set_title("ref.", fontsize=8)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.suptitle("Per-class auPR on Wang 2022 (classes by Wang cell count)", fontsize=8.5, y=1.02)
FIGURES.mkdir(exist_ok=True)
fig.savefig(FIGURES / "final_wang_per_class.png")
print("\nwrote", d / "wang_per_class.csv", "and", FIGURES / "final_wang_per_class.png")
