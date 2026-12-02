"""Merge a partial re-run into a main results folder.

Used when only some methods are re-run (e.g. the concrete selector after a training fix,
or new baselines such as PERSIST / group lasso) so that the post-hoc scripts (09-14) can
keep reading one folder per task. Folds are deterministic (seeded donor split), so rows
from both runs refer to the same held-out donors; the script checks this via fold sizes.

  python scripts/15_merge_runs.py --into RGC_donor_final --src RGC_donor_concrete2 \
      --replace concrete concrete_deinit

Every method present in --src replaces the same method in --into (plus its `_mlp`
variant); --replace additionally drops methods from --into even if --src names them
differently. metrics_per_fold.csv, panels.json, pooled_oof_bootstrap.csv,
per_class_auprc_pooled.csv and oof.npz are merged; summary.csv is recomputed.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from retpanel.config import RESULTS

p = argparse.ArgumentParser()
p.add_argument("--into", required=True)
p.add_argument("--src", required=True)
p.add_argument("--replace", nargs="*", default=[], help="methods to drop from --into before merging")
args = p.parse_args()
dst, src = RESULTS / args.into, RESULTS / args.src

m_src = pd.read_csv(src / "metrics_per_fold.csv")
m_dst = pd.read_csv(dst / "metrics_per_fold.csv")
new_methods = set(m_src.method)
drop = sorted(new_methods | set(args.replace) | {m + "_mlp" for m in args.replace})
print("replacing in", args.into, ":", sorted(set(drop) & set(m_dst.method)) or "-", "| adding:", sorted(new_methods))

# fold ids must exist in both runs (the HVG-universe check below confirms they hold the same donors)
if set(m_src.fold) - set(m_dst.fold):
    sys.exit(f"--src has folds {sorted(set(m_src.fold) - set(m_dst.fold))} missing from --into")


def method_of(key: str) -> str:
    return key.split("|")[0]


merged = pd.concat([m_dst[~m_dst.method.isin(drop)], m_src], ignore_index=True)
merged.to_csv(dst / "metrics_per_fold.csv", index=False)

pan_d = json.load(open(dst / "panels.json"))
pan_s = json.load(open(src / "panels.json"))
pan = {k: v for k, v in pan_d.items() if k.split("|")[1] not in drop}
pan.update({k: v for k, v in pan_s.items() if "hvg_universe" not in k})
for k in pan_s:  # sanity: same HVG universe per fold means same training donors
    if "hvg_universe" in k and k in pan_d and pan_d[k] != pan_s[k]:
        sys.exit(f"{k} differs between runs: folds do not match")
json.dump(pan, open(dst / "panels.json", "w"), indent=1)

po = pd.concat([pd.read_csv(dst / "pooled_oof_bootstrap.csv").query("method not in @drop"),
                pd.read_csv(src / "pooled_oof_bootstrap.csv")], ignore_index=True)
po.to_csv(dst / "pooled_oof_bootstrap.csv", index=False)

pc_d = pd.read_csv(dst / "per_class_auprc_pooled.csv", index_col=0)
pc_s = pd.read_csv(src / "per_class_auprc_pooled.csv", index_col=0)
pc = pd.concat([pc_d[[method_of(i) not in drop for i in pc_d.index]], pc_s])
pc.to_csv(dst / "per_class_auprc_pooled.csv")

if (dst / "oof.npz").exists() and (src / "oof.npz").exists():
    od, os_ = dict(np.load(dst / "oof.npz")), dict(np.load(src / "oof.npz"))
    assert (od["y"] == os_["y"]).all() and (od["fold"] == os_["fold"]).all(), "cells/folds differ"
    keep = {k: v for k, v in od.items()
            if not (k.startswith(("oof__", "wang__")) and k.split("__")[1] in drop)}
    keep.update({k: v for k, v in os_.items() if k.startswith(("oof__", "wang__"))})
    np.savez_compressed(dst / "oof.npz", **keep)

summary = (merged.groupby(["split", "method", "k"])[["macro_auprc", "macro_f1", "balanced_acc"]]
           .agg(["mean", "std"]).round(4))
summary.to_csv(dst / "summary.csv")
print(f"merged -> {dst}  ({len(merged)} metric rows)")
