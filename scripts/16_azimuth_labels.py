"""Can Pan-human Azimuth's labels stand in for ours? A label-compatibility check.

Pan-human Azimuth (Sarkar et al. 2026) annotates cells from any tissue with a fixed label
hierarchy. We do not run the model; we map each of our classes to the finest Azimuth label
that covers it, using the label tables shipped with `panhumanpy` 1.0.0 (copied into
resources/panhuman_azimuth_v1/). This tells us which of our tasks a pretrained annotator
could even attempt.

Bipolar subtypes are grouped by polarity (ON-cone / OFF-cone / rod) from the literature
(Tsukamoto & Omi 2016; Yan et al. 2020). Azimuth also has a "PCP4L1+ bipolar cell" label with
no named counterpart, so we report PCP4L1 detection per BC subtype in our data.

Second check: what fraction of each consensus panel lies in Azimuth's 5,055-gene input panel,
i.e. whether the genes we select are ones a general-purpose atlas model also relies on.

Outputs (results/):
  azimuth_label_map.csv       task, our_class, azimuth_label, azimuth_path, CL term, match
  azimuth_resolution.csv      per task: our classes, Azimuth labels they map onto, one-to-one
  azimuth_pcp4l1_bc.csv       PCP4L1 (and GRM6 / GRIK1) detection and mean expression (X units) per BC subtype
  azimuth_panel_overlap.csv   share of consensus-panel genes inside Azimuth's input panel
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from retpanel.config import RESULTS

ROOT = Path(__file__).resolve().parents[1]
AZ = ROOT / "resources" / "panhuman_azimuth_v1"

# ---------------------------------------------------------------- our class -> Azimuth label
MAJOR = {
    "Rod": "Rod cell", "Cone": "Cone cell", "BC": "Bipolar cell", "HC": "Horizontal cell",
    "AC": "Amacrine cell", "RGC": "Ganglion cell", "MG": "Muller glia",
    "Microglia": "Microglia",
    # Azimuth's only astrocyte sits under "Glial cell of brain" (CL: astrocyte of brain)
    "Astro": "Astrocyte",
}
BC_OFF = ["DB1", "DB2", "DB3a", "DB3b", "FMB", "OFFx"]
BC_ON = ["DB4a", "DB4b", "DB5", "DB6", "IMB", "BB", "GB"]
BC = {f"BC:{s}": "Cone-OFF-bipolar cell" for s in BC_OFF}
BC.update({f"BC:{s}": "Cone-ON-bipolar cell" for s in BC_ON})
BC["BC:RB"] = "Rod-bipolar cell"
NOTES = {"Astro": "Azimuth astrocyte is a brain astrocyte (narrow match)",
         "BC:GB": "giant bipolar; treated as ON (axon terminal in ON sublamina)",
         "BC:OFFx": "OFFx: human-specific OFF type (Yan et al. 2020)"}


def classes_of(task):
    z = np.load(RESULTS / f"{task}_donor_final" / "oof.npz", allow_pickle=True)
    return [str(c) for c in z["classes"]]


onto = pd.read_csv(AZ / "cell_ontology_map.csv").drop_duplicates("Annotation_Label").set_index("Annotation_Label")
paths = pd.read_csv(AZ / "panhuman_annotate_fine.csv")
leaf_path = {p.split("|")[-1]: p for p in paths.Orig_Label}  # label -> full hierarchy path
for p in list(leaf_path.values()):  # internal nodes too (e.g. "Bipolar cell")
    parts = p.split("|")
    for i in range(1, len(parts)):
        leaf_path.setdefault(parts[i - 1], "|".join(parts[:i]))

rows = []
for task in ["major", "BC", "RGC", "AC"]:
    for c in classes_of(task):
        if task == "major":
            lab = MAJOR[c]
        elif task == "BC":
            lab = BC[c]
        else:
            lab = MAJOR[task]  # no RGC or amacrine subtypes in Azimuth
        assert lab in onto.index, lab
        rows.append({"task": task, "our_class": c, "azimuth_label": lab,
                     "azimuth_path": leaf_path.get(lab, lab),
                     "cl_label": onto.loc[lab, "CL_Label"], "cl_id": onto.loc[lab, "CL_ID"],
                     "cl_match": onto.loc[lab, "CL_Match"], "note": NOTES.get(c, NOTES.get(c.split(":")[0], ""))})
lm = pd.DataFrame(rows)
lm.to_csv(RESULTS / "azimuth_label_map.csv", index=False)

res = (lm.groupby("task", sort=False)
         .apply(lambda g: pd.Series({
             "our_classes": len(g),
             "azimuth_labels": g.azimuth_label.nunique(),
             "one_to_one": int((g.groupby("azimuth_label").our_class.transform("size") == 1).sum()),
             "labels_used": "; ".join(sorted(g.azimuth_label.unique()))}), include_groups=False)
         .reset_index())
res.to_csv(RESULTS / "azimuth_resolution.csv", index=False)
print(res.drop(columns="labels_used").to_string(index=False))

retinal = sorted(p.split("|")[-1] for p in paths.Orig_Label if "Neuron of retina" in p)
unused = sorted(set(retinal) - set(lm.azimuth_label) - {"Neuron of retina"})
print("Azimuth retinal labels with no counterpart among our classes:", unused or "-")

# ---------------------------------------------------------------- PCP4L1 per BC subtype
from retpanel.analysis import load_task  # noqa: E402  (heavy import, only needed here)

h, label_col, classes, _ = load_task("BC")
sym = h.var["feature_name"].astype(str).values
pc = []
for g in ["PCP4L1", "GRM6", "GRIK1"]:  # PCP4L1 + ON (GRM6) / OFF (GRIK1) markers as a check
    j = np.where(sym == g)[0]
    if len(j) == 0:
        continue
    x = h.X[:, j[0]]
    x = np.asarray(x.todense()).ravel() if hasattr(x, "todense") else np.asarray(x).ravel()
    df = pd.DataFrame({"subtype": h.obs[label_col].astype(str).values, "x": x})
    s = df.groupby("subtype").x.agg(detected=lambda v: (v > 0).mean(), mean_expr="mean")
    s["gene"] = g
    pc.append(s.reset_index())
pc = pd.concat(pc).pivot(index="subtype", columns="gene", values=["detected", "mean_expr"]).round(3)
pc.columns = [f"{g}_{m}" for m, g in pc.columns]
pc["azimuth_label"] = pc.index.map(BC)
pc.sort_values("PCP4L1_detected", ascending=False).to_csv(RESULTS / "azimuth_pcp4l1_bc.csv")
print("\nBC subtypes by PCP4L1 detection (with ON / OFF marker check):")
print(pc.sort_values("PCP4L1_detected", ascending=False).to_string())

# ---------------------------------------------------------------- panel genes in Azimuth's input
feat = set(pd.read_csv(AZ / "inference_feature_panel.txt", header=None)[0].astype(str))
ov = []
for task in ["major", "BC", "RGC", "AC"]:
    f = RESULTS / f"{task}_donor_final" / "consensus_panels.csv"
    if not f.exists():
        continue
    cp = pd.read_csv(f)
    for (m, k), g in cp.groupby(["method", "k"]):
        ov.append({"task": task, "method": m, "k": k, "n_genes": len(g),
                   "in_azimuth_input": int(g.gene.isin(feat).sum()),
                   "frac": round(g.gene.isin(feat).mean(), 3)})
ov = pd.DataFrame(ov)
ov.to_csv(RESULTS / "azimuth_panel_overlap.csv", index=False)
print("\nShare of consensus-panel genes in Azimuth's 5,055-gene input panel:")
print(ov.pivot_table(index=["task", "k"], columns="method", values="frac").to_string())
print("\nwrote results/azimuth_{label_map,resolution,pcp4l1_bc,panel_overlap}.csv")
