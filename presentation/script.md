# Final presentation script

| # | slide | speaker | time |
|---|---|---|---|
| 1 | Title | Luana | 0:15 |
| 2 | Spatial methods only measure the genes you pick in advance | Luana | 0:40 |
| 3 | Every method picks k genes, then the same classifier is scored | Luana | 0:35 |
| 4 | A concrete selector learns the panel, and an adversary hides the donor | Luana | 0:35 |
| 5 | In the atlas 25 genes are enough, but a new lab costs accuracy | Sky | 0:35 |
| 6 | A learned panel beats marker genes on every subtype task | Sky | 0:40 |
| 7 | A 50-gene panel hides most donor identity | Sky | 0:30 |
| 8 | Panel genes have open chromatin in their cell type | Sky | 0:25 |
| 9 | Marker genes are a strong default, and learning helps most for fine subtypes | Sky | 0:20 |
| | | | **4:55** |

---

**1. Title (Luana)**
Hi, I'm Luana, and this is Sky. Our project asks how few genes you need to tell retinal cell types apart, and whether a gene panel learned by a neural network does better than simply picking known marker genes.

**2. Spatial methods only measure the genes you pick in advance (Luana)**
Spatial transcriptomics methods such as MERFISH and Xenium show where each cell sits in a tissue, but they only measure a few dozen to a few hundred genes chosen in advance. That panel has to work on new samples.
So we ask: how small can a panel be and still identify retinal cell types in donors and labs it has never seen?
We train on the Human Retina Cell Atlas, 104 donors, and test on an independent dataset from another lab that also measured chromatin accessibility.

**3. Every method picks k genes, then the same classifier is scored (Luana)**
Every method follows the same recipe. A selector picks k of the 3,000 most variable genes, from 10 to 200. Then the same logistic regression classifies cells using only those genes, so differences come from the genes, not the classifier.
We compare five baselines: marker genes from differential expression, or DE; the most variable genes; random genes; group-lasso regression; and PERSIST, a published panel-design method.
We test on held-out donors, a held-out lab, and the new dataset.

**4. A concrete selector learns the panel, and an adversary hides the donor (Luana)**
Our learned method is a concrete selector. Each of its k slots holds a soft choice over all 3,000 genes, which we sharpen during training until each slot picks exactly one gene. Because the choice is differentiable, the genes are learned together with a small neural network that predicts cell type.
We can also add a donor classifier whose gradient is reversed, which pushes the selector away from genes that give away the donor.
Now Sky will show what we found.

**5. In the atlas 25 genes are enough, but a new lab costs accuracy (Sky)**
This shows error, one minus macro auPR, on a log scale, so lower is better. auPR is the area under the precision-recall curve, averaged over cell types.
Inside the atlas, 25 marker genes already reach 0.996 on new donors.
On the new lab's data, in panel a, everything gets worse: 0.967 with all 3,000 genes and about 0.945 with 50. Most of the loss is in rare microglia.
Picking genes by variance alone almost misses cones.

**6. A learned panel beats marker genes on every subtype task (Sky)**
Subtypes are where methods differ. Each number is the learned panel minus the marker panel, at 50 genes, tested with a bootstrap over donors.
*(click)* For bipolar subtypes, both are near perfect.
*(click)* For ganglion cells, the learned panel now wins. It lost in our interim report, but that was undertraining: this small task got only 480 training steps.
*(click)* The biggest gain is for amacrine cells, with 71 subtypes. Fifty genes is fewer than one marker per subtype, so genes that separate several subtypes at once pay off.

**7. A 50-gene panel hides most donor identity (Sky)**
Next, how much does each panel reveal about the donor? We trained a donor classifier on each frozen panel. Zero is chance, one is perfect.
All 3,000 genes identify donors easily. Any 50-gene panel removes most of that signal, and the learned panel carries about as much as the marker panel.
*(click)* The donor adversary lowers it further, but also lowers accuracy on the new dataset.

**8. Panel genes have open chromatin in their cell type (Sky)**
Finally, chromatin. We asked whether each panel gene's promoter is more open in its target cell type, using ATAC-seq from the Wang data.
Every panel beats random genes matched for expression.
*(click)* Learned and marker panels score about the same, so the learned genes are biologically plausible.

**9. Marker genes are a strong default, and learning helps most for fine subtypes (Sky)**
To sum up: about 25 marker genes identify major retinal classes in new donors, but a new lab is harder. A learned panel beats marker genes on every subtype task, most with many subtypes. And small panels carry little donor signal while picking genes with cell-type-specific open chromatin.
Thanks for watching.

---

## Recording notes

- Say every acronym in full the first time (auPR, DE, ATAC-seq). The script already does.
- Slides 6, 7 and 8 reveal one element per click, where the script says *(click)*. Point at panel a on slide 5.
- Rehearse with a timer. If you run long, cut the variance sentence on slide 5 first, then the 480-steps sentence on slide 6.
- Zoom works for recording, and faces are optional. Record each speaker's slides separately if that is easier, then join the clips.
