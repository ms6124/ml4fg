"""PERSIST (Covert et al. 2023) as a gene-panel baseline, wrapped for our donor folds.

We follow the authors' supervised example (notebooks/01_persist_supervised.ipynb):
binarised expression (detected / not) as input, cross-entropy on cell-type labels,
`eliminate(target=500)` to narrow the candidates, then `select(num_genes=k)` per panel size.
Deviations (CPU run time, small tasks): elimination accepts 275-725 candidates (tol 0.45); training cells are subsampled (stratified by class),
the minibatch is 512 instead of 64, and PERSIST's validation set (used for its early
stopping and learning-rate schedule) is a donor-grouped 10% of the *training* donors.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.model_selection import GroupShuffleSplit


def _stratified_subsample(idx: np.ndarray, y: np.ndarray, n_max: int, rng) -> np.ndarray:
    if len(idx) <= n_max:
        return idx
    keep = []
    for c in np.unique(y[idx]):
        ci = idx[y[idx] == c]
        m = max(min(len(ci), 50), int(round(n_max * len(ci) / len(idx))))
        keep.append(rng.choice(ci, min(m, len(ci)), replace=False))
    return np.sort(np.concatenate(keep))


def persist_panels(X_log, y: np.ndarray, donors: np.ndarray, ks: list[int], eliminate_target: int = 500,
                   max_train: int = 40_000, max_val: int = 10_000, mbsize: int = 512,
                   max_nepochs: int = 250, seed: int = 0) -> dict[int, np.ndarray]:
    """Return {k: column indices into X_log} selected by PERSIST on these training cells.

    X_log: training cells x HVG universe, log-normalised (sparse or dense). Only whether a
    gene is detected (> 0) is used, as in the PERSIST paper.
    """
    import persist.models as pmodels
    from persist import PERSIST, ExpressionDataset  # optional dependency, see requirements.txt
    from torch.utils.data import DataLoader

    # PERSIST hard-codes DataLoader(num_workers=4). On macOS workers are spawned, which
    # re-imports the calling script (re-running our benchmark); the data is in memory
    # anyway, so load in the main process.
    def _loader(*a, **kw):
        kw["num_workers"] = 0
        kw.pop("worker_init_fn", None)
        return DataLoader(*a, **kw)
    pmodels.DataLoader = _loader

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
    tr, va = next(gss.split(np.zeros(len(y)), y, donors))
    tr = _stratified_subsample(tr, y, max_train, rng)
    va = _stratified_subsample(va, y, max_val, rng)

    # PERSIST infers the number of classes from the labels, so codes must be 0..C-1
    present = np.unique(y[tr])
    code = {c: i for i, c in enumerate(present)}
    va = va[np.isin(y[va], present)]
    ytr = np.array([code[c] for c in y[tr]])
    yva = np.array([code[c] for c in y[va]])

    def binarize(rows):
        Xs = X_log[rows]
        Xs = Xs.toarray() if sp.issparse(Xs) else np.asarray(Xs)
        return (Xs > 0).astype(np.float32)

    train_ds = ExpressionDataset(binarize(tr), ytr)
    val_ds = ExpressionDataset(binarize(va), yva)
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    selector = PERSIST(train_ds, val_ds, loss_fn=torch.nn.CrossEntropyLoss(), device=dev)
    target = min(eliminate_target, X_log.shape[1] // 2)
    # Elimination only narrows the candidate pool before select(); on small tasks (RGC,
    # ~13k cells) its lambda search oscillated between ~300 and ~800 genes and never hit the
    # default 400-600 band, so accept 275-725 (tol 0.45, the maximum PERSIST allows).
    selector.eliminate(target=target, mbsize=mbsize, max_nepochs=max_nepochs, tol=0.45,
                       max_trials=20, bar=False)
    out = {}
    for k in ks:
        if k >= len(selector.get_genes()):
            # elimination kept fewer candidates than k: use all of them (logged)
            print(f"    PERSIST: only {len(selector.get_genes())} candidates left for k={k}", flush=True)
        inds, _ = selector.select(num_genes=min(k, len(selector.get_genes())), mbsize=mbsize,
                                  max_nepochs=max_nepochs, bar=False)
        out[k] = np.asarray(inds, dtype=int)
    return out
