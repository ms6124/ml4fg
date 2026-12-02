"""Group-lasso multinomial logistic regression as a gene-panel selector.

Each gene's weights across all classes form one group, penalised by its L2 norm
(lambda * sum_g ||W_g||_2), so the penalty switches whole genes on or off. We solve it by
accelerated proximal gradient (FISTA) with group soft-thresholding, along a decreasing
lambda path with warm starts. One path yields panels of every size: for each k we take
the first lambda with at least k active genes and keep the k largest group norms.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _group_shrink(W: torch.Tensor, thr: float) -> torch.Tensor:
    """Proximal operator of thr * sum_g ||W_g||_2 (rows of W are genes)."""
    norms = W.norm(dim=1, keepdim=True)
    return W * torch.clamp(1 - thr / norms.clamp_min(1e-12), min=0)


def group_lasso_path(Z: np.ndarray, y: np.ndarray, n_classes: int, ks: list[int],
                     n_lambda: int = 40, lambda_min_ratio: float = 1e-3, max_iter: int = 300,
                     tol: float = 1e-5, max_cells: int = 60_000, balanced: bool = True,
                     seed: int = 0, verbose: bool = True) -> dict[int, np.ndarray]:
    """Return {k: column indices of the k selected genes} from one regularisation path.

    Z: z-scored training expression (cells x genes). Cells are subsampled (stratified by
    class) to `max_cells` for speed. With `balanced`, the loss uses inverse-frequency class
    weights, as in the concrete selector, so rare classes get genes too.
    """
    rng = np.random.default_rng(seed)
    if len(Z) > max_cells:
        # stratified subsample: keep each class's share, at least 50 cells per class where possible
        idx = []
        for c in np.unique(y):
            ci = np.where(y == c)[0]
            m = max(min(len(ci), 50), int(round(max_cells * len(ci) / len(Z))))
            idx.append(rng.choice(ci, min(m, len(ci)), replace=False))
        idx = np.sort(np.concatenate(idx))
        Z, y = Z[idx], y[idx]
    X = torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float32))
    yt = torch.from_numpy(y.astype(np.int64))
    n, G = X.shape
    cnt = np.bincount(y, minlength=n_classes).astype(np.float32)
    cw = np.where(cnt > 0, cnt.sum() / (n_classes * np.maximum(cnt, 1)), 0.0) if balanced else np.ones(n_classes)
    sw = torch.from_numpy(cw.astype(np.float32))[yt]
    sw = sw / sw.sum()  # weighted mean loss

    def loss_grad(W, b):
        logits = X @ W + b
        loss = (F.cross_entropy(logits, yt, reduction="none") * sw).sum()
        R = (F.softmax(logits, 1) - F.one_hot(yt, n_classes).float()) * sw[:, None]
        return loss, X.t() @ R, R.sum(0)

    # Lipschitz bound for the softmax loss: ||X||_2^2 / 2 times max sample weight * n
    with torch.no_grad():
        v = torch.randn(G)
        for _ in range(30):  # power iteration for the top singular value of X
            v = X.t() @ (X @ v)
            v = v / v.norm()
        smax2 = (X @ v).norm() ** 2
    L = float(smax2 * sw.max() / 2) * 1.1
    step = 1.0 / L

    W = torch.zeros(G, n_classes)
    # intercept-only optimum: log of the (weighted) class frequencies; classes absent from
    # training get a large negative intercept. lambda_max = largest group gradient norm there.
    freq = torch.zeros(n_classes).index_add_(0, yt, sw)
    b = torch.log(freq.clamp_min(1e-8))
    _, gW, _ = loss_grad(W, b)
    lam_max = float(gW.norm(dim=1).max())
    lams = lam_max * np.geomspace(1.0, lambda_min_ratio, n_lambda)

    out: dict[int, np.ndarray] = {}
    remaining = sorted(ks)
    for lam in lams:
        Wy, by, t = W.clone(), b.clone(), 1.0
        prev = None
        for it in range(max_iter):
            loss, gW, gb = loss_grad(Wy, by)
            W_new = _group_shrink(Wy - step * gW, step * lam)
            b_new = by - step * gb
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            Wy = W_new + ((t - 1) / t_new) * (W_new - W)
            by = b_new + ((t - 1) / t_new) * (b_new - b)
            W, b, t = W_new, b_new, t_new
            obj = float(loss) + lam * float(W.norm(dim=1).sum())
            if prev is not None and abs(prev - obj) < tol * max(abs(prev), 1e-8):
                break
            prev = obj
        norms = W.norm(dim=1).numpy()
        n_active = int((norms > 0).sum())
        if verbose:
            print(f"    group lasso lam={lam:.2e} active genes={n_active} iters={it + 1}", flush=True)
        while remaining and n_active >= remaining[0]:
            k = remaining.pop(0)
            out[k] = np.argsort(-norms)[:k]
        if not remaining:
            break
    for k in remaining:  # path ended before reaching k active genes: fill by norm
        out[k] = np.argsort(-W.norm(dim=1).numpy())[:k]
    return out
