"""Evaluation battery grounded in the thirdparty papers.

Representation metrics:
  - logit_margin          top1 - top2 logit gap (muon-gen)
  - sep_ratio             min inter-centroid distance / mean intra-class radius,
                          the R > 3r learnability ratio (margin-abstract-spaces)
  - effective_rank        exp(spectral entropy) of feature covariance (muon-gen)
  - alignment/uniformity  Wang & Isola contrastive geometry
  - relative sharpness    max loss increase in a weight ball, normalized
                          (sharp-minima-gen: reparametrization-dependent)

Generalization outcomes:
  - ID accuracy, noise robustness curves, held-out domain transfer
  - NCD: anchored/plain k-means + Hungarian ACC/NMI/ARI on novel classes
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans


def to_np(z):
    return z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else np.asarray(z)


# ---------------------------------------------------------------------------
# Representation metrics
# ---------------------------------------------------------------------------

def class_centroids(Z, y):
    return np.stack([Z[y == c].mean(0) for c in np.unique(y)])


def sep_ratio(Z, y, q=95):
    """R/r margin ratio: min pairwise inter-centroid distance divided by the
    q-th percentile intra-class radius. Probes the R>3r threshold."""
    Z = to_np(Z)
    C = class_centroids(Z, y)
    d = np.linalg.norm(C[:, None] - C[None], axis=-1)
    inter = d[~np.eye(len(C), dtype=bool)].min()
    radii = []
    for c in np.unique(y):
        r = np.linalg.norm(Z[y == c] - C[list(np.unique(y)).index(c)], axis=1)
        radii.append(np.percentile(r, q))
    return float(inter / max(np.mean(radii), 1e-8))


def effective_rank(Z):
    """exp(entropy of normalized singular values) of centered features."""
    Z = to_np(Z).astype(np.float64)
    Z = Z - Z.mean(0, keepdims=True)
    s = np.linalg.svd(Z, compute_uv=False)
    p = s / s.sum()
    p = p[p > 1e-10]
    return float(np.exp(-(p * np.log(p)).sum()))


def alignment_uniformity(Z, t=2.0):
    """Wang & Isola geometry on random pairs: mean exp kernel ('alignment'-like
    concentration) and proper uniformity log E[exp(-2t ||x-y||^2)]."""
    Z = F.normalize(torch.as_tensor(to_np(Z)), dim=1)
    n = min(len(Z), 1000)
    idx = torch.randperm(len(Z))[:n]
    Zs = Z[idx]
    pd = torch.pdist(Zs, 2) ** 2
    align = float((-pd / t).mean().exp().item())
    uni = float(((-2.0 * t) * pd).logsumexp(0).item() - np.log(pd.shape[0]))
    return align, uni


@torch.no_grad()
def logit_margins(model, x, y=None):
    """top1-top2 logit gap; also confidence-normalized version."""
    logits = model(x) if hasattr(model, "forward") else model
    top2 = logits.topk(min(2, logits.size(1)), dim=1).values
    m = (top2[:, 0] - top2[:, 1]).clamp(min=0)
    out = {"logit_margin_mean": float(m.mean()),
           "logit_margin_median": float(m.median())}
    if y is not None:
        true_logit = logits.gather(1, y.unsqueeze(1)).squeeze(1)
        other = logits.masked_fill(F.one_hot(y, logits.size(1)).bool(), float("-inf")).max(1).values
        out["true_margin_acc"] = float((true_logit > other).float().mean())
        out["true_margin_mean"] = float((true_logit - other).mean())
    return out


# ---------------------------------------------------------------------------
# Sharpness (relative, adaptive — Andriushchenko & Flammarion style)
# ---------------------------------------------------------------------------

def _forward_loss(model, params, delta, x, y, loss_fn):
    orig = [p.data.clone() for p in params]
    for p, d in zip(params, delta):
        p.data.add_(d)
    try:
        return loss_fn(model(x), y)
    finally:
        for p, o in zip(params, orig):
            p.data.copy_(o)


def sharpness(model, x, y, loss_fn, rho=1e-2, steps=10):
    """Clean implementation: iterative ascent without autograd-through-delta tricks."""
    model.eval()
    with torch.enable_grad():  # may be called inside a no_grad eval context
        loss0 = loss_fn(model(x), y).item()
        params = [p for p in model.parameters() if p.requires_grad]
        w_norm = torch.sqrt(sum((p ** 2).sum() for p in params)).item()
        delta = [torch.zeros_like(p) for p in params]
        best = loss0
        step_size = rho * w_norm / steps * 0.5

        for _ in range(steps):
            with torch.no_grad():
                for p, d in zip(params, delta):
                    p.add_(d)
            loss = loss_fn(model(x), y)
            grads = torch.autograd.grad(loss, params)
            with torch.no_grad():
                for p, d in zip(params, delta):
                    p.sub_(d)
                gn = torch.sqrt(sum((g ** 2).sum() for g in grads)).item()
                scale = min(1.0, rho * w_norm / (gn + 1e-12))
                new_delta = []
                for d, g in zip(delta, grads):
                    nd = d * scale + g * step_size
                    new_delta.append(nd)
                dn = torch.sqrt(sum((nd ** 2).sum() for nd in new_delta)).item()
                if dn > rho * w_norm:
                    s = rho * w_norm / dn
                    new_delta = [nd * s for nd in new_delta]
                delta = new_delta
                cur = _forward_loss(model, params, delta, x, y, loss_fn).item()
                best = max(best, cur)

    return float((best - loss0) / max(abs(loss0), 1e-8))


# ---------------------------------------------------------------------------
# NCD evaluation: clustering novel classes
# ---------------------------------------------------------------------------

def hungarian_acc(y_true, y_pred):
    y_true, y_pred = to_np(y_true), to_np(y_pred)
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        w[t, p] += 1
    row, col = linear_sum_assignment(-w)
    return float(w[row, col].sum() / len(y_true))


def anchored_kmeans(Z_novel, known_centroids, n_novel, iters=50, seed=0):
    """Semi-supervised k-means: seen-class centroids pinned; novel clusters free.

    Mimics NCD pipelines that bootstrap discovery from labeled anchors.
    Returns cluster assignments for novel points.
    """
    km = KMeans(n_clusters=n_novel, n_init=10, random_state=seed).fit(Z_novel)
    centers = km.cluster_centers_
    all_c = np.concatenate([known_centroids, centers], axis=0)
    assign = None
    for _ in range(iters):
        d = ((Z_novel[:, None] - all_c[None]) ** 2).sum(-1)
        new_assign = d.argmin(1)
        novel_assign = np.where(new_assign >= len(known_centroids),
                                new_assign - len(known_centroids), -1)
        if assign is not None and (novel_assign == assign).all():
            break
        assign = novel_assign
        for k in range(n_novel):
            pts = Z_novel[novel_assign == k]
            if len(pts):
                centers[k] = pts.mean(0)
        all_c = np.concatenate([known_centroids, centers], axis=0)
    return assign


def ncd_metrics(Z_novel, y_novel, Z_known=None, y_known=None, seed=0):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    Z_novel, y_novel = to_np(Z_novel), to_np(y_novel)
    n_novel = len(np.unique(y_novel))

    km = KMeans(n_clusters=n_novel, n_init=10, random_state=seed).fit(Z_novel)
    res = {
        "ncd_km_acc": hungarian_acc(y_novel, km.labels_),
        "ncd_km_nmi": float(normalized_mutual_info_score(y_novel, km.labels_)),
        "ncd_km_ari": float(adjusted_rand_score(y_novel, km.labels_)),
    }
    if Z_known is not None and y_known is not None and len(np.unique(y_known)) > 1:
        kc = class_centroids(to_np(Z_known), to_np(y_known))
        assign = anchored_kmeans(Z_novel, kc, n_novel, seed=seed)
        res["ncd_anchor_acc"] = hungarian_acc(y_novel, assign)
        res["ncd_anchor_nmi"] = float(normalized_mutual_info_score(y_novel, assign))
    return res


# ---------------------------------------------------------------------------
# Generalization outcomes
# ---------------------------------------------------------------------------

@torch.no_grad()
def accuracy(model_or_logits, x, y):
    import torch.nn as nn
    if isinstance(model_or_logits, nn.Module):
        logits = model_or_logits(x)
    else:
        logits = model_or_logits
    return float((logits.argmax(1) == y).float().mean())


@torch.no_grad()
def noise_curve(model, x_test, y_test, sigmas, is_image=False):
    accs = {}
    for s in sigmas:
        xn = x_test + torch.randn_like(x_test) * s
        accs[s] = accuracy(model, xn, y_test)
    return accs


def area_under_curve(xs, ys):
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    order = np.argsort(xs)
    return float(np.trapezoid(ys[order], xs[order]) / (xs[order][-1] - xs[order][0]))
