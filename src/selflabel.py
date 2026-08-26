"""SCAN-style self-labeling on frozen features (Van Gansbeke et al., 2020).

Turns the representation-probing NCD protocol into a discovery *pipeline*:
k-means initialization -> confidence-thresholded pseudo-labels -> classifier
self-training -> relabel, repeated for a few rounds. Lets us ask whether the
encoder leaderboard (e.g. SimCLR >> SupCon on hier_ncd) survives refinement,
or whether self-training can rescue weakly-clustered encoders.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

from src.metrics import hungarian_acc


def _conf_probs(km, Z, temp=0.05):
    """Soft cluster assignment from k-means distances (SCAN's confidence).

    Distances are normalized by their mean before the exponential so the
    temperature is dimension-independent."""
    d = km.transform(Z)
    scale = d.mean() + 1e-8
    p = np.exp(-(d / scale) / max(temp, 1e-8))
    return p / p.sum(1, keepdims=True)


def _align_to(reference, preds, k):
    """Map prediction ids onto current label ids via Hungarian matching so
    relabeling cannot drift into a permuted-but-equivalent clustering."""
    C = np.zeros((k, k), dtype=np.int64)
    np.add.at(C, (reference, preds), 1)
    row, col = linear_sum_assignment(-C)
    m = dict(zip(col, row))
    return np.array([m.get(p, p) for p in preds])


def scan_selflabel(Zn, y_novel, seed=0, rounds=3, temp=0.05, thresh=0.95):
    """Self-labeling refinement of novel-class clusters.

    Returns ncd_sl_init (k-means baseline acc), ncd_sl_acc (post-refinement),
    ncd_sl_conf (fraction of points self-labeled in the last round).
    """
    Zn = np.asarray(Zn, dtype=np.float64)
    y_novel = np.asarray(y_novel)
    k = len(np.unique(y_novel))

    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Zn)
    labels = km.labels_.copy()
    init_acc = hungarian_acc(y_novel, labels)

    probs = _conf_probs(km, Zn, temp=temp)
    mask = probs.max(1) >= thresh
    for _ in range(rounds):
        mask = probs.max(1) >= thresh
        if mask.sum() < 2 * k:
            break
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(Zn[mask], labels[mask])
        # classifier re-assigns ALL points (generalization to the ambiguous
        # ones is where self-labeling earns its keep); Hungarian-matching
        # against the confident subset prevents label-id drift
        pred = _align_to(labels[mask], clf.predict(Zn)[mask], k)
        mapping = dict(zip(clf.predict(Zn)[mask], pred))
        labels = np.array([mapping.get(p, p) for p in clf.predict(Zn)])
        p = clf.predict_proba(Zn)
        probs = p / p.sum(1, keepdims=True)

    return {"ncd_sl_init": float(init_acc),
            "ncd_sl_acc": float(hungarian_acc(y_novel, labels)),
            "ncd_sl_conf": float(mask.mean())}
