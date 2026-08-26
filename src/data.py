"""Synthetic datasets with controllable generative structure.

Each dataset is a plain dict of numpy arrays:
  x_train, y_train           training data (labeled subset of classes)
  x_test, y_test             ID test set (same classes as train)
  novel_*                    novel-class data for NCD evaluation
  domains                    domain id per sample when applicable
  meta                       metadata (n_classes, input_dim, ...)
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. Margin-controlled Gaussian blobs
# ---------------------------------------------------------------------------

def make_blobs_margins(
    delta=2.0,
    n_classes=10,
    dim=32,
    n_per_class=500,
    seed=0,
):
    """Isotropic Gaussians with class means placed at pairwise distance ~delta.

    Inter-class distance R = delta, intra-class std r = 1 in every direction.
    The ratio R/r directly probes the margin threshold theory of
    "Margin in Abstract Spaces" (learnability when R > 3r).
    """
    rng = np.random.default_rng(seed)
    # Place means so that E||mu_i - mu_j|| ~= delta * r, where r = E||x - mu||
    # is the intra-class radius (~sqrt(dim) for unit-variance noise).
    # sep_ratio (R/r) ~= delta directly probes the R > 3r threshold theory.
    means = rng.normal(size=(n_classes, dim))
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    means *= delta * np.sqrt(dim) / np.sqrt(2.0)

    def sample(n_pc, split_seed):
        g = np.random.default_rng(split_seed)
        xs, ys = [], []
        for c in range(n_classes):
            x = means[c] + g.normal(size=(n_pc, dim))
            xs.append(x)
            ys.append(np.full(n_pc, c))
        return np.concatenate(xs).astype(np.float32), np.concatenate(ys)

    x_tr, y_tr = sample(int(n_per_class * 0.7), seed + 1)
    x_te, y_te = sample(int(n_per_class * 0.3), seed + 2)
    return {
        "x_train": x_tr, "y_train": y_tr,
        "x_test": x_te, "y_test": y_te,
        "novel_x": None, "novel_y": None,
        "domains": None,
        "meta": {"name": f"blobs_d{delta}", "input_dim": dim, "n_classes": n_classes},
    }


# ---------------------------------------------------------------------------
# 2. Hierarchical dataset for novel-class discovery
# ---------------------------------------------------------------------------

def make_hier_ncd(
    n_groups=4,
    subcls_per_group=4,
    group_dist=10.0,
    subcls_dist=3.5,
    intra_var=0.25,
    dim=48,
    n_per_subcls=400,
    known_frac=0.5,
    seed=0,
):
    """Groups of subclasses. Train on a subset of subclasses per group;
    held-out subclasses of the SAME groups are the novel classes.

    Good NCD representations must capture group structure (shared semantics)
    so that novel subclasses cluster correctly.
    """
    rng = np.random.default_rng(seed)
    group_means = rng.normal(size=(n_groups, dim)) / np.sqrt(dim) * group_dist

    xs, ys, gs, split = [], [], [], []
    label = 0
    known_classes, novel_classes = [], []
    for gi in range(n_groups):
        for si in range(subcls_per_group):
            offset = rng.normal(size=dim) / np.sqrt(dim) * subcls_dist
            center = group_means[gi] + offset
            n_tr = int(n_per_subcls * 0.6)
            x_tr = center + rng.normal(size=(n_tr, dim)) * np.sqrt(intra_var)
            n_te = n_per_subcls - n_tr
            x_te = center + rng.normal(size=(n_te, dim)) * np.sqrt(intra_var)
            xs += [x_tr, x_te]
            ys += [np.full(n_tr, label), np.full(n_te, label)]
            gs += [np.full(n_tr, gi), np.full(n_te, gi)]
            split += [["train"] * n_tr, ["test"] * n_te]
            (known_classes if si < int(subcls_per_group * known_frac)
             else novel_classes).append(label)
            label += 1

    x = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(ys)
    g = np.concatenate(gs)
    s = np.concatenate(split)

    tr_mask = (s == "train") & np.isin(y, known_classes)
    te_mask = (s == "test") & np.isin(y, known_classes)
    nov_mask = (s == "test") & np.isin(y, novel_classes)
    # relabel to contiguous ids within each split
    k_map = {c: i for i, c in enumerate(sorted(known_classes))}
    n_map = {c: i for i, c in enumerate(sorted(novel_classes))}
    return {
        "x_train": x[tr_mask], "y_train": np.array([k_map[c] for c in y[tr_mask]]),
        "x_test": x[te_mask], "y_test": np.array([k_map[c] for c in y[te_mask]]),
        "novel_x": x[nov_mask], "novel_y": np.array([n_map[c] for c in y[nov_mask]]),
        "novel_g": g[nov_mask],
        "known_g": g[tr_mask],
        "domains": None,
        "meta": {
            "name": "hier_ncd", "input_dim": dim,
            "n_classes": len(known_classes), "n_novel": len(novel_classes),
            "known_classes": sorted(known_classes),
            "novel_classes": sorted(novel_classes),
        },
    }


# ---------------------------------------------------------------------------
# 3. Domain shift dataset (vector): invariant signal + domain style
# ---------------------------------------------------------------------------

def _random_orthogonal(rng, dim):
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    return q


def _givens(rng, dim, angle):
    """Random-plane rotation by `angle` radians."""
    i, j = rng.choice(dim, 2, replace=False)
    R = np.eye(dim)
    c, s = np.cos(angle), np.sin(angle)
    R[i, i] = c; R[j, j] = c
    R[i, j] = -s; R[j, i] = s
    return R


def make_domains_vector(
    n_domains=3,
    train_domains=(0, 1),
    test_domain=2,
    n_classes=6,
    dim=24,
    signal_dim=10,
    warp_angle=0.35,
    n_warp_planes=3,
    gain_jitter=0.1,
    n_per_class=500,
    spurious=False,
    spurious_corr=0.9,
    seed=0,
):
    """Classes live in a `signal_dim` subspace embedded via ONE shared random
    rotation; each domain applies a small additional warp (a few Givens
    rotations + gain jitter + bias) around that shared geometry.

    Transfer is possible but requires features robust to modest domain
    warps rather than invariance to arbitrary transformations.
    With spurious=True, an extra scalar 'color' channel correlates with the
    class under training domains and anti-correlates under the test domain.
    """
    rng = np.random.default_rng(seed)
    cls_means = rng.normal(size=(n_classes, signal_dim))
    cls_means /= np.linalg.norm(cls_means, axis=1, keepdims=True)
    cls_means *= 3.0

    q_shared = _random_orthogonal(rng, dim)
    domain_maps = []  # A_d acts in embedded space; A_d -> identity as warp -> 0
    gains, biases = [], []
    for d in range(n_domains):
        g = np.random.default_rng(seed + 7 + d)
        W = np.eye(dim)
        for _ in range(n_warp_planes):
            W = _givens(g, dim, warp_angle * g.uniform(0.5, 1.5)) @ W
        domain_maps.append(np.linalg.inv(q_shared) @ W @ q_shared)
        gains.append(1.0 + g.uniform(-gain_jitter, gain_jitter, size=(dim,)))
        biases.append(g.normal(size=dim) * 0.5)

    xs, ys, ds = [], [], []
    for d in range(n_domains):
        g = np.random.default_rng(seed + 100 + d)
        for c in range(n_classes):
            sig = cls_means[c] + g.normal(size=(int(n_per_class * 0.7), signal_dim))
            base = g.normal(size=(sig.shape[0], dim - signal_dim))
            full = np.concatenate([sig, base], axis=1) @ q_shared.T
            full = full @ domain_maps[d].T
            full = full * gains[d] + biases[d]
            if spurious:
                # color channel: correlated with class on train domains, flipped on test domain
                corr = spurious_corr if d in train_domains else -spurious_corr
                color = (c - (n_classes - 1) / 2) / ((n_classes - 1) / 2)
                color = color * corr + g.normal(size=(sig.shape[0], 1)) * np.sqrt(1 - corr**2)
                full = np.concatenate([full, color], axis=1)
            xs.append(full.astype(np.float32))
            ys.append(np.full(sig.shape[0], c))
            ds.append(np.full(sig.shape[0], d))

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    d = np.concatenate(ds)
    tr_mask = np.isin(d, train_domains) & (np.arange(len(d)) % 10 < 7)
    te_mask = np.isin(d, train_domains) & (np.arange(len(d)) % 10 >= 7)
    ho_mask = d == test_domain
    return {
        "x_train": x[tr_mask], "y_train": y[tr_mask],
        "x_test": x[te_mask], "y_test": y[te_mask],
        "x_heldout": x[ho_mask], "y_heldout": y[ho_mask],
        "heldout_domain": test_domain,
        "novel_x": None, "novel_y": None,
        "domains": d,
        "meta": {"name": "domains_vec" + ("_spur" if spurious else ""), "input_dim": x.shape[1],
                 "n_classes": n_classes},
    }


# ---------------------------------------------------------------------------
# 4. Image shapes dataset with palette domains
# ---------------------------------------------------------------------------

SHAPES = ["triangle", "square", "circle", "cross"]

def _draw_shape(canvas, shape, cx, cy, size, color):
    h, w, _ = canvas.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    m = dist < size
    if shape == "square":
        m = (np.abs(xx - cx) < size * 0.85) & (np.abs(yy - cy) < size * 0.85)
    elif shape == "triangle":
        m = (yy > cy - size) & (yy < cy + size) & (
            np.abs(xx - cx) < (size - (yy - cy)) * 1.2)
    elif shape == "ring":
        m = (dist < size) & (dist > size * 0.55)
    elif shape == "cross":
        m = ((np.abs(xx - cx) < size * 0.35) | (np.abs(yy - cy) < size * 0.35)) & \
            (np.abs(xx - cx) < size) & (np.abs(yy - cy) < size)
    canvas[m] = color
    return canvas


def make_shapes(
    n_domains=3,
    train_domains=(0, 1),
    test_domain=2,
    classes=("triangle", "square", "circle", "cross"),
    img=32,
    n_per_class=250,
    spurious_corr=0.8,
    seed=0,
):
    """Tiny rendered shapes. Domain = background intensity + palette hue.

    With spurious_corr>0 the object hue is correlated with the class on
    training domains but flipped on the held-out domain: models relying on
    the shortcut fail to transfer.
    Returns torch tensors (N, 3, H, W) in [0,1].
    """
    import torch

    rng = np.random.default_rng(seed)
    hues = np.linspace(0.05, 0.95, len(classes))

    def hue_to_rgb(hue):
        # simple circular palette
        i = int(hue * 6) % 6
        f = hue * 6 - int(hue * 6)
        p = [ (1,1-f,f), (1-f,1,f*0+1*f), ]
        table = [
            (1, f, 0), (1 - f, 1, 0), (0, 1, f),
            (0, 1 - f, 1), (f, 0, 1), (1, 0, 1 - f),
        ]
        return np.array(table[i])

    xs, ys, ds = [], [], []
    for d in range(n_domains):
        bg = 0.15 + 0.25 * (d % 3) / 2.0
        flip = -1.0 if d == test_domain else 1.0
        g = np.random.default_rng(seed + 50 + d)
        for ci, shape in enumerate(classes):
            for _ in range(int(n_per_class * 0.7 if d in train_domains else n_per_class)):
                canvas = np.full((img, img, 3), bg, dtype=np.float32)
                cx, cy = g.uniform(9, img - 9, 2)
                size = g.uniform(6, 10)
                if g.uniform() < spurious_corr:
                    hue_i = ci if flip > 0 else (ci + 2) % len(classes)
                else:
                    hue_i = g.integers(0, len(classes))
                col = np.clip(hue_to_rgb(hues[hue_i]) , 0, 1)
                _draw_shape(canvas, shape, cx, cy, size, col * 0.9)
                xs.append(canvas.transpose(2, 0, 1))
                ys.append(np.array([ci]))
                ds.append(np.array([d]))

    x = torch.tensor(np.stack(xs), dtype=torch.float32)
    y = torch.tensor(np.concatenate(ys))
    d = torch.tensor(np.concatenate(ds))
    idx = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    x, y, d = x[idx], y[idx], d[idx]
    tr_mask = torch.isin(d, torch.tensor(train_domains)) & (torch.arange(len(d)) % 10 < 7)
    va_mask = torch.isin(d, torch.tensor(train_domains)) & (torch.arange(len(d)) % 10 >= 7)
    ho_mask = d == test_domain
    return {
        "x_train": x[tr_mask], "y_train": y[tr_mask],
        "x_test": x[va_mask], "y_test": y[va_mask],
        "x_heldout": x[ho_mask], "y_heldout": y[ho_mask],
        "heldout_domain": test_domain,
        "novel_x": None, "novel_y": None,
        "domains": None,
        "meta": {"name": "shapes", "input_shape": tuple(x.shape[1:]),
                 "n_classes": len(classes)},
    }


# ---------------------------------------------------------------------------
# Corruptions & augmentations
# ---------------------------------------------------------------------------

def gaussian_noise(x_np_or_t, sigma, rng=None):
    if isinstance(x_np_or_t, np.ndarray):
        g = rng or np.random.default_rng(0)
        return x_np_or_t + g.normal(size=x_np_or_t.shape).astype(np.float32) * sigma
    import torch
    return x_np_or_t + torch.randn_like(x_np_or_t) * sigma


def aug_vector(x, strength=0.1, rng=None):
    """Two independent augmented views for vector contrastive learning."""
    import torch
    g = rng or np.random.default_rng(0)

    def one(v):
        v = v + torch.tensor(g.normal(size=v.shape).astype(np.float32)) * strength
        mask = torch.tensor(g.uniform(size=v.shape) > 0.1, dtype=torch.float32)
        return v * mask * torch.tensor(g.uniform(0.9, 1.1, size=(1, v.shape[1])).astype(np.float32))

    return one(torch.as_tensor(x)), one(torch.as_tensor(x))


def aug_images(x, strength=0.2):
    import torch
    import torch.nn.functional as F
    B, C, H, W = x.shape

    def one(v):
        out = torch.empty_like(v)
        for i in range(v.shape[0]):
            scale = float(torch.empty(1).uniform_(0.65, 1.0))
            ch = max(4, int(H * scale)); cw = max(4, int(W * scale))
            top = int(torch.randint(0, H - ch + 1, (1,)))
            left = int(torch.randint(0, W - cw + 1, (1,)))
            crop = v[i:i + 1, :, top:top + ch, left:left + cw]
            crop = F.interpolate(crop, size=(H, W), mode="bilinear", align_corners=False)
            out[i:i + 1] = crop
        if torch.rand(1) < 0.5:
            out = torch.flip(out, dims=[3])
        noise = torch.randn_like(out) * strength * 0.1
        return (out + noise).clamp(0, 1)

    return one(x), one(x)


# ---------------------------------------------------------------------------
# 5. Synthetic sequences for transformers (scale study)
# ---------------------------------------------------------------------------

def make_sequences(
    n_classes=6,
    vocab=16,
    seq_len=24,
    ood_len=36,
    n_per_class=400,
    seed=0,
):
    """Each sequence contains exactly one class-defining 'key' bigram planted
    among distractor tokens. Class = which key bigram is present.

    OOD split uses longer sequences (same task, harder pooling);
    corruption = random token replacement (eval-time 'noise').
    """
    rng = np.random.default_rng(seed)
    bigrams = set()
    while len(bigrams) < n_classes:
        a, b = rng.integers(0, vocab, 2)
        if a != b:
            bigrams.add((int(a), int(b)))
    bigrams = sorted(bigrams)

    def gen(n_pc, L, g):
        xs, ys = [], []
        for c in range(n_classes):
            for _ in range(n_pc):
                toks = g.integers(0, vocab, L)
                pos = g.integers(0, L - 1)
                toks[pos], toks[pos + 1] = bigrams[c]
                xs.append(toks)
                ys.append([c])
        idx = g.permutation(len(xs))
        return (np.stack(xs)[idx], np.concatenate(ys)[idx])

    g = np.random.default_rng(seed + 3)
    x_tr, y_tr = gen(int(n_per_class * 0.7), seq_len, g)
    x_te, y_te = gen(int(n_per_class * 0.3), seq_len, g)
    x_ood, y_ood = gen(int(n_per_class * 0.3), ood_len, g)

    import torch
    return {
        "x_train": torch.tensor(x_tr, dtype=torch.long),
        "y_train": torch.tensor(y_tr, dtype=torch.long),
        "x_test": torch.tensor(x_te, dtype=torch.long),
        "y_test": torch.tensor(y_te, dtype=torch.long),
        "x_heldout": torch.tensor(x_ood, dtype=torch.long),
        "y_heldout": torch.tensor(y_ood, dtype=torch.long),
        "heldout_domain": "len" + str(ood_len),
        "novel_x": None, "novel_y": None,
        "domains": None,
        "meta": {"name": "seq", "arch": "transformer", "input_dim": seq_len,
                 "vocab": vocab, "max_len": ood_len + 8,
                 "n_classes": n_classes},
    }


def corrupt_tokens(x, p, vocab, rng=None):
    """Random token replacement with prob p per position."""
    import torch
    if p <= 0:
        return x
    mask = torch.rand(x.shape, device=x.device) < p
    repl = torch.randint(0, vocab, x.shape, device=x.device)
    return torch.where(mask, repl, x)


def aug_sequences(x, vocab):
    """Two independent views: random token replacement."""
    import torch

    def one(v):
        mask = torch.rand(v.shape) < 0.1
        repl = torch.randint(0, vocab, v.shape)
        return torch.where(mask, repl, v)

    return one(x.clone()), one(x.clone())


DATASET_BUILDERS = {
    "blobs_hard": lambda seed: make_blobs_margins(delta=1.0, seed=seed),
    "blobs_mid": lambda seed: make_blobs_margins(delta=2.0, seed=seed),
    "blobs_easy": lambda seed: make_blobs_margins(delta=4.0, seed=seed),
    "hier_ncd": lambda seed: make_hier_ncd(seed=seed),
    # harder discovery problem: subclasses nearly overlap at input space
    # (raw k-means ~0.64), so representation quality and pipeline refinement
    # (SCAN-style self-labeling) have headroom to matter
    "hier_ncd_hard": lambda seed: make_hier_ncd(seed=seed, subcls_dist=1.0,
                                                intra_var=1.2),
    "domains_vec": lambda seed: make_domains_vector(seed=seed),
    "domains_vec_spur": lambda seed: make_domains_vector(seed=seed, spurious=True),
    "seq": lambda seed: make_sequences(seed=seed),
}
