"""Training + evaluation pipeline.

run_config(cfg) trains one (dataset, method, optimizer, seed) cell and returns
a flat dict of all outcomes — one row of the results table.
"""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import data as D
from src import losses as L
from src import metrics as M
from src.attacks import adv_accuracy, pgd, pgd_attack
from src.models import MLP, ResNetish, SmallCNN, TinyTransformer
from src.optim import make_optimizer

ARCH_OVERRIDES = ("arch", "hidden", "z_dim", "width", "depth", "d_model")


# ---------------------------------------------------------------------------

class ClassifierNet(nn.Module):
    """Encoder producing features z, plus linear head."""

    def __init__(self, backbone, n_classes):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.out_dim, n_classes)

    def features(self, x):
        return self.backbone.features(x)

    def forward(self, x):
        return self.head(self.backbone.features(x))


class CosFaceClassifier(nn.Module):
    """Eval-time wrapper: cosine classifier for angular-margin models."""

    def __init__(self, backbone, cosface):
        super().__init__()
        self.backbone = backbone
        self.W = nn.Parameter(cosface.W.data.clone())
        self.s = cosface.s

    def features(self, x):
        return self.backbone.features(x)

    def forward(self, x):
        z = F.normalize(self.features(x), dim=1)
        w = F.normalize(self.W, dim=1)
        return self.s * (z @ w.t())


class ContrastiveNet(nn.Module):
    """Encoder + projection head for SupCon/SimCLR."""

    def __init__(self, backbone, proj_dim=128):
        super().__init__()
        self.backbone = backbone
        self.proj = nn.Sequential(
            nn.Linear(backbone.out_dim, proj_dim), nn.ReLU(),
            nn.Linear(proj_dim, proj_dim))

    def forward_proj(self, x):
        return self.proj(self.backbone.features(x))

    def forward_features(self, x):
        return self.backbone.features(x)


def make_backbone(cfg):
    arch = cfg.get("arch", "mlp")
    if arch == "mlp":
        return MLP(cfg["input_dim"], hidden=tuple(cfg.get("hidden", (256, 256))),
                   out_dim=cfg.get("z_dim", 64))
    if arch == "resnet":
        return ResNetish(in_ch=cfg["input_shape"][0],
                         width=cfg.get("width", 32),
                         out_dim=cfg.get("z_dim", 64))
    if arch == "transformer":
        return TinyTransformer(vocab=cfg["vocab"], d=cfg.get("d_model", 128),
                               depth=cfg.get("depth", 2),
                               max_len=cfg["max_len"],
                               out_dim=cfg.get("z_dim", 64))
    in_shape = cfg["input_shape"]
    return SmallCNN(in_ch=in_shape[0], out_dim=cfg.get("z_dim", 64))


def make_full_dataset(name, seed):
    if name == "shapes":
        ds = D.make_shapes(seed=seed)
        ds["meta"]["arch"] = "cnn"
        return ds
    if name == "shapes64":
        ds = D.make_shapes(seed=seed, img=64)
        ds["meta"]["arch"] = "resnet"
        return ds
    return D.DATASET_BUILDERS[name](seed=seed)


# ---------------------------------------------------------------------------

def _minibatches(n, bs, generator):
    perm = torch.randperm(n, generator=generator)
    for i in range(0, n, bs):
        yield perm[i:i + bs]


def apply_label_noise(y, rate, n_classes, seed):
    if rate <= 0:
        return y
    g = np.random.default_rng(seed + 999)
    flip = g.uniform(size=len(y)) < rate
    new = g.integers(0, n_classes, size=len(y))
    out = y.clone() if isinstance(y, torch.Tensor) else y.copy()
    out[flip] = torch.as_tensor(new[flip], device=y.device) if isinstance(y, torch.Tensor) else new[flip]
    return out


def _get_views(ds_meta, xb, rng):
    arch = ds_meta.get("arch")
    if arch == "cnn" or arch == "resnet":
        return D.aug_images(xb)
    if arch == "transformer":
        return D.aug_sequences(xb, ds_meta["vocab"])
    return D.aug_vector(xb.cpu().numpy(), strength=0.15, rng=rng)


# ---------------------------------------------------------------------------
# Discriminative training (ce / ls / lm / sam_ce)
# ---------------------------------------------------------------------------

def train_discriminative(cfg, ds, dev):
    meta = ds["meta"]
    x_tr = torch.as_tensor(ds["x_train"], device=dev)
    y_tr = torch.as_tensor(ds["y_train"], device=dev, dtype=torch.long)
    y_tr = apply_label_noise(y_tr, cfg.get("label_noise", 0.0), meta["n_classes"], cfg["seed"])

    backbone = make_backbone({**meta, **{k: v for k, v in cfg.items()
                                         if k in ("arch", "hidden", "z_dim")}}).to(dev)
    net = ClassifierNet(backbone, meta["n_classes"]).to(dev)
    method = cfg["method"]
    cosface = None
    if method == "lm":
        cosface = L.CosFaceLoss(meta["n_classes"], feat_dim=net.backbone.out_dim,
                                s=cfg.get("lm_s", 30.0), m=cfg.get("lm_m", 0.35)).to(dev)

    opt_name = cfg.get("optimizer", "adamw")
    opt = make_optimizer(opt_name, net, lr=cfg.get("lr", 1e-3),
                         wd=cfg.get("wd", 1e-4), sam_rho=cfg.get("sam_rho"),
                         extra_params=list(cosface.parameters()) if cosface else None)

    gen = torch.Generator().manual_seed(cfg["seed"])
    bs = cfg.get("batch_size", 256)

    def loss_fn(logits, yb):
        if method in ("ce", "sam_ce", "adv_ce"):
            return L.ce_loss(logits, yb, label_smoothing=0.0)
        if method == "ls":
            return L.ce_loss(logits, yb, label_smoothing=cfg.get("ls_eps", 0.1))
        if method == "lm":
            raise RuntimeError("handled separately")
        raise ValueError(method)

    is_image = meta.get("arch") in ("cnn", "resnet")
    adv_clamp = (0.0, 1.0) if is_image else None
    adv_eps = cfg.get("adv_eps", 0.5)

    epochs = cfg.get("epochs", 40)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        for idx in _minibatches(len(x_tr), bs, gen):
            xb, yb = x_tr[idx], y_tr[idx]
            if method == "adv_ce":  # PGD adversarial training
                opt.zero_grad()
                xb_adv = pgd_attack(net, xb, yb,
                                    lambda o, yy: F.cross_entropy(o, yy),
                                    eps=adv_eps, steps=3, clamp=adv_clamp)
                loss_fn(net(xb_adv), yb).backward()
                opt.step()
            elif hasattr(opt, "first_step"):  # SAM two-step
                opt.zero_grad()
                if method == "lm":
                    loss = cosface(net.features(xb), yb)
                else:
                    loss = loss_fn(net(xb), yb)
                loss.backward()
                opt.first_step()
                opt.zero_grad()
                if method == "lm":
                    cosface(net.features(xb), yb).backward()
                else:
                    loss_fn(net(xb), yb).backward()
                opt.second_step()
            else:
                opt.zero_grad()
                if method == "lm":
                    loss = cosface(net.features(xb), yb)
                else:
                    loss = loss_fn(net(xb), yb)
                loss.backward()
                opt.step()

    net.eval()
    with torch.no_grad():
        tr_acc = M.accuracy(net, x_tr, y_tr)
        tr_loss = float(L.ce_loss(net(x_tr), y_tr).item())
    out_net = (CosFaceClassifier(net.backbone, cosface).to(dev).eval()
               if method == "lm" else net)
    return {"net": out_net, "train_acc": tr_acc, "train_loss": tr_loss,
            "time_s": time.time() - t0}


# ---------------------------------------------------------------------------
# Contrastive training (supcon / simclr)
# ---------------------------------------------------------------------------

def train_contrastive(cfg, ds, dev):
    meta = ds["meta"]
    x_tr = torch.as_tensor(ds["x_train"], device=dev)
    y_tr = torch.as_tensor(ds["y_train"], device=dev, dtype=torch.long)
    if cfg["method"] == "supcon":
        y_tr = apply_label_noise(y_tr, cfg.get("label_noise", 0.0),
                                 meta["n_classes"], cfg["seed"])

    backbone = make_backbone({**meta, **{k: v for k, v in cfg.items()
                                          if k in ARCH_OVERRIDES}}).to(dev)
    net = ContrastiveNet(backbone).to(dev)
    eff_meta = {**meta, **{k: v for k, v in cfg.items() if k in ("arch",)}}
    opt = make_optimizer(cfg.get("optimizer", "adamw"), net, lr=cfg.get("lr", 1e-3),
                         wd=cfg.get("wd", 1e-4))
    gen = torch.Generator().manual_seed(cfg["seed"])
    bs = cfg.get("batch_size", 256)
    T = cfg.get("temp", 0.1)

    epochs = cfg.get("epochs", 60)
    t0 = time.time()
    use_acl = cfg["method"] == "acl"
    adv_eps = cfg.get("adv_eps", 0.5)
    is_image = meta.get("arch") in ("cnn", "resnet")
    adv_clamp = (0.0, 1.0) if is_image else None
    for ep in range(epochs):
        net.train()
        for idx in _minibatches(len(x_tr), bs, gen):
            xb = x_tr[idx]
            v1, v2 = _get_views(eff_meta, xb, np.random.default_rng(cfg["seed"] + ep))
            v1, v2 = v1.to(dev), v2.to(dev)
            opt.zero_grad()
            if cfg["method"] == "supcon":
                yb = y_tr[idx]
                z = torch.cat([net.forward_proj(v1), net.forward_proj(v2)])
                ycat = torch.cat([yb, yb])
                loss = L.supcon_loss(z, ycat, temperature=T)
            elif use_acl:
                # adversarial view: perturb v2 to maximize InfoNCE vs benign v1
                v2_adv = pgd(
                    lambda vp: L.simclr_loss(
                        net.forward_proj(v1).detach(), net.forward_proj(vp),
                        temperature=cfg.get("temp", 0.2)),
                    v2, eps=adv_eps, steps=3, clamp=adv_clamp)
                loss = L.acl_loss(net.forward_proj(v1), net.forward_proj(v2_adv),
                                  temperature=cfg.get("temp", 0.2),
                                  beta=cfg.get("acl_beta", 1.0))
            else:
                loss = L.simclr_loss(net.forward_proj(v1), net.forward_proj(v2),
                                     temperature=cfg.get("temp", 0.2))
            loss.backward()
            opt.step()

    # linear probe on frozen features (ID classes)
    net.eval()
    with torch.no_grad():
        Ztr = net.forward_features(x_tr).cpu().numpy()
    from sklearn.linear_model import LogisticRegression
    probe = LogisticRegression(max_iter=2000, C=1.0)
    probe.fit(Ztr, y_tr.cpu().numpy())

    class ProbedModel(nn.Module):
        """encoder + probe as an end-to-end torch module."""

        def __init__(self):
            super().__init__()
            self.enc = net.backbone
            W = torch.tensor(probe.coef_, dtype=torch.float32)
            b = torch.tensor(probe.intercept_, dtype=torch.float32)
            self.lin = nn.Linear(W.shape[1], W.shape[0])
            self.lin.weight.data = W
            self.lin.bias.data = b

        def features(self, x):
            return self.enc.features(x)

        def forward(self, x):
            return self.lin(self.enc.features(x))

    return {"net": ProbedModel().to(dev), "encoder": net.backbone,
            "probe": probe,
            "train_loss": float(loss.item()), "time_s": time.time() - t0}


# ---------------------------------------------------------------------------
# Evaluation battery
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(cfg, ds, trained, dev):
    meta = ds["meta"]
    row = {}
    net = trained["net"]
    is_probe_based = "probe" in trained
    if cfg.get("noise_sigmas") is not None:
        sigmas = list(cfg["noise_sigmas"])
    elif meta.get("arch") == "transformer":
        sigmas = [0.0, 0.05, 0.1, 0.2, 0.4]  # token-corruption probabilities
    else:
        sigmas = [0.0, 0.25, 0.5, 1.0, 2.0]

    x_te = torch.as_tensor(ds["x_test"], device=dev)
    y_te = torch.as_tensor(ds["y_test"], device=dev, dtype=torch.long)

    row["id_acc"] = M.accuracy(net, x_te, y_te)

    # --- adversarial robustness (optional, iteration 1) ---
    adv_eps_list = cfg.get("adv_eps_list")
    if adv_eps_list:
        is_image = meta.get("arch") in ("cnn", "resnet")
        clamp = (0.0, 1.0) if is_image else None
        ce = lambda o, yy: F.cross_entropy(o, yy)
        accs_eps = []
        for e in adv_eps_list:
            a = adv_accuracy(net, x_te, y_te, ce, eps=e, steps=7,
                             clamp=clamp)
            row[f"adv_acc_eps{e}"] = a
            accs_eps.append(a)
        row["adv_auc"] = M.area_under_curve(adv_eps_list, accs_eps)

    # --- robustness: test-time input noise (Gaussian; token corruption for
    #     discrete sequences, where additive noise is undefined) ---
    if meta.get("arch") == "transformer":
        accs = {s: M.accuracy(net, D.corrupt_tokens(x_te, s, meta["vocab"]),
                              y_te) for s in sigmas}
    else:
        accs = M.noise_curve(net, x_te, y_te, sigmas)
    for s in sigmas:
        row[f"acc_noise{s}"] = accs[s]
    row["noise_auc"] = M.area_under_curve(list(accs.keys()), list(accs.values()))

    # --- domain generalization ---
    if "x_heldout" in ds and ds.get("x_heldout") is not None and len(ds["x_heldout"]):
        xh = torch.as_tensor(ds["x_heldout"], device=dev)
        yh = torch.as_tensor(ds["y_heldout"], device=dev, dtype=torch.long)
        row["heldout_domain"] = ds.get("heldout_domain")
        row["domain_acc"] = M.accuracy(net, xh, yh)

    # --- representation metrics ---
    with torch.no_grad():
        Zte = net.features(x_te).cpu().numpy()
        y_np = y_te.cpu().numpy()
    row["sep_ratio"] = M.sep_ratio(Zte, y_np)
    row["eff_rank"] = M.effective_rank(Zte)
    al, un = M.alignment_uniformity(Zte)
    row["align"], row["uniformity"] = al, un

    # --- NCD on novel classes ---
    if ds.get("novel_x") is not None:
        xn = torch.as_tensor(ds["novel_x"], device=dev)
        yn = torch.as_tensor(ds["novel_y"], device=dev, dtype=torch.long)
        with torch.no_grad():
            Zn = net.features(xn).cpu().numpy()
            Zk = Zte
        row.update(M.ncd_metrics(Zn, yn.cpu().numpy(), Zk, y_np, seed=cfg["seed"]))
        row["sep_ratio_novel"] = M.sep_ratio(Zn, yn.cpu().numpy())
        row["eff_rank_novel"] = M.effective_rank(Zn)

        # SCAN-style self-labeling refinement (optional, iteration 3)
        if cfg.get("selflabel"):
            from src.selflabel import scan_selflabel
            row.update(scan_selflabel(Zn, yn.cpu().numpy(),
                                      seed=cfg["seed"],
                                      thresh=cfg.get("sl_thresh", 0.95),
                                      temp=cfg.get("sl_temp", 0.05)))

        # few-shot linear probe on novel classes (support/query split)
        rng = np.random.default_rng(cfg["seed"])
        ynv = yn.cpu().numpy()
        support_idx, query_idx = [], []
        for c in np.unique(ynv):
            ids = np.where(ynv == c)[0]
            rng.shuffle(ids)
            k = min(10, len(ids) // 2)
            support_idx += list(ids[:k])
            query_idx += list(ids[k:])
        from sklearn.linear_model import LogisticRegression
        p2 = LogisticRegression(max_iter=2000)
        p2.fit(Zn[support_idx], ynv[support_idx])
        row["novel_probe_acc"] = float((p2.predict(Zn[query_idx]) == ynv[query_idx]).mean())

    # --- margins & sharpness (discriminative models only) ---
    if not is_probe_based:
        sub = torch.randperm(len(x_te), device=x_te.device)[:1024]
        row.update(M.logit_margins(net, x_te[sub], y_te[sub]))
        row["sharpness_rel"] = M.sharpness(
            net, x_te[sub], y_te[sub], lambda o, yy: F.cross_entropy(o, yy),
            rho=cfg.get("sharp_rho", 1e-2), steps=8)
        row["weight_norm"] = float(torch.sqrt(sum((p ** 2).sum()
                                                  for p in net.parameters())).item())

    row["train_acc"] = trained.get("train_acc")
    row["train_loss"] = trained.get("train_loss")
    row["time_s"] = trained.get("time_s")
    return row


# ---------------------------------------------------------------------------

def run_config(cfg):
    from src.utils import seed_everything, get_device
    seed_everything(cfg["seed"])
    dev = get_device()
    ds = make_full_dataset(cfg["dataset"], cfg["seed"])

    if cfg["method"] in ("supcon", "simclr", "acl"):
        trained = train_contrastive(cfg, ds, dev)
    else:
        trained = train_discriminative(cfg, ds, dev)

    row = evaluate(cfg, ds, trained, dev)
    row.update({k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool))})
    return row
