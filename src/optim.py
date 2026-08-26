"""Optimizers: Muon (Newton-Schulz orthogonalized momentum) + SAM wrapper.

Muon follows Jordan et al. 2024: momentum SGD on hidden weight matrices whose
updates are orthogonalized via a Newton-Schulz iteration; non-matrix params
(biases, final head) fall back to AdamW. Ruan et al. (2026) argue this yields
larger logit margins and higher effective rank.
"""

import torch
from torch.optim.optimizer import Optimizer


@torch.no_grad()
def newton_schulz(G, steps=5, eps=1e-7):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    X = X / (X.norm() + eps)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True,
                 ns_steps=5, weight_decay=0.0):
        super().__init__(list(params), dict(lr=lr, momentum=momentum,
                                            nesterov=nesterov,
                                            ns_steps=ns_steps,
                                            weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, mom, nesterov = group["lr"], group["momentum"], group["nesterov"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                m.mul_(mom).add_(p.grad)
                upd = p.grad.lerp_(m, mom) if nesterov else m
                if p.ndim >= 2:
                    u = newton_schulz(upd.reshape(upd.shape[0], -1)).reshape(p.shape)
                else:
                    u = upd
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(u, alpha=-lr)


def make_muon_optimizer(model, muon_lr=0.02, adam_lr=1e-3, wd=1e-4):
    """Muon for 2D+ hidden weights, AdamW for biases/heads/embeddings/last layer."""
    import torch.nn as nn
    last_linear = None
    embedding_params = set()
    for m in model.modules():
        if isinstance(m, nn.Linear):
            last_linear = m
        if isinstance(m, nn.Embedding):
            embedding_params.add(m.weight.data_ptr())
    muon_params, adam_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = last_linear is not None and p.data_ptr() == last_linear.weight.data_ptr()
        if p.ndim >= 2 and not is_head and p.data_ptr() not in embedding_params:
            muon_params.append(p)
        else:
            adam_params.append(p)
    return Muon(muon_params, lr=muon_lr, weight_decay=wd), \
        torch.optim.AdamW(adam_params, lr=adam_lr, weight_decay=wd)


class SAM:
    """Sharpness-Aware Minimization wrapper around any base optimizer."""

    def __init__(self, base_optimizer_factory, model, rho=0.05, **kw):
        self.model = model
        self.rho = rho
        self.base = base_optimizer_factory(model, **kw)
        self.param_groups = self.base.param_groups

    @torch.no_grad()
    def first_step(self):
        grad_norm = torch._foreach_norm(
            [p.grad for g in self.base.param_groups for p in g["params"]
             if p.grad is not None])
        gn = torch.sqrt(sum((g ** 2).sum() for g in
                            [p.grad for g in self.base.param_groups
                             for p in g["params"] if p.grad is not None]))
        scale = self.rho / (gn + 1e-12)
        self._e_w = {}
        for g in self.base.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                e = p.grad * scale.to(p)
                p.add_(e)
                self._e_w[p] = e

    @torch.no_grad()
    def second_step(self):
        for p, e in self._e_w.items():
            p.sub_(e)
        self.base.step()

    def zero_grad(self):
        self.base.zero_grad()

    def step(self, closure=None):  # compatibility no-op; use two-step API
        pass


OPTIMIZERS = ["sgd", "adamw", "muon"]


def make_optimizer(name, model, lr=1e-3, wd=1e-4, sam_rho=None, extra_params=None):
    """Returns either an optimizer or SAM-wrapped optimizer."""
    if name == "muon":
        opt_a, opt_b = make_muon_optimizer(model, muon_lr=lr * 20, adam_lr=lr, wd=wd)
        if extra_params:
            opt_b.add_param_group(dict(params=list(extra_params), lr=lr,
                                       weight_decay=wd))

        class _Pair:
            def __init__(self, opts):
                self.opts = opts
                self.param_groups = sum((o.param_groups for o in opts), [])

            def step(self):
                for o in self.opts:
                    o.step()

            def zero_grad(self):
                for o in self.opts:
                    o.zero_grad()

        return _Pair([opt_a, opt_b])

    def factory(m, **_):
        params = list(m.parameters()) + list(extra_params or [])
        if name == "sgd":
            return torch.optim.SGD(params, lr=lr * 30, momentum=0.9, weight_decay=wd)
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)

    if sam_rho:
        return SAM(factory, model, rho=sam_rho)
    return factory(model)
