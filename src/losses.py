"""Losses: CE, label smoothing, angular margin (CosFace-style), SupCon, SimCLR."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def ce_loss(logits, y, label_smoothing=0.0):
    return F.cross_entropy(logits, y, label_smoothing=label_smoothing)


class CosFaceLoss(nn.Module):
    """Large-margin softmax on normalized features (margin theory)."""

    def __init__(self, n_classes, feat_dim, s=16.0, m=0.35):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_classes, feat_dim) * 0.02)
        self.s, self.m = s, m

    def forward(self, z, y):
        z = F.normalize(z, dim=1)
        w = F.normalize(self.W, dim=1)
        logits = self.s * (z @ w.t())
        one_hot = F.one_hot(y, logits.size(1)).float()
        logits = logits - self.m * one_hot * self.s
        return F.cross_entropy(logits, y)


def supcon_loss(z, labels, temperature=0.1):
    """Supervised contrastive loss (Khosla et al.), L2-normalized features."""
    z = F.normalize(z, dim=1)
    sim = z @ z.t() / temperature
    B = z.size(0)
    eye = torch.eye(B, device=z.device, dtype=torch.bool)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
    sim.masked_fill_(eye, float("-inf"))
    loss = -pos_mask.float() * F.log_softmax(sim, dim=1)
    return loss.sum() / pos_mask.float().sum().clamp(min=1)


def simclr_loss(z1, z2, temperature=0.2):
    """InfoNCE over the 2B augmented views."""
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    sim = z @ z.t() / temperature
    B = z1.size(0)
    eye = torch.eye(2 * B, device=z.device, dtype=torch.bool)
    pos = torch.zeros_like(eye)
    pos[:B, B:] = torch.eye(B, dtype=torch.bool)
    pos[B:, :B] = torch.eye(B, dtype=torch.bool)
    sim.masked_fill_(eye, float("-inf"))
    loss = -pos.float() * F.log_softmax(sim, dim=1)
    return loss.sum() / pos.float().sum()


def acl_loss(z_benign, z_adv, temperature=0.2, beta=1.0):
    """Adversarial contrastive loss (rob-con-gen): InfoNCE between benign and
    adversarial views, plus a global benign<->adversarial feature divergence
    penalty that encourages a single representation to cover both."""
    nce = simclr_loss(z_benign, z_adv, temperature=temperature)
    div = (F.normalize(z_benign, dim=1) - F.normalize(z_adv, dim=1)) \
        .pow(2).sum(1).mean()
    return nce + beta * div
