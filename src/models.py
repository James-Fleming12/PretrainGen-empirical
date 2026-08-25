"""Small MLP / CNN encoders used across experiments."""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Plain ReLU MLP. forward returns final output; features() returns penultimate."""

    def __init__(self, in_dim, hidden=(256, 256), out_dim=64):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, out_dim)
        self.out_dim = out_dim

    def features(self, x):
        return self.head(self.body(x))

    def forward(self, x):
        return self.features(x)


class SmallCNN(nn.Module):
    def __init__(self, in_ch=3, hidden=64, out_dim=64, n_classes=None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden, hidden * 2, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(hidden * 2, hidden * 4, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(hidden * 4, out_dim)
        self.out_dim = out_dim
        self.classifier = (nn.Linear(out_dim, n_classes) if n_classes else None)

    def features(self, x):
        return self.proj(self.net(x).flatten(1))

    def forward(self, x):
        z = self.features(x)
        return self.classifier(z) if self.classifier is not None else z


def rescale_relu_net(model, alphas):
    """ReLU-homogeneous rescaling preserving the input-output function.

    Internal layer i: W_i <- a_i W_i, b_i <- a_i b_i.
    Final linear: W_L <- W_L / prod(a_i)  (bias unchanged).
    This is the reparametrization trick of Dinh et al. (2017): sharpness
    changes arbitrarily while function and generalization stay identical.
    """
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert len(linears) >= 2
    inner, last = linears[:-1], linears[-1]
    prod = 1.0
    for lin, a in zip(inner, alphas):
        with torch.no_grad():
            lin.weight.mul_(a)
            if lin.bias is not None:
                lin.bias.mul_(a)
        prod *= a
    with torch.no_grad():
        last.weight.div_(prod)
