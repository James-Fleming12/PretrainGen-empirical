"""Small MLP / CNN / ResNet / Transformer encoders used across experiments."""

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + (self.short(x) if self.short is not None else x)
        return F.relu(out)


class ResNetish(nn.Module):
    """Small ResNet-style CNN (3 stages, BatchNorm) for the scale study."""

    def __init__(self, in_ch=3, width=32, out_dim=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU())
        self.layer1 = ResBlock(width, width)
        self.layer2 = ResBlock(width, width * 2, stride=2)
        self.layer3 = ResBlock(width * 2, width * 4, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(width * 4, out_dim)
        self.out_dim = out_dim

    def features(self, x):
        h = self.layer3(self.layer2(self.layer1(self.stem(x))))
        return self.proj(self.pool(h).flatten(1))

    def forward(self, x):
        return self.features(x)


class TinyTransformer(nn.Module):
    """Small pre-norm transformer encoder for synthetic sequences."""

    def __init__(self, vocab=16, d=128, depth=2, heads=4, ff=256,
                 max_len=64, out_dim=64):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth)
        self.ln = nn.LayerNorm(d)
        self.proj = nn.Linear(d, out_dim)
        self.out_dim = out_dim
        self.max_len = max_len

    def features(self, x):
        B, L = x.shape
        pos = torch.arange(L, device=x.device)
        h = self.tok(x) + self.pos(pos)[None]
        h = self.enc(h)
        return self.proj(self.ln(h.mean(1)))

    def forward(self, x):
        return self.features(x)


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
