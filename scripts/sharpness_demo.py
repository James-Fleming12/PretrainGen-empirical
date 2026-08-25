"""Dinh et al. (2017) reparametrization demonstration.

Trains CE models, then applies ReLU-homogeneous rescalings that leave the
input-output function EXACTLY unchanged while changing weight-space geometry.
If flatness explained generalization, all rows should differ in outcomes;
instead only sharpness moves.
"""

import argparse
import os
import sys

import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import metrics as M
from src.models import rescale_relu_net
from src.train import make_full_dataset, train_discriminative
from src.utils import seed_everything, get_device

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results", "raw", "sharpness_demo.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["blobs_mid", "shapes"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--alphas", nargs="+", type=float,
                    default=[0.125, 0.25, 0.5, 1.0, 2.0])
    args = ap.parse_args()

    dev = get_device()
    rows = []
    for dsname in args.datasets:
        for seed in args.seeds:
            seed_everything(seed)
            ds = make_full_dataset(dsname, seed)
            cfg = dict(dataset=dsname, seed=seed, method="ce",
                       arch=ds["meta"].get("arch", "mlp"),
                       lr=2e-3 if ds["meta"].get("arch") == "cnn" else 1e-3,
                       wd=1e-4, batch_size=128, epochs=40)
            trained = train_discriminative(cfg, ds, dev)
            net = trained["net"]

            x_te = torch.as_tensor(ds["x_test"], device=dev)
            y_te = torch.as_tensor(ds["y_test"], device=dev, dtype=torch.long)
            sub = torch.randperm(len(x_te), device=x_te.device)[:1024]
            x_sub, y_sub = x_te[sub], y_te[sub]

            # apply uniform scalings to copies of the trained solution
            import copy
            for i, alpha in enumerate(args.alphas):
                net_c = __import__("copy").deepcopy(net).to(dev)
                n_inner = sum(1 for m in net_c.modules()
                              if isinstance(m, torch.nn.Linear)) - 1
                rescale_relu_net(net_c, [alpha] * n_inner)
                loss_fn = lambda o, yy: F.cross_entropy(o, yy)
                row = {
                    "dataset": dsname, "seed": seed, "alpha": alpha,
                    "id_acc": M.accuracy(net_c, x_te, y_te),
                    "sharpness_rel": M.sharpness(net_c, x_sub, y_sub, loss_fn,
                                                 rho=1e-2, steps=8),
                    "weight_norm": float(torch.sqrt(sum((p ** 2).sum()
                                                        for p in net_c.parameters())).item()),
                }
                row.update(M.logit_margins(net_c, x_sub, y_sub))
                rows.append(row)
                print(f"{dsname} seed{seed} alpha={alpha}: "
                      f"acc={row['id_acc']:.4f} sharp={row['sharpness_rel']:.4f} "
                      f"|w|={row['weight_norm']:.1f} margin={row['logit_margin_mean']:.2f}",
                      flush=True)

    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
