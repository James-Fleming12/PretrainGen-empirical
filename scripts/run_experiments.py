"""Experiment runner.

Grids:
   A  methods x datasets          (main comparison: ce, ls, lm, sam_ce, supcon, simclr)
   B  optimizers x datasets       (sgd vs adamw vs muon on CE)
   C  label-noise robustness      (train-time label corruption)
   ADV  adversarial (iteration 1)  PGD eval for all methods + adv_ce / acl training
   D    scale study (iteration 2)  wide/deep MLPs, ResNet@64x64, transformer on seq x optimizers
   S    self-labeling NCD (iter 3) SCAN-style refinement on hier_ncd x methods

Usage:
   python scripts/run_experiments.py --grids A B C            # full run
   python scripts/run_experiments.py --quick                  # smoke test
   python scripts/run_experiments.py --grids A --seeds 0 1    # partial
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train import run_config

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results", "raw", "results.jsonl")

METHODS = ["ce", "ls", "lm", "sam_ce", "supcon", "simclr"]
METHODS_ADV = METHODS + ["adv_ce", "acl"]
DATASETS_A = ["blobs_hard", "blobs_mid", "blobs_easy",
              "hier_ncd", "domains_vec", "domains_vec_spur", "shapes"]
DATASETS_B = ["blobs_mid", "hier_ncd", "domains_vec_spur", "shapes"]
OPTIMIZERS = ["sgd", "adamw", "muon"]
NOISE_METHODS = ["ce", "ls", "lm", "supcon"]

EPOCHS = {"mlp": 40, "cnn": 12, "resnet": 15, "transformer": 20}
CONTRASTIVE_EPOCHS = {"mlp": 60, "cnn": 20, "resnet": 25, "transformer": 30}
ADV_EPS_EVAL = [0.25, 0.5, 1.0]

# iteration 2 (scale): variant -> datasets, architecture overrides
SCALE_VARIANTS = [
    ("mlp_wide", ["blobs_mid", "hier_ncd", "domains_vec_spur"],
     {"arch": "mlp", "hidden": [512, 512]}),
    ("mlp_deep", ["blobs_mid", "hier_ncd", "domains_vec_spur"],
     {"arch": "mlp", "hidden": [256, 256, 256, 256]}),
    ("resnet64", ["shapes64"], {"arch": "resnet"}),
    ("transformer", ["seq"], {"arch": "transformer"}),
]

ARCH_BY_DATASET = {"shapes": "cnn", "shapes64": "resnet", "seq": "transformer"}


def base_cfg(dataset, seed):
    arch = ARCH_BY_DATASET.get(dataset, "mlp")
    return {
        "dataset": dataset, "seed": seed, "arch": arch,
        "epochs": EPOCHS[arch],
        "lr": 5e-4 if arch == "transformer" else (2e-3 if arch == "cnn" else 1e-3),
        "wd": 1e-4,
        "batch_size": 128 if arch in ("cnn", "resnet", "transformer") else 256,
    }


def method_cfg(base, method):
    cfg = dict(base)
    cfg["method"] = method
    if method == "sam_ce":
        cfg["sam_rho"] = base.get("sam_rho", 0.05)
    if method in ("supcon", "simclr", "acl"):
        cfg["epochs"] = CONTRASTIVE_EPOCHS[base["arch"]]
        cfg["temp"] = 0.1 if method == "supcon" else 0.2
    return cfg


def build_grid(grids, seeds, quick=False):
    jobs = []
    if quick:
        seeds = [0]
        ds = ["blobs_mid", "hier_ncd"]
        for d in ds:
            for m in METHODS:
                c = method_cfg(base_cfg(d, 0), m)
                c["epochs"] = max(3, EPOCHS[c["arch"]] // 8)
                c["quick"] = True
                jobs.append(c)
        return jobs

    if "A" in grids:
        for d in DATASETS_A:
            for s in seeds:
                for m in METHODS:
                    jobs.append({**method_cfg(base_cfg(d, s), m), "grid": "A"})
    if "B" in grids:
        for d in DATASETS_B:
            for s in seeds:
                for o in OPTIMIZERS:
                    c = method_cfg(base_cfg(d, s), "ce")
                    c["optimizer"] = o
                    if o == "muon":
                        c["lr"] = 5e-4  # muon lr scaled internally (x20)
                    if o == "adamw":
                        continue  # already covered by grid A
                    jobs.append({**c, "grid": "B"})
    if "C" in grids:
        for d in ["blobs_mid", "hier_ncd"]:
            for s in seeds:
                for m in NOISE_METHODS:
                    for noise in [0.2, 0.4]:
                        c = method_cfg(base_cfg(d, s), m)
                        c["label_noise"] = noise
                        c["grid"] = "C"
                        jobs.append(c)
    if "ADV" in grids:
        for d in DATASETS_A:
            for s in seeds:
                for m in METHODS_ADV:
                    c = method_cfg(base_cfg(d, s), m)
                    c["adv_eps_list"] = ADV_EPS_EVAL
                    if m in ("adv_ce", "acl"):
                        c["adv_eps"] = 0.5  # train-time attack radius
                    c["grid"] = "ADV"
                    jobs.append(c)
    if "D" in grids:
        for variant, dss, over in SCALE_VARIANTS:
            for d in dss:
                for s in seeds:
                    for o in OPTIMIZERS:
                        c = method_cfg({**base_cfg(d, s), **over}, "ce")
                        c["optimizer"] = o
                        if o == "muon":
                            c["lr"] = min(c["lr"], 5e-4)
                        c["grid"] = "D"
                        c["variant"] = variant
                        jobs.append(c)
    if "S" in grids:
        for s in seeds:
            for m in METHODS:
                c = method_cfg(base_cfg("hier_ncd_hard", s), m)
                c["selflabel"] = True
                c["grid"] = "S"
                jobs.append(c)
    return jobs


def load_done():
    if os.path.exists(RESULTS):
        done = set()
        with open(RESULTS) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["dataset"], r["method"],
                          r.get("optimizer", "adamw"), r["seed"],
                          float(r.get("label_noise", 0.0) or 0.0),
                          r.get("grid", "A")))
        return done
    return set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", nargs="+", default=["A"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    jobs = build_grid(args.grids, args.seeds, quick=args.quick)
    done = load_done() if not args.quick else set()

    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    n_new = 0
    t_start = time.time()
    for i, cfg in enumerate(jobs):
        key = (cfg["dataset"], cfg["method"], cfg.get("optimizer", "adamw"),
               cfg["seed"], cfg.get("label_noise", 0.0), cfg.get("grid", "A"))
        if key in done:
            continue

        t0 = time.time()
        try:
            row = run_config(cfg)
        except Exception as e:
            print(f"[{i+1}/{len(jobs)}] FAIL {key}: {type(e).__name__}: {e}",
                  flush=True)
            continue
        row["optimizer"] = cfg.get("optimizer", "adamw")
        row["label_noise"] = cfg.get("label_noise", 0.0)
        row["grid"] = cfg.get("grid", "A")
        row["wall_s"] = round(time.time() - t0, 2)

        with open(RESULTS, "a") as f:
            f.write(json.dumps({k: (round(v, 6) if isinstance(v, float) else v)
                                for k, v in row.items()}) + "\n")
        n_new += 1
        print(f"[{i+1}/{len(jobs)}] {cfg['dataset']:18s} {cfg['method']:7s} "
              f"{row['optimizer']:6s} seed{cfg['seed']} "
              f"id_acc={row['id_acc']:.3f} ({row['wall_s']:.0f}s)", flush=True)

    print(f"\nDone: {n_new} new runs in {(time.time()-t_start)/60:.1f} min "
          f"-> {RESULTS}")


if __name__ == "__main__":
    main()
