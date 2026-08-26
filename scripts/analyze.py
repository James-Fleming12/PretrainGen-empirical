"""Aggregate results.csv into markdown tables + figures + correlations.

Outputs (results/tables/, results/figures/):
  table_main.md          methods x datasets comparison
  table_optimizers.md    SGD vs AdamW vs Muon
  table_labelnoise.md    train-time label-noise robustness
  table_sharpness.md     rescaling demo (from sharpness_demo.csv)
  table_correlations.md  representation metrics vs generalization outcomes
  fig_noise_curves.png   robustness curves per method/dataset
  fig_scatter.png        margin / eff-rank / sep-ratio vs generalization
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")

DS_ORDER = ["blobs_hard", "blobs_mid", "blobs_easy", "hier_ncd",
            "domains_vec", "domains_vec_spur", "shapes", "shapes64", "seq"]
METHOD_ORDER = ["ce", "ls", "lm", "sam_ce", "supcon", "simclr", "adv_ce", "acl"]

COLS = ["id_acc", "noise_auc", "domain_acc",
        "ncd_km_acc", "ncd_anchor_acc", "novel_probe_acc", "ncd_sl_acc",
        "adv_auc",
        "logit_margin_mean", "sep_ratio", "eff_rank", "uniformity"]


def fmt(m, s):
    if np.isnan(m):
        return "-"
    if np.isnan(s) or s == 0:
        return f"{m:.3f}"
    return f"{m:.3f}±{s:.3f}"


def agg_table(df, group_cols):
    rows = []
    for keys, sub in df.groupby(group_cols):
        row = dict(zip(group_cols if isinstance(group_cols, list) else [group_cols], keys))
        for c in COLS:
            if c in sub:
                row[c] = fmt(sub[c].mean(), sub[c].std())
                row[c + "_n"] = len(sub)
        rows.append(row)
    return pd.DataFrame(rows)


def save_md(df, path, float_fmt=None):
    with open(path, "w") as f:
        f.write(df.to_markdown(index=False, floatfmt=float_fmt or ".3f"))
    print("wrote", path)


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    df = pd.read_json(os.path.join(RAW, "results.jsonl"), lines=True)
    df["optimizer"] = df.get("optimizer", "adamw").fillna("adamw")
    df["label_noise"] = df.get("label_noise", 0.0).fillna(0.0)
    df["grid"] = df.get("grid", "A").fillna("A") if "grid" in df.columns else "A"

    main_df = df[(df["label_noise"] == 0)]

    # ---------------- Table 1: methods x datasets -------------------------
    t1 = agg_table(main_df[main_df["grid"].isin(["A"])], ["dataset", "method"])
    t1["dataset"] = pd.Categorical(t1["dataset"], DS_ORDER)
    t1["method"] = pd.Categorical(t1["method"], METHOD_ORDER)
    t1 = t1.sort_values(["dataset", "method"])
    show = [c for c in ["dataset", "method"] +
            [c for c in COLS if c in t1.columns] if c in t1.columns]
    save_md(t1[show], os.path.join(TAB, "table_main.md"))

    # ---------------- Table 2: optimizers ---------------------------------
    tb = main_df[(main_df["grid"].isin(["A", "B"]))]
    tb = tb[tb["method"] == "ce"] if "method" in tb else tb
    if len(tb):
        t2 = agg_table(tb, ["dataset", "optimizer"])
        t2["dataset"] = pd.Categorical(t2["dataset"], DS_ORDER)
        t2 = t2.sort_values(["dataset", "optimizer"])
        show = [c for c in ["dataset", "optimizer"] +
                [c for c in COLS if c in t2.columns] if c in t2.columns]
        save_md(t2[show], os.path.join(TAB, "table_optimizers.md"))

    # ---------------- Table 3: label noise --------------------------------
    tc = df[df["label_noise"] > 0]
    if len(tc):
        piv_rows = []
        for (d, m), sub in tc.groupby(["dataset", "method"]):
            row = {"dataset": d, "method": m}
            base = df[(df["dataset"] == d) & (df["method"] == m) &
                      (df["label_noise"] == 0)]
            row["acc_clean(η=0)"] = fmt(base["id_acc"].mean(),
                                        base["id_acc"].std() if len(base) > 1 else np.nan)
            for eta, g in sub.groupby("label_noise"):
                row[f"acc(η={eta})"] = fmt(g["id_acc"].mean(), g["id_acc"].std())
                row[f"retention(η={eta})"] = (
                    f"{100 * g['id_acc'].mean() / max(base['id_acc'].mean(), 1e-9):.1f}%"
                    if len(base) else "-")
            piv_rows.append(row)
        save_md(pd.DataFrame(piv_rows).sort_values(["dataset", "method"]),
                os.path.join(TAB, "table_labelnoise.md"))

    # ---------------- Table 4: sharpness demo -----------------------------
    sd_path = os.path.join(RAW, "sharpness_demo.csv")
    if os.path.exists(sd_path):
        sd = pd.read_csv(sd_path)
        t4 = sd.groupby(["dataset", "alpha"]).agg(
            id_acc=("id_acc", "mean"),
            sharpness_rel=("sharpness_rel", "mean"),
            logit_margin_mean=("logit_margin_mean", "mean"),
            weight_norm=("weight_norm", "mean"),
        ).reset_index()
        save_md(t4.round(4), os.path.join(TAB, "table_sharpness.md"))

        # figure: sharpness vs alpha per dataset
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for d, g in sd.groupby("dataset"):
            gg = g.groupby("alpha").mean(numeric_only=True)
            ax.plot(gg.index, gg["sharpness_rel"], marker="o", label=d)
        ax.set_xlabel("rescaling factor α (function unchanged)")
        ax.set_ylabel("relative sharpness ρ(w)")
        ax.set_yscale("log")
        ax.set_title("Sharpness is reparametrization-dependent\n(Dinh et al. 2017)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig_sharpness_rescale.png"), dpi=150)
        plt.close(fig)

    # ---------------- Table 5: adversarial robustness (iteration 1) -------
    ta = main_df[main_df["grid"] == "ADV"]
    if len(ta):
        eps_cols = sorted([c for c in ta.columns if c.startswith("adv_acc_eps")],
                          key=lambda c: float(c.replace("adv_acc_eps", "")))
        t5 = agg_table(ta, ["dataset", "method"])
        t5["dataset"] = pd.Categorical(t5["dataset"], DS_ORDER)
        t5["method"] = pd.Categorical(t5["method"], METHOD_ORDER)
        t5 = t5.sort_values(["dataset", "method"])
        show = [c for c in ["dataset", "method", "id_acc", "adv_auc"] + eps_cols
                if c in t5.columns]
        save_md(t5[show], os.path.join(TAB, "table_adv.md"))

    # ---------------- Table 6: scale study (iteration 2) -------------------
    ts = main_df[main_df["grid"] == "D"]
    if len(ts):
        t6 = agg_table(ts, ["variant", "dataset", "optimizer"])
        variant_order = ["mlp_wide", "mlp_deep", "resnet64", "transformer"]
        order = {v: i for i, v in enumerate(variant_order)}
        t6 = t6.sort_values("variant", key=lambda s: s.map(order))
        show = [c for c in ["variant", "dataset", "optimizer", "id_acc",
                            "noise_auc", "domain_acc", "ncd_km_acc",
                            "logit_margin_mean", "eff_rank"] if c in t6.columns]
        save_md(t6[show], os.path.join(TAB, "table_scale.md"))

    # ---------------- Table 7: self-labeling NCD (iteration 3) -------------
    tg = main_df[main_df["grid"] == "S"]
    if len(tg):
        t7 = agg_table(tg, ["method"])
        t7["method"] = pd.Categorical(t7["method"], METHOD_ORDER)
        t7 = t7.sort_values("method")
        show = [c for c in ["method", "ncd_km_acc", "ncd_anchor_acc",
                            "ncd_sl_init", "ncd_sl_acc", "ncd_sl_conf",
                            "novel_probe_acc", "eff_rank"] if c in t7.columns]
        save_md(t7[show], os.path.join(TAB, "table_selflabel.md"))

    # ---------------- Correlations: rep metrics vs outcomes ---------------
    metric_cols = ["logit_margin_mean", "true_margin_mean", "sep_ratio",
                   "sep_ratio_novel", "eff_rank", "eff_rank_novel", "uniformity"]
    outcome_cols = ["id_acc", "noise_auc", "domain_acc",
                    "ncd_km_acc", "novel_probe_acc", "ncd_sl_acc", "adv_auc"]
    pairs = []
    pool = df.copy()
    for a in metric_cols:
        for b in outcome_cols:
            if a in pool.columns and b in pool.columns:
                sub = pool[[a, b]].dropna()
                if len(sub) >= 8 and sub[a].nunique() > 2:
                    rho, p = stats.spearmanr(sub[a], sub[b])
                    pairs.append({"representation_metric": a, "outcome": b,
                                  "n": len(sub),
                                  "spearman_rho": round(rho, 3),
                                  "p_value": round(p, 4)})
    if pairs:
        pc = pd.DataFrame(pairs)
        save_md(pc, os.path.join(TAB, "table_correlations.md"))
        # scatter matrix of the strongest pairs
        top = pc.reindex(pc["spearman_rho"].abs().sort_values(ascending=False).index).head(9)
        fig, axes = plt.subplots(3, 3, figsize=(11, 9))
        for ax, (_, r) in zip(axes.flat, top.iterrows()):
            sub = pool[[r["representation_metric"], r["outcome"]]].dropna()
            for mth, gm in sub.groupby(pool.loc[sub.index, "method"]):
                ax.scatter(gm.iloc[:, 0], gm.iloc[:, 1], s=14,
                           alpha=0.7, label=str(mth))
            ax.set_xlabel(r["representation_metric"])
            ax.set_ylabel(r["outcome"])
            ax.set_title(f"ρ={r['spearman_rho']:.2f} (p={r['p_value']:.3f})",
                         fontsize=9)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle("Representation geometry vs generalization outcomes")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig_scatter.png"), dpi=150)
        plt.close(fig)

    # ---------------- Figure: noise robustness curves ---------------------
    sigma_cols = sorted([c for c in df.columns if c.startswith("acc_noise")],
                        key=lambda c: float(c.replace("acc_noise", "")))
    if sigma_cols:
        ds_show = [d for d in ["blobs_mid", "hier_ncd", "shapes"] if d in set(df["dataset"])]
        fig, axes = plt.subplots(1, len(ds_show),
                                 figsize=(4.2 * len(ds_show), 3.6),
                                 squeeze=False)
        sigmas = [float(c.replace("acc_noise", "")) for c in sigma_cols]
        for ax, d in zip(axes[0], ds_show):
            for m in METHOD_ORDER:
                g = df[(df["dataset"] == d) & (df["method"] == m)]
                if not len(g):
                    continue
                mu = g[sigma_cols].mean()
                se = g[sigma_cols].std() / max(np.sqrt(len(g)), 1)
                ax.plot(sigmas, mu, marker="o", ms=3, label=m)
                ax.fill_between(sigmas, mu - se, mu + se, alpha=0.15)
            ax.set_title(d)
            ax.set_xlabel("test-time Gaussian noise σ")
            ax.set_ylabel("accuracy")
            ax.set_ylim(bottom=0)
        axes[0][-1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig_noise_curves.png"), dpi=150)
        plt.close(fig)

    print("analysis complete")


if __name__ == "__main__":
    main()
