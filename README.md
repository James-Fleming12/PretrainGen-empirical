# PretrainGen-empirical

Empirical testbed for **how different training methods shape generalization** —
both in-distribution (novel-class discovery) and out-of-distribution (input
noise, domain shift, shortcut breaking, label noise) — and for checking which
theoretical quantities (margins, flatness, feature-rank, contrastive geometry)
actually predict generalization in practice.

Theories under test (papers in `/thirdparty`):

| Paper | Core claim | What we measure |
|---|---|---|
| **Margin in Abstract Spaces** (Ashlagi et al., 2026) | Margin-based learnability is dimension-free; thresholds like `R > 3r` (inter-centroid distance vs intra-class radius) govern learnability in any metric space | `sep_ratio` = R/r of learned features; blobs with swept input margin; correlation with outcomes |
| **Muon Learns More Robust and Transferable Features** (Ruan et al., 2026) | Muon → larger logit margins + higher effective rank → robustness & transferability | Muon vs SGD vs AdamW: logit margins, effective rank, noise/domain/NCD outcomes |
| **Generalization Analysis for SupCon under non-IID settings** (Hieu & Ledent, 2025) | SupCon generalization bounds under realistic (non-IID tuple) sampling | SupCon vs alternatives on NCD + label-noise robustness |
| **Generalization Bounds for Robust Contrastive Learning** (Tran et al., 2023) | Contrastive (incl. adversarial) components improve robust supervised loss | SimCLR/SupClR pretraining → robust accuracy under noise & domain shift |
| **Sharp Minima Can Generalize For Deep Nets** (Dinh et al., 2017) | Flatness is reparametrization-dependent → cannot explain generalization by itself | Function-preserving ReLU rescalings; relative sharpness vs outcomes; SAM |

---

## 1. Setup

### 1.1 Methods compared

| Method | Family | Theory link |
|---|---|---|
| `ce` | Cross-entropy baseline | — |
| `ls` | Label smoothing ε=0.1 | confidence/margin regularization |
| `lm` | CosFace-style angular margin (s=30, m=0.35) | margin theory |
| `sam_ce` | Sharpness-Aware Minimization (ρ=0.05) around CE | sharp-minima debate |
| `supcon` | Supervised contrastive pretraining + linear probe | SupCon / rob-con-gen |
| `simclr` | Self-supervised InfoNCE + linear probe | rob-con-gen |
| optimizers | `sgd`, `adamw`, `muon` (Newton–Schulz orthogonalized momentum) on CE | muon-gen |

### 1.2 Synthetic datasets (controllable generative structure)

| Dataset | Construction | Tests |
|---|---|---|
| `blobs_{hard,mid,easy}` | Isotropic Gaussians, inter-centroid distance swept so input R/r ≈ 0.7 / 1.3 / 2.7 | margin-threshold learnability, noise robustness |
| `hier_ncd` | 4 groups × 4 subclasses; train on 2 subclasses/group, **held-out sibling subclasses are the novel classes** | novel-class discovery from group structure |
| `domains_vec` | Shared random embedding + per-domain small warps (Givens rotations, gain, bias); train on 2 domains, test on held-out 3rd | domain generalization |
| `domains_vec_spur` | Same + a "color" channel 90% correlated with class in training domains, **anti-correlated in the test domain** | shortcut learning vs invariant features |
| `shapes` | Rendered 32×32 shapes (4 classes); object hue 80% class-correlated on train domains, **flipped on held-out domain** | shortcut trap with CNNs |

### 1.3 Evaluation battery (per run)

**Outcomes** — ID accuracy; test-time Gaussian-noise robustness (σ ∈ {0,.25,.5,1,2}, summarized as AUC); held-out-domain accuracy; **NCD**: k-means + anchored (seen-centroid-pinned) k-means with Hungarian matching on novel classes, plus few-shot novel linear probe; label-noise retention (train-time η ∈ {0.2, 0.4}).

**Representation geometry** — logit margins (top1−top2, muon-gen); `sep_ratio` (R/r of class centroids, margin-abstract-spaces); effective rank (spectral entropy, muon-gen); alignment/uniformity (Wang & Isola); relative sharpness (max loss increase in a ‖δ‖≤ρ‖w‖ ball, SAM-style).

**Evaluation-wise contrast** — every method is scored under *closed-set accuracy*, *clustering-based discovery*, and *linear-probe transfer* simultaneously, so we can see where evaluation protocols disagree about "better".

---

## 2. How to run

```bash
python scripts/run_experiments.py --quick          # smoke test (~12 runs, seconds)
python scripts/run_experiments.py --grids A B C    # full grid (198 runs, ~2 min on GPU)
python scripts/sharpness_demo.py                   # Dinh et al. rescaling demo
python scripts/analyze.py                          # tables + figures + correlations
```

Grids: **A** = methods × datasets × 3 seeds · **B** = optimizers × datasets · **C** = label-noise sweep.
Raw results: `results/raw/results.jsonl` (one JSON per run; resume-safe).
Outputs: `results/tables/*.md`, `results/figures/*.png`.

Code: `src/data.py` (datasets/corruptions/augmentations), `src/models.py` (MLP/CNN + ReLU-homogeneous rescaling), `src/losses.py`, `src/optim.py` (Muon, SAM), `src/metrics.py` (theory-grounded metrics), `src/train.py` (pipeline).

---

## 3. Results

### 3.1 Main comparison (methods × datasets, mean±std over 3 seeds)

Full table: [`results/tables/table_main.md`](results/tables/table_main.md). Highlights:

**Novel-class discovery (`hier_ncd`)** — clustering accuracy on held-out subclasses:

| method | ncd_km_acc | ncd_anchor_acc | novel_probe_acc | eff_rank | uniformity |
|---|---|---|---|---|---|
| **simclr** | **0.981±0.014** | **0.974±0.018** | **0.981±0.009** | 29.1 | **-2.91** |
| ce | 0.769±0.052 | 0.757±0.047 | 0.913±0.022 | 8.1 | -2.05 |
| lm | 0.771±0.022 | 0.762±0.028 | 0.944±0.018 | 23.0 | -2.46 |
| sam_ce | 0.730±0.064 | 0.718±0.071 | 0.915±0.009 | 9.2 | -2.18 |
| ls | 0.712±0.032 | 0.694±0.031 | 0.941±0.013 | 13.5 | -2.18 |
| supcon | 0.674±0.051 | 0.649±0.048 | 0.854±0.023 | 13.0 | -2.15 |

**Domain shift / shortcut breaking** (held-out domain accuracy; chance: 0.167 vector, 0.25 shapes):

| method | domains_vec | domains_vec_spur | shapes |
|---|---|---|---|
| **simclr** | **0.861±0.062** | **0.712±0.112** | 0.112±0.045 |
| ce | 0.837±0.071 | 0.597±0.088 | 0.061±0.017 |
| sam_ce | 0.841±0.069 | 0.587±0.100 | 0.067±0.007 |
| supcon | 0.826±0.056 | 0.612±0.084 | **0.242±0.150** |
| lm | 0.825±0.069 | 0.604±0.104 | 0.104±0.089 |
| ls | 0.824±0.066 | 0.585±0.093 | 0.058±0.006 |

**Label-noise robustness** (accuracy retention vs clean; full table [`table_labelnoise.md`](results/tables/table_labelnoise.md)):

| dataset | ce | ls | lm | supcon |
|---|---|---|---|---|
| blobs_mid, η=0.4 | 74.2% | 77.0% | 71.0% | **84.2%** |
| hier_ncd, η=0.4 | 85.3% | 86.1% | 71.7% | **91.4%** |

### 3.2 Optimizers (SGD vs AdamW vs Muon on CE)

Full table: [`results/tables/table_optimizers.md`](results/tables/table_optimizers.md).

| dataset | optimizer | id_acc | noise_auc | ncd_km_acc | logit_margin | eff_rank |
|---|---|---|---|---|---|---|
| blobs_mid | sgd | 1.000 | 0.979 | – | 11.5 | 12.7 |
| blobs_mid | adamw | 1.000 | 0.983 | – | 12.9 | 12.8 |
| blobs_mid | **muon** | 1.000 | 0.983 | – | **555.3** | 10.9 |
| hier_ncd | sgd | 1.000 | 0.951 | 0.766 | 10.2 | 7.6 |
| hier_ncd | adamw | 1.000 | 0.953 | 0.748 | 11.7 | 8.6 |
| hier_ncd | **muon** | 1.000 | 0.954 | **0.794** | **105.1** | 8.1 |

### 3.3 Sharpness is not a function-level property (Dinh et al. demo)

ReLu-homogeneous rescalings change the weights but **not the function**. Full table: [`table_sharpness.md`](results/tables/table_sharpness.md).

| dataset | α (rescale) | id_acc | rel. sharpness | logit margin |
|---|---|---|---|---|
| blobs_mid | 0.125 | 0.998 | **94,810,810** | 11.8 |
| blobs_mid | 0.5 | 1.000 | 0.005 | 14.0 |
| blobs_mid | 1.0 | 1.000 | 0.001 | 14.0 |
| blobs_mid | 2.0 | 1.000 | 0.069 | 14.0 |

Sharpness varies by **~8 orders of magnitude** while accuracy and margins are constant. Figure: [`fig_sharpness_rescale.png`](results/figures/fig_sharpness_rescale.png).

### 3.4 Which representation metrics predict which outcomes?

Spearman correlations pooled over all runs (full table: [`table_correlations.md`](results/tables/table_correlations.md); scatter: [`fig_scatter.png`](results/figures/fig_scatter.png)):

| metric ↓ / outcome → | id_acc | noise_auc | domain_acc | ncd_km_acc |
|---|---|---|---|---|
| sep_ratio (R/r, seen classes) | **0.92** | **0.88** | 0.29 | **−0.68** |
| sep_ratio_novel (novel classes) | −0.52 | −0.58 | – | **+0.74** |
| logit_margin | 0.48 | 0.53 | 0.50 | −0.29 |
| effective_rank | −0.13 | 0.01 | **0.77** | **0.67** |
| uniformity (lower = more uniform) | 0.34 | 0.18 | **−0.82** | **−0.62** |

Noise-robustness curves per method: [`fig_noise_curves.png`](results/figures/fig_noise_curves.png).

---

## 4. Main takeaways

1. **Self-supervised features discover novel classes best; label-supervised contrastive is worst.** On `hier_ncd`, SimCLR (never saw a label) reaches 0.98 NCD accuracy vs 0.67–0.77 for all supervised methods — and SupCon is the *worst* (0.674). SupCon optimizes seen-class separation, which does not preserve the group structure discovery needs. This is a concrete gap in the SupCon-for-NCD story.

2. **"Good ID representations" and "good discovery representations" are different geometric objects.** Seen-class `sep_ratio` predicts ID accuracy (ρ=0.92) and noise robustness (ρ=0.88) but *anti*-predicts NCD accuracy (ρ=−0.68). The same quantity measured on novel classes flips sign (ρ=+0.74). Margin-style metrics must be evaluated on the population you're generalizing to.

3. **Bigger margins ≠ more robust, once you leave the ID setting.** The angular-margin model (`lm`) has the largest logit margins of any loss on blobs/hier, yet degrades *fastest* under input noise (see noise curves). Pooled correlations (margin vs noise_auc ρ=0.53) are driven by dataset difficulty, not a causal within-dataset protection — a Simpson's-paradox trap for margin-based evaluation.

4. **Effective rank + uniformity are the best transfer predictors.** Domain transfer tracks effective rank (ρ=0.77) and uniformity (ρ=−0.82, i.e. more uniform → better), consistent with muon-gen's transferability mechanism and Wang–Isola geometry. SimCLR wins every domain-shift/shortcut setting except the shapes trap, where SupCon's label supervision partially escapes the color shortcut (0.242 vs 0.06 for CE).

5. **Muon's margin mechanism replicates; its downstream advantage mostly doesn't (at this scale).** Muon produces 8–40× larger logit margins than SGD/AdamW — exactly as muon-gen predicts — but outcomes are at parity except a modest NCD gain (0.794 vs 0.748–0.766). Its effective rank is *not* higher here, contradicting the paper's second mechanism in the small-MLP regime: margin inflation without rank/diversity gains appears insufficient for transfer benefits.

6. **Flatness cannot explain generalization — demonstrated, not just argued.** Function-preserving rescalings move relative sharpness across 8 orders of magnitude with identical accuracy/margins. Empirically, SAM ≈ CE on blobs and is *worse* than CE under noise on shapes (AUC 0.38 vs 0.51): optimizing the sharpness proxy did not buy robustness.

7. **Contrastive losses are the most label-noise-tolerant.** SupCon retains 84–91% accuracy at η=0.4 despite consuming corrupted positives (its positive-sampling robustness may connect to the non-IID tuple analysis of supcon-gen); label smoothing is the best cheap fix among discriminative losses (77–86%); angular margin is the most brittle (71%).

8. **Evaluation protocol changes the leaderboard.** On `hier_ncd`, few-shot novel probing ranks `lm` (0.944) above `ce` (0.913), while k-means discovery ranks them equal; closed-set ID accuracy saturates at 1.0 everywhere and separates nothing. Any single-protocol conclusion about "generalization" is protocol-dependent — the battery approach is necessary.

---

## 5. Caveats & threats to validity

- **Scale**: MLPs on ≤4k samples, tiny CNNs on ~4k images; conclusions are about *mechanisms*, not SOTA benchmarks. Muon in particular is known to shine at larger scale/transformers.
- **3 seeds**: several effects (e.g. SupCon domain_acc 0.242±0.150, CE margin 193±272 instability on blobs_mid) have large variance — treat as hypotheses to re-run with more seeds (`--seeds 0 1 2 3 4 5`).
- **Hyperparameters** are shared per family (one LR per optimizer class, fixed ρ/temperature/margin); per-method tuning could shift rankings, though pilot sweeps suggested the ordering is stable.
- **NCD protocol** is representation-probing (k-means/anchored-k-means), not full NCD pipelines (e.g. GCD/SCAN with self-labeling); conclusions apply to the representation substrate those pipelines build on.
- Sharpness is computed with a finite-step ascent estimate (8 steps, relative ball ρ=0.01‖w‖); absolute values are estimator-dependent, but the rescaling *ratio* is exact.

## 6. Next steps

- [ ] More seeds + seed-vs-outcome variance decomposition
- [ ] Adversarial (PGD) robustness to complete the rob-con-gen comparison; adversarial contrastive variant
- [ ] Scale study: wider/deeper MLPs, ResNet-ish CNN on shapes at 64×64, transformer on synthetic sequences for Muon
- [ ] NCD with self-labeling (SCAN-style) on top of each encoder
- [ ] Spurious-correlation sweep (ρ ∈ {0.5, 0.7, 0.9, 0.99}) to find where each method's shortcut reliance kicks in
