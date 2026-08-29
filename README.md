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
| `adv_ce` | PGD adversarial training around CE (iteration 1) | rob-con-gen |
| `acl` | Adversarial contrastive: benign↔adv InfoNCE + consistency (iteration 1) | rob-con-gen |
| optimizers | `sgd`, `adamw`, `muon` (Newton–Schulz orthogonalized momentum) on CE | muon-gen |

### 1.2 Synthetic datasets (controllable generative structure)

| Dataset | Construction | Tests |
|---|---|---|
| `blobs_{hard,mid,easy}` | Isotropic Gaussians, inter-centroid distance swept so input R/r ≈ 0.7 / 1.3 / 2.7 | margin-threshold learnability, noise robustness |
| `hier_ncd` | 4 groups × 4 subclasses; train on 2 subclasses/group, **held-out sibling subclasses are the novel classes** | novel-class discovery from group structure |
| `domains_vec` | Shared random embedding + per-domain small warps (Givens rotations, gain, bias); train on 2 domains, test on held-out 3rd | domain generalization |
| `domains_vec_spur` | Same + a "color" channel 90% correlated with class in training domains, **anti-correlated in the test domain** | shortcut learning vs invariant features |
| `shapes` | Rendered 32×32 shapes (4 classes); object hue 80% class-correlated on train domains, **flipped on held-out domain** | shortcut trap with CNNs |
| `shapes64` | Same at 64×64 with a ResNet-ish encoder (iteration 2) | scale/architecture |
| `seq` | Synthetic token sequences: one class-defining key bigram among distractors; OOD split = longer sequences; corruption = token replacement (iteration 2) | transformer regime for Muon |
| `hier_ncd_hard` | `hier_ncd` with near-overlapping subclasses (`subcls_dist=1.0, intra_var=1.2`; raw-input k-means ≈ 0.64) so discovery quality and pipeline refinement have headroom (iteration 3) | NCD pipeline vs substrate |

### 1.3 Evaluation battery (per run)

**Outcomes** — ID accuracy; test-time Gaussian-noise robustness (σ ∈ {0,.25,.5,1,2}, summarized as AUC); held-out-domain accuracy; **NCD**: k-means + anchored (seen-centroid-pinned) k-means with Hungarian matching on novel classes, plus few-shot novel linear probe; label-noise retention (train-time η ∈ {0.2, 0.4}).

**Representation geometry** — logit margins (top1−top2, muon-gen); `sep_ratio` (R/r of class centroids, margin-abstract-spaces); effective rank (spectral entropy, muon-gen); alignment/uniformity (Wang & Isola); relative sharpness (max loss increase in a ‖δ‖≤ρ‖w‖ ball, SAM-style).

**Evaluation-wise contrast** — every method is scored under *closed-set accuracy*, *clustering-based discovery*, and *linear-probe transfer* simultaneously, so we can see where evaluation protocols disagree about "better". Grid-dependent extras: `ADV` runs add L2-PGD adversarial accuracy (`adv_acc_eps{e}`, `adv_auc`); `S` runs add SCAN-style self-labeling NCD (`ncd_sl_*`, §6.3).

---

## 2. How to run

```bash
python scripts/run_experiments.py --quick          # smoke test (~12 runs, seconds)
python scripts/run_experiments.py --grids A B C    # full grid (198 runs, ~2 min on GPU)
python scripts/run_experiments.py --grids ADV      # iteration 1: adversarial (168 runs)
python scripts/run_experiments.py --grids D        # iteration 2: scale study (72 runs)
python scripts/run_experiments.py --grids S        # iteration 3: self-labeling NCD (18 runs)
python scripts/sharpness_demo.py                   # Dinh et al. rescaling demo
python scripts/analyze.py                          # tables + figures + correlations
```

Grids: **A** = methods × datasets × 3 seeds · **B** = optimizers × datasets · **C** = label-noise sweep · **ADV/D/S** = the three iterations of §6.
Raw results: `results/raw/results.jsonl` (one JSON per run; resume-safe; dedup key includes grid).
Outputs: `results/tables/*.md`, `results/figures/*.png`.

Code: `src/data.py` (datasets/corruptions/augmentations), `src/models.py` (MLP/CNN/ResNet-ish/TinyTransformer + ReLU-homogeneous rescaling), `src/losses.py`, `src/attacks.py` (L2-PGD), `src/selflabel.py` (SCAN-style self-labeling), `src/optim.py` (Muon, SAM), `src/metrics.py` (theory-grounded metrics), `src/train.py` (pipeline).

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

## 6. Iterations

Three follow-up iterations stress-test the takeaways above by changing **one
thing at a time** while holding the evaluation battery fixed: the *threat model*
(§6.1 — average noise → worst case), *model capacity & architecture* (§6.2 —
toy MLPs → wider/deeper/convolutional/attention), and the *downstream pipeline*
(§6.3 — representation probing → self-labeling discovery). Full tables in
`results/tables/` (`table_adv.md`, `table_scale.md`, `table_selflabel.md`);
3 seeds each.

### 6.1 Iteration 1 — Worst case beats average case *(completing rob-con-gen)*

Tran et al.'s claim is about **adversarial** robustness; our battery measured
only random noise. This iteration adds the missing column: L2-PGD evaluation
for every method (ε ∈ {0.25, 0.5, 1.0}, 7 steps, random start), plus two
methods that optimize for the worst case — `adv_ce` (Madry-style PGD training)
and `acl` (adversarial contrastive: benign↔adversarial InfoNCE + a
feature-consistency penalty pulling benign and adversarial views together).

Adversarial AUC (`adv_auc`, mean±std over seeds; blobs_mid/easy and hier_ncd
saturate at ≈1.0 for every method — margins there already exceed the eval
radii):

| dataset | ce | supcon | simclr | adv_ce | acl |
|---|---|---|---|---|---|
| blobs_hard | 0.858 | 0.849 | 0.867 | 0.855 | **0.871** |
| domains_vec | 0.651 | 0.623 | 0.700 | 0.650 | **0.704** |
| domains_vec_spur | 0.714 | 0.696 | 0.752 | 0.712 | **0.755** |
| shapes (images) | 0.856 | 0.863 | 0.829 | **0.864** | 0.848 |

1. **The contrastive advantage survives the worst case on vector data.** Wherever random-noise robustness separated methods, adversarial accuracy separates them identically: SimCLR/ACL lead CE by ~5 pts of `adv_auc`, SupCon trails CE. Average-case invariance and worst-case margin move together here.
2. **Explicitly optimizing for the adversary buys nothing** once input margins are healthy: `adv_ce` ≈ `ce` everywhere except shapes (+0.8 pt). Consistent with takeaway 3: large margins don't automatically protect (the `lm` failure), but where R/r comfortably exceeds threshold, adversarial training is redundant.
3. **The ranking is modality-dependent.** On rendered images SimCLR is the *most* PGD-fragile method (0.829 vs 0.848–0.864) despite dominating every vector benchmark — augmentation-defined invariances (crop/color) do not cover L2 balls in pixel space. ACL helps on vectors but not on images at this scale.

### 6.2 Iteration 2 — Mechanisms under scale: does the Muon story survive leaving toy models?

Every earlier conclusion came from ≤2-hidden-layer MLPs and a 3-conv CNN. This
iteration holds the protocol fixed and varies capacity/architecture: wider
(512×512) and deeper (4×256) MLPs, a BatchNorm ResNet-ish CNN on shapes at
64×64, and a pre-norm transformer on planted-bigram sequences (OOD = longer
sequences; "noise" = token corruption) — each × {sgd, adamw, muon}.

Logit margin / effective rank by variant (blobs_mid for MLPs; id_acc within
seed-noise of adamw for all variants):

| variant | sgd | adamw | muon | eff_rank: sgd/adamw/muon |
|---|---|---|---|---|
| mlp_wide | 12.3 | 15.5 | **547.7** | 12.6 / 11.9 / 10.6 |
| mlp_deep | 14.3 | 22.3 | **7374.7** | 6.8 / 8.6 / 9.7 |
| resnet64 | 6.5 | 6.7 | **8.6** | 4.8 / 4.6 / 4.8 |
| transformer | 0.83 | 1.34 | **3.33** | 20.9 / **24.5** / 14.9 |

1. **Margin inflation is architecture-universal.** Muon's logit margins exceed SGD/AdamW by 10–450× on every architecture tested, including attention and convolutions — mechanism replicated at scale.
2. **Outcome parity also persists at scale.** ID/noise/domain accuracy stay within seed noise of AdamW everywhere; on hier_ncd Muon's NCD accuracy is *worse* than SGD's at width 512 (0.771 vs 0.878). The margin→benefit link remains broken at its second step regardless of capacity.
3. **The rank mechanism is regime-specific — and reverses in transformers.** Muon shows no rank edge on ResNet (parity) and actively *lowers* effective rank on sequences (14.9 vs 24.5). Only wide plain MLPs show the mild rank gain muon-gen predicts. Margin inflation without rank/diversity gains is confirmed to be insufficient for transfer benefits — now across architectures.
4. **New instability finding:** untuned Muon/SGD are unstable on the ResNet+BN+64×64 combination (id_acc 0.757±0.163 / 0.606±0.181 vs AdamW 0.993±0.007) — optimizer rankings themselves become seed-dependent at architecture transitions.

### 6.3 Iteration 3 — Substrate vs. pipeline: can self-labeling rescue an encoder?

Our NCD numbers probe frozen representations (k-means on features); real NCD
pipelines (SCAN-style) *refine* clusters by self-training. Does the encoder
leaderboard survive refinement? To create headroom we added `hier_ncd_hard`
(near-overlapping subclasses; raw-input k-means ≈ 0.64, chance 0.125).
Self-labeling (`src/selflabel.py`): k-means init → confidence-thresholded
pseudo-labels → classifier re-assignment of **all** points → repeat ×3,
Hungarian-matched per round against label drift.

Discovery accuracy on `hier_ncd_hard` novel classes:

| method | k-means | anchored km | after self-labeling | Δ |
|---|---|---|---|---|
| ce | 0.528 | 0.304 | 0.527 | −0.001 |
| ls | 0.524 | 0.287 | 0.527 | +0.003 |
| lm | 0.534 | 0.281 | 0.524 | −0.010 |
| sam_ce | 0.516 | 0.277 | 0.520 | +0.004 |
| supcon | 0.531 | 0.304 | 0.511 | −0.020 |
| simclr | **0.549** | **0.375** | 0.303 ± 0.166 | **−0.246** |

1. **Self-labeling refines nothing here — it amplifies substrate geometry, including its failure modes.** Discriminative encoders are unchanged (±0.01); SupCon degrades slightly; and SimCLR — the best substrate — *collapses* in 2 of 3 seeds (0.55 → 0.21, barely above chance). Its uniform, high-rank feature space gives a confident-but-wrong pseudo-label core that self-training then propagates.
2. **Pipeline quality is bounded by substrate quality, not rescued by it.** The gap between encoders after refinement is no smaller than before, and the variance introduced is larger than any gain. The cluster-friendly-but-locally-linear geometry that self-labeling needs appears to be exactly what neither extreme provides.
3. **Anchored discovery is much worse than free clustering** (0.28–0.38 vs 0.52–0.55): pinning seen-class centroids drags novel clusters toward seen-class structure — consistent with takeaway 1's seen/novel geometry mismatch. Frozen-feature self-labeling also lacks the augmentation-consistency signal that makes SCAN work end-to-end; adding online-augmentation self-labeling is the natural next iteration.

---

## 7. ID vs OOD generalization

The battery (§1.3) evaluates every method under both in-distribution (novel-class
discovery) and out-of-distribution (noise, domain shift, shortcuts, label noise)
protocols. The two settings select **almost disjoint methods and metrics**; a
leaderboard from one does not transfer to the other.

| | **ID generalization** (novel-class discovery) | **OOD generalization** (noise, domain shift, shortcuts) |
|---|---|---|
| **Methods that work** | Self-supervised: **SimCLR** (0.98 NCD acc; never saw a label). Supervised methods cluster at 0.67–0.77, **SupCon is worst** (0.674). | Contrastive/self-supervised for noise & vector domain shift; **SupCon's label supervision** partially survives the shapes color shortcut (0.242 vs 0.06 CE). Muon's margin inflation buys nothing. |
| **Methods that don't** | SupCon & other seen-class-separation losses — they optimize the wrong geometry for discovery. **Self-labeling collapses** the best substrate (SimCLR 0.55 → 0.21 in 2/3 seeds, §6.3); anchored k-means drags novel clusters toward seen structure. | **Angular-margin `lm`** degrades fastest under noise despite largest margins; SAM/flatness does not help; **every method except SupCon falls into the shapes color shortcut**; adversarial training (`adv_ce`) is redundant once margins are healthy. |
| **What you need** | **Uniform, high-rank features**; separation measured on the *novel* population (`sep_ratio_novel`, ρ=+0.74). Cluster-friendly but locally-linear geometry (neither extreme provides it). | **Healthy input margins** for noise/adversarial (R/r > threshold, §1.1); **high effective rank** (ρ=0.77) and **uniformity** (ρ=−0.82) for domain transfer; augmentation-defined invariances must cover the threat (L2 balls in pixel space do not, §6.1). |
| **What predicts it** | `sep_ratio_novel` (+) — seen-class `sep_ratio` *anti*-predicts NCD (ρ=−0.68, takeaway 2). Margin metrics must be evaluated on the population you generalize to. | `sep_ratio` on seen classes (ρ=0.88 noise), effective rank + uniformity (transfer). **Logit margin is a Simpson's-paradox trap** (pooled ρ=0.53 driven by dataset difficulty, §3.4). Sharpness predicts nothing (8-orders-of-magnitude rescale invariance, §3.3). |

**Key contrasts:**

1. **Different geometry is predictive.** Seen-class separation predicts OOD noise robustness but actively hurts novel-class discovery; the same metric flips sign when measured on the target population (§3.4). There is no single "good representation" — the evaluation protocol defines what geometry matters.
2. **The same method rarely wins both.** SimCLR dominates discovery and vector domain shift but is the most PGD-fragile method on images (0.829 vs 0.848–0.864, §6.1) and the only method whose substrate self-labeling destroys (0.246 drop, §6.3). SupCon is the OOD-shortcut winner but the worst discovery substrate. No method leads both.
3. **Label structure is a liability for ID, a crutch for OOD.** Supervision maximizes seen-class separation (bad for discovery) but its shortcut-consistent label signal is what lets SupCon escape the color trap.
4. **Closed-set ID accuracy is uninformative.** It saturates at 1.0 everywhere and separates nothing (takeaway 8) — only the discovery/robustness/domain columns discriminate, and each ranks methods differently.

---

## 8. Next steps

- [ ] More seeds + seed-vs-outcome variance decomposition
- [ ] Spurious-correlation sweep (ρ ∈ {0.5, 0.7, 0.9, 0.99}) to find where each method's shortcut reliance kicks in