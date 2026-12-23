# Paper implementation specification

Source of truth: `paper/main.pdf` and its LaTeX (`paper/sections/*.tex`, `paper/appendix/*.tex`, `paper/figures/*.tex`), read in full. Secondary: `paper/audit/*`, the plan PDF, anchor #23734.

## Identity

- **Title.** Hierarchical Private Prototypes: Sharing Budget along the Label Tree
- **Venue.** ICML 2027 (anonymous submission)
- **Method name.** Hierarchical Private Prototypes (HPP)
- **Central task.** One-shot, example-level differentially private prototype classification on long-tailed label sets that sit in a public taxonomy. One Gaussian release of per-node sums and counts at every depth, made tree-consistent by weighted least squares, scored with projected distance correction using reconciled variances, with a noise-calibrated rule that returns an ancestor when a leaf comparison is unresolved.

## Algorithm (Algorithm 1, `figures/alg_inference.tex`)

| Line | Step | Equation |
|---|---|---|
| 1 | Bound frozen training and query features to norm R | Sec. 2 |
| 2 | Per-depth Gaussian sums and counts | Eq. (1) `eq:release` |
| 3 | Reconcile statistics, compute h | Eq. (2) `eq:wls`, Lemma 1 |
| 4 | Form g, E, c | Eq. (3) `eq:pdc`, Eq. (4) `eq:radius` |
| 5 | v ← argmax leaf score | |
| 6-12 | climb while unresolved: emit v if eligible, n̂_v > c_v and g_v − E_v > max_{w≠v}(g_w + E_w) | |
| 13 | return root | |

## Equations to implement

1. Eq. (1): `Y_v = S_v + Z_v`, `Z_v ~ N(0, a_S I_d / ρ_ℓ)`, `N_v = n_v + ξ_v`, `ξ_v ~ N(0, a_n/ρ_ℓ)`, `a_S = R²/(2γ)`, `a_n = 1/(2(1−γ))`.
2. Conversion `ρ = (√(log(1/δ)+ε) − √log(1/δ))²` and `ε = ρ + 2√(ρ log(1/δ))` (Prop. 1).
3. Eq. (2): `t̂ = A(AᵀWA)⁻¹AᵀWy`, `W = diag(ρ_{ℓ(v)})`, `h_v = A_v B⁻¹ A_vᵀ`.
4. Eq. (3): `b_v = max{1, n̂_v, ‖Ŝ_v‖/R}`, `μ̂_v = Ŝ_v/b_v`, `κ_v = d a_S h_v / b_v²`, `g_v(x) = −‖x − μ̂_v‖² + κ_v`.
5. Eq. (4): `t = log(3|V|/α)`, `s_v = √(a_S h_v)(√d + √(2t))`, `c_v = √(2t a_n h_v)`, `e_v = min{2R, (s_v + R c_v)/max(1, n̂_v)}`, `E_v = 4R e_v + κ_v`.
6. Theorem 3, Eq. (5): `β_k`, `c_k`, `q_k`, pooled blocks, `u_k`, `ρ_k = (u_k − u_{k+1})/m_k`.
7. Lemma 1 recursions (Appendix C).
8. Theorem 2 risks and Eq. (`eq:msebound`).

## Data structures

Padded public tree (frontiers `V_0..V_L`, incidence `A`, leaf aliases), feature caches (train / calibration / test, unit-norm features, labels, class paths, encoder provenance), Gaussian transcript, reconciled release (`t̂`, `h`), prototype set (`μ̂`, `b`, `κ`), radii (`s, c, e, E`, support), predictions (emitted node, forced leaf, margin, leaf slack).

## Inputs and outputs

Inputs: public taxonomy, frozen-encoder features, ε, δ, α, γ, level shares. Outputs: a node in `V` per query (possibly root); per-seed CSV rows; the paper CSVs listed in `docs/paper_figure_mapping.md`.

## Metrics (Sec. 5.1 "Metrics")

All-query exact leaf accuracy (overall and many n > 100, medium 20 ≤ n ≤ 100, few n < 20; ancestors count as misses), forced-leaf accuracy, macro accuracy per shot bin, hierarchical accuracy, mean tree distance on the original unpadded tree, leaf coverage, mean depth, root frequency, conditional leaf accuracy, ten-bin ECE after isotonic calibration on an external calibration fold, with and without root outputs (root confidence 1). Mean and sample SD over three seeds; paired differences.

## Baselines (Sec. 5.1 "Privacy and baselines")

Flat noisy mean with a count floor; flat PDC from anchor #23734 (no-bank); CPU DP-SGD linear probe (clip 1, q = 0.01, 300 steps, lr 0.5, subsampled-Gaussian RDP accountant, no private early stopping or batch-size normalisation); hierarchical sufficient statistics without score correction (same consistency and back-off). Control: flat PDC with the identical back-off policy, ancestors from summed leaf statistics ("PDC + climb").

## Datasets

iNaturalist 2018, fixed 1,024-species hash subset (54,647 train / 1,024 cal / 2,048 test per Table 2); ImageNet-LT official lists with a deterministic WordNet tree; CIFAR-100 with 20 superclasses and a fixed 100-fold training tail (500 to 5 per class), balanced test split equally into calibration and test. Encoders: CLIP ViT-B/16 (primary), DINOv2 ViT-B/14 (sensitivity), features normalised to R = 1.

## Experimental protocol per research question

- **RQ1** (Sec. 5.2): matched privacy vs all four baselines and the matched-back-off control; ε ∈ {0.5, 1, 2, 4, 8}, δ = 1e-6, seeds {11, 29, 47}; gap diagnostic (Sec. 5.5) first. Table 1 (iNat, ε = 1), Tables 3-6, Fig. 5 left.
- **RQ2** (Sec. 5.3): public linear workload; balanced closed form vs numeric minimum and empirical statistic MSE on a balanced control; real-tree numeric minimiser with floor 0.01/(L+1); uniform and leaf-share sweep {0.2, 0.4, 0.6, 0.8}. Fig. 5 middle.
- **RQ3** (Sec. 5.4): α ∈ {.01, .05, .10, .20, .40} (default .10); hierarchical accuracy vs depth and coverage; ablations of consistency (raw variances), correction, back-off on the same transcript; shallow / unbalanced / padding-control trees; adaptive observer (bottom decile by leaf slack) vs random control. Fig. 5 right.

## Threat model (Assumption 1, Sec. "Threat model")

Add/remove one labelled example; trusted curator; public taxonomy, encoder, R, allocation weights and hyperparameters fixed independently of D; observer sees the released model and queries adaptively; one release; repeated scoring is postprocessing. Out of scope: query privacy, multiple records per person, pretraining participation, finite-precision noise.

## Assumptions

Assumption 1; balanced strictly refining frontiers and positive weights (Theorem 3); interior mean and n > 1 for the small-noise expansion (Theorem 2, Corollary 1); bounded queries ‖x‖ ≤ R (Prop. 4).

## Limitations stated by the draft

Hierarchical release spends precision on ancestors; conservative union bound; root fallback; ancestors can mix distant modes; allocation optimises a linear workload, not accuracy; fixed public taxonomy.

## Components that are conceptual only

Figures 1-4 (TikZ diagrams), Table 7 (notation), the theorem-dependency figure.

## Components that need real external data

All benchmark runs: licensed iNaturalist 2018 and ImageNet images, CIFAR-100, WordNet 3.0, CLIP and DINOv2 checkpoints, a GPU for extraction.

## Components that are placeholders in the paper

Tables 1, 3, 4, 5, 6 and the three panels of Figure 5 (marked "Placeholder / expected trend only"); the RQ1 and RQ3 "Answer pending" paragraphs; the gap-study numbers; cost accounting.
