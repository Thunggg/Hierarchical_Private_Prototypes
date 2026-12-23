# Mathematics-to-code audit

Every implemented equation, formal result and algorithm step, with its interpretation, edge cases, consistency verdict and the test that checks it. Full-size numerical checks were run with `python -m hierarchical_private_prototype.cli verify-theory --out outputs/theory_checks` (all six passed; results in `outputs/theory_checks/*.json`, labelled synthetic). Quick versions run in `tests/test_theory_checks.py`.

## Equations and algorithm steps

| ID | Paper location | Object | Implementation | Edge cases | Internally consistent? | Test |
|---|---|---|---|---|---|---|
| E0 | Sec. 2 | Feature bounding to norm R | `methods/features.bound_features` | zero rows stay zero; non-finite rejected | yes | `test_methods::test_bound_features_radius_and_zero_rows` |
| E0b | Sec. 2 | Unary padding, frontiers, leaf aliases | `data/tree.Tree.from_paths` | non-terminal classes rejected; `~pad` reserved; distinct class terminal | yes | `test_schemas::test_tree_padding_and_frontiers` |
| D1 | Def. 1 | Tree consistency | `Tree.is_consistent`, WLS output | | yes | `check_recursion` (outputs consistent), `test_methods::test_recursive_equals_dense_and_consistent` |
| E1 | Eq. (1) | Per-depth Gaussian sums and counts, `a_S = R²/(2γ)`, `a_n = 1/(2(1−γ))` | `methods/release.hierarchical_release`, `methods/privacy.noise_constants` | shares must be positive and sum to one | yes | `check_privacy` (variance ratios within 1.5% at 20,000 draws, KS p ≥ 0.07), `test_hierarchical_release_noise_law` |
| E1b | Sec. 5.1 | γ = √d/(1+√d) | `privacy.sum_share` | d ≥ 1 | yes (matches anchor #23734 Eq. 4) | `test_privacy_constants_and_conversion` |
| E1c | Sec. 4 step 2 | ρ(ε, δ) conversion and inverse | `privacy.rho_for_epsilon`, `epsilon_for_rho` | numerically stable form | yes | conversion error 8.9e-16 (`check_privacy`) |
| E2 | Eq. (2) | WLS projection, `h_v = A_v B⁻¹ A_vᵀ` | `consistency.wls_dense` (oracle), `consistency.reconcile` (Lemma 1) | signed counts kept; floor applied only when forming prototypes | yes | `check_recursion` (max error 1.1e-15 estimates, 4.4e-16 factors) |
| E3 | Eq. (3) | PDC with reconciled variance | `pdc.build_prototypes` | `b_v ≥ 1`; projection implemented as `max(n̂, ‖Ŝ‖/R)` which equals Π_R(Ŝ/max(1,n̂)) | yes; reduces to anchor #23734 Eqs. 5-7 for a flat leaf | `test_pdc_hand_example`, `test_flat_pdc_matches_anchor_formula` |
| E4 | Eq. (4) | radii `s, c, e, E`, support test (`certified` mode) | `backoff.release_radii` | `e ≤ 2R`; for the uncorrected baseline κ = 0 so E = 4R e, which keeps Prop. 4 valid (the score has no plug-in term) | yes | `test_release_radii_formula` |
| E4b | Eq. (5)–(6) / #23734 Eq. (25) | conditional score variance `Var[g_v(x) | b_v]` and z-margin (`calibrated` mode) | `backoff.score_variances`, `backoff.z_score_margin`, `backoff.z_threshold_for_alpha` | omits WLS cross-covariance `-2 Cov(g_v, g_w)` (conservative for positively correlated siblings; exact for flat); `sq_dist` computed directly so invariant to `kappa` | yes | `check_score_variances`, `test_score_variances_and_z_threshold_properties` |
| A1 | Alg. 1 l. 5-13 | arg-max leaf, climb, emit (`certified` / `calibrated` / `certified_resolved`), root fallback, alias skip, public tie order | `backoff.predict` | single-node frontier → margin constant 8; ties → first public index, margin 0 so not emitted | yes | `test_algorithm_*`, `test_calibrated_resolves_high_dim_long_tail_where_certified_blocks`, `test_certified_resolved_ignores_unresolved_competitors` |

## Formal results

| ID | Statement | Check | Result (full run) | Verdict |
|---|---|---|---|---|
| P1 | Prop. 1 (One release): ρ-zCDP; (ρ + 2√(ρ log 1/δ), δ)-DP | ledger recomputed from the noise variances actually used; conversion round-trip; Google `dp_accounting` RDP accountant on the composed Gaussian blocks; Monte Carlo noise law | ledger error 1.1e-16; accountant ε at target 0.5/1/2/4/8 = 0.404/0.837/1.732/3.573/7.352 (never looser than the closed form) | consistent; the closed form is a sufficient (looser) conversion as the draft says |
| L1 | Lemma 1 (Recursive reconciliation) | recursion vs dense Eq. (2) on three trees with random shares | 1.1e-15 / 4.4e-16 | consistent |
| T2 | Theorem 2 (Equal-budget error), linear part | Monte Carlo unbiasedness and risks d a_S h, a_n h; leaf bound h ≥ 1/ρ and strictness; sufficient condition ρ_ℓ > ρ/m_v; four-leaf worked example (16/(7ρ), 8/(7ρ)) | risk errors 1.7% (sum, tol 4.7%) and 2.6% (count, tol 13%); example exact | consistent |
| T2b | Theorem 2, Eq. (msebound) and small-noise term | Monte Carlo projected-mean MSE vs bound at ρ ∈ {0.05, 0.5, 5}; ratio to (d a_S + a_n‖μ‖²)h/n² at ρ = 500 | bound holds with a wide gap (e.g. 0.024 vs 0.264); ratio 0.9993 | consistent; the bound is loose by about one order of magnitude |
| C1 | Corollary 1 (Interior leaf means) | coherent vs equal-budget flat projected-mean MSE at ρ = 500 | factor ratio 1.108; MSE 2.36e-5 vs 2.14e-5 | consistent |
| T3 | Theorem 3 (Gaussian level allocation) | closed form vs SLSQP on 48 random positive weight vectors; eigenvalues of B are u_k with multiplicity q_k; general pooling routine checked by its KKT certificate | closed form never worse than the numeric optimum; eigenvalues match; KKT certificate holds | consistent (see T3-a) |
| P4 | Prop. 4 (Simultaneous clean-score agreement) | 600 releases on a synthetic balanced control (ε = 8, α = 0.1) with `backoff_mode="certified"`: frequency of the simultaneous radius event failing; on the event, every non-root output has positive support and beats every positive-support clean competitor | 3/600 failures (0.5%, CP95 upper 1.5% ≤ α); 27,048 non-root claims, 0 contradictions | consistent; the union bound is conservative |
| S5 | Anchor #23734 Eq. (25) (Conditional score variance) | Monte Carlo variance of `-‖x - (S + Z)/b‖² + d v` vs `4 v max(‖x - μ̂‖² - d v, 0) + 2 d v²` at fixed denominator `b` (6,000 draws, `dim = 16`) | `score_variances` non-negative, finite, invariant to `correction`, and matches MC variance within sampling tolerance | consistent |

## Findings

### B1. Frontier blocking in the certified back-off rule (resolved via `backoff_mode`)

Algorithm 1 under Eq. (4) (`backoff_mode="certified"`) compares a candidate against *every* node of its frontier, including nodes with unresolved support. For any query with ‖x‖ ≤ R:

- the candidate's lower score is `g_v − E_v = −‖x − μ̂_v‖² − 4R e_v ≤ 0`;
- a competitor's upper score is `g_w + E_w ≥ −4R² + 4R e_w + 2κ_w`.

So if one node w on a frontier has `4R e_w + 2κ_w ≥ 4R²`, no other node of that frontier can ever be emitted, for any query. Because `e_w = min{2R, (s_w + R c_w)/max(1, n̂_w)}`, every node with a small count saturates. With CLIP features (d = 512, R = 1), ε = 8, δ = 1e-6, a leaf share of 0.6 and |V| ≈ 1,500: s ≈ 26.7 and c ≈ 21.5, so any leaf with n ≲ 48 blocks the leaf frontier (and at ε = 1, c ≈ 155, threshold ≈ 348).

**Resolution implemented:**
- `backoff_mode="certified"` preserves Eq. (4) and Proposition 4 intact as the certified diagnostic rule (tested by `prop4_agreement`, `test_blocking_lemma`, and `configs/sensitivity/backoff_certified.yaml`). A remark (`rem:blocking`) has been added to `paper/sections/theory.tex`.
- `backoff_mode="calibrated"` (default for `HPPConfig`, `score_release`, and `configs/default.yaml`) uses the conditional sum-noise score variance (`score_variances`, anchor #23734 Eq. 25) and one-sided Gaussian quantile threshold `tau(alpha) = ndtri(1 - alpha)` across all frontier nodes without deleting rare classes. It drops Prop. 4's uniform post-release guarantee in exchange for non-trivial long-tailed utility.
- `backoff_mode="certified_resolved"` restricts Eq. (4) competitors to resolved-support nodes (`n̂_w - c_w > 0`) with clipped full upper bounds `[-4R², 0]`, weakening Prop. 4 to beating resolved-support clean competitors only.
- Every run row still logs `backoff_mode`, `unresolved_nodes`, `unresolved_leaf_fraction`, `blocked_levels`, and `leaf_frontier_blocked`.

### T3-a. The pooling clause of Theorem 3 never triggers under its hypotheses (minor)

With nested balanced groups, `q_k = G_k − G_{k−1}` and `c_k = (G_k − G_{k−1})/m_0` where `G_k = m_0/m_k`. Hence `q_k/c_k = m_0` for every k and `r_k = m_0 Σ_{ℓ≥k} w_ℓ m_ℓ` is strictly decreasing for positive weights. Pooling (and the remark that a zero share means omitting a measurement) is therefore vacuous: the optimum always uses singleton blocks and strictly positive shares. Not a contradiction; the statement can be simplified. The general pooling routine is kept (`allocation.pooled_precisions`) and verified on general (β, c) by its KKT certificate. Tests: `test_theory_checks::test_pooling_vacuous_under_theorem_hypotheses`, `test_pooling_routine_handles_increasing_ratios`.

### E4. Radii of the uncorrected baseline

The draft defines E_v with κ_v. For the "hierarchical uncorrected" baseline the score has no κ, so its radius is E_v = 4R e_v (κ = 0). This is the sound reading (the proof of Prop. 4 only needs |g_v + ‖x − μ_v‖²| ≤ E_v) and matches the drafting scaffold.

### D-items: ambiguities resolved conservatively

| ID | Issue | Resolution | Status |
|---|---|---|---|
| D1 | Fig. 5 middle caption: "the allocation control at ε = 1" names no dataset; RQ2 text mentions a balanced control tree | Exported from the lead dataset (iNaturalist) like the scaffold; `build_paper_tables(lead_dataset=...)` is configurable | question for authors |
| D2 | "balanced closed form with a one-percent uniform mix for a padded balanced control": real trees are not balanced | `balanced_formula` variant is added only when the tree is balanced; the balanced comparison is covered by `check_allocation` on a synthetic balanced tree | question for authors |
| D3 | CIFAR-100 DP-SGD normaliser: the scaffold hard-coded 10,800; the 100-fold tail gives 10,847 | config `probe_nominal_sizes.cifar100: null` uses the manifest count | fixed scaffold bug |
| D4 | Isotonic calibration: whether root outputs enter the fit | fitted on non-root calibration outputs only; root gets confidence 1 | interpretation, documented |
| D5 | Paired seeds: one hierarchical and one flat transcript per (seed, ε); common random numbers across ε within a seed | `utils/seeding.derived_rng(seed, "hier_release" / "flat_release")` | documented |
| D6 | DP-SGD accountant: draft cites Opacus; we use Google `dp_accounting` RDP (vetted) | optional Opacus cross-check in `external_wrappers.OpacusAccountantCheck` | documented |

No definition, theorem and algorithm were found in contradiction. Finding B1 is resolved by separating `certified` (Prop. 4 intact + blocking remark in `paper/sections/theory.tex`) and `calibrated` (primary empirical rule via #23734 Eq. 25 in `paper/sections/method.tex`).
