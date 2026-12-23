# Mathematical audit

The four main formal results have full proofs in Appendix A. The supporting corollary is in Appendix A and the recursion lemma is in Appendix C. Expectations condition on the dataset and public design and range over mechanism noise.

| Result | Assumptions and external results | Dimensional, constant, and scope checks |
| --- | --- | --- |
| One release, Proposition 1 | Add/remove one example, public design, bounded features, independent Gaussian blocks. Bun and Steinke's Gaussian zCDP, composition, postprocessing, and conversion | Sum sensitivity R has feature units and count sensitivity is 1. Costs sum through levels. Fixing observer state makes its transcript a function of one model. More releases require more accounting |
| Equal-budget error, Theorem 2 | Fixed dataset, full-rank leaf block, signed linear WLS. Nonexpansive projection, Gaussian tail, Taylor expansion at positive support and an interior mean | h scales as 1/ρ. The flat factor adds one independent leaf variance per descendant. An exact Schur complement gives the direction of the leaf penalty. The mean bound holds for a floored denominator. The local expansion assumes count above one and a strictly interior mean |
| Gaussian level allocation, Theorem 3 | Balanced strictly refining frontiers, positive public workload weights, fixed total budget. Joint diagonalization and KKT sufficiency | ρ shares sum to total budget, with scaling set by the level-cost coefficients. Pooled blocks handle zero direct measurements. Positive-share deployment uses a declared floor or mixture. The theorem optimizes linear MSE, not accuracy or a general unbalanced tree |
| Clean-score agreement, Proposition 4 | Gaussian marginals with fixed public scales, feature norm R, and positive true support in the comparison. Laurent–Massart chi-square tail and scalar Gaussian tails | Sum and count radii scale as sqrt(h). Score radii have squared-feature units and include the plug-in term. Simultaneity includes release-adaptive queries. It imposes no label-calibration claim |

| Interior leaf means, Corollary 1 | Fixed relative budget shares, positive ancestor share and interior positive-support leaf mean | Strict MSE loss follows for sufficiently large ρ. It is silent on small privacy budgets |
| Recursive reconciliation, Lemma 1 | The linear noise model and a measured leaf block | Bottom-up quadratics combine independent precision. Top-down corrections use sibling residuals uncorrelated with the aggregate. The marginal formula restores the correct units and uses one pass per direction |

## Numerical cross-check

`code/verify_math.py` passed. The dense and two-pass marginal factors agreed to 4.45e-16 or better. The largest objective discrepancy across 48 balanced allocation programs was 4.25e-12 or less. Across 1,000 synthetic releases, the script checked 44,045 nonroot decisions and observed zero score-interval violations for its query pool. These are numerical checks, with no benchmark meaning.

## Corrections during audit

- Restricted the equal-budget statement to improvement of some ancestors and a leaf-statistic variance penalty.
- Separated projected score correction from unbiasedness. The count denominator and the projection are random.
- Included tied or omitted levels in the allocation proof. Limited the theorem to the stated objective.
- Distinguished a simultaneous clean-score guarantee from probabilistic label calibration.
- Prevented a padded leaf alias from restoring a leaf decision that failed on the terminal frontier.

