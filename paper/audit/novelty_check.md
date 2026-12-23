# Novelty check

Search completed 24 November 2026. Scope: work indexed as of that date, emphasizing 2025–2027 and backward citation leads. Searches combined private prototypes, frozen embeddings, hierarchical labels, Gaussian means, weighted consistency, ancestor selection, and allocation. Exact-title searches covered arXiv, OpenReview, and DBLP via site-restricted queries. Both anchor titles matched the local source index. Their OpenReview API returned a challenge, and no named public counterpart surfaced.

| Closest source | Verified overlap | Remaining gap |
| --- | --- | --- |
| [Wahdany et al.](https://doi.org/10.1609/aaai.v39i20.35395) | Private prototype transfer in imbalanced classes | Flat classes and no ancestor margin rule |
| [Hay et al.](https://arxiv.org/abs/0904.0942) | Hierarchical count release reconciled by constrained inference | Count workload, no prototype scores or selective classifier |
| [Qardaji et al.](https://www.vldb.org/pvldb/vol6/p1954-qardaji.pdf) | Budget allocation and consistency for range histograms | Range-error workload and Laplace allocation |
| [Ko et al.](https://arxiv.org/html/2505.10871) | Section 3 optimizes weighted count MSE with clipped Laplace noise and subsequently enforces consistency | Different mechanism, objective and downstream task. Their objective does not model WLS score uncertainty |
| [Li et al.](https://doi.org/10.1007/s00778-015-0398-x) | General workload/strategy error calculation | The matrix-mechanism viewpoint already covers linear statistics. The M3 claim is a levelwise formula for a stated prototype-information workload and its use in prediction |
| [Ghazi et al.](https://arxiv.org/html/2603.10099) | Science 2026, hierarchical BLUE with two passes and constrained regression on Census statistics | The two-pass idea is prior art. The contribution uses its scalar counterpart and reports the corresponding prototype variances, budget allocation, and selective prediction |
| [Boninsegna and Silvestri](https://petsymposium.org/popets/2025/popets-2025-0087.pdf) | TopDown consistency for hierarchically aggregated trip counts | The output and max-error objective concern count tables |
| [Goren et al.](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c8b100b376a7b338c84801b699935098-Abstract.html) | Hierarchical selective classification with confidence-based climbing | No private release or explicit statistical intervals for mechanism noise |
| #23734, supplied manuscript | Joint noisy sums and counts, projected distance correction | The correction is reused. The contribution concerns levelwise measurements and projected covariance |
| #52687, supplied manuscript | Ancestor fallback under Byzantine source failures | Different target, adversary and certificate |

No screened source established the complete combination of joint Gaussian node statistics, tree-consistent projection, corrected distance margins and noise-calibrated hierarchical prediction under one example-level budget. This is a scoped literature finding. It does not establish priority or a low novelty risk. The components have close precedents. The principal test is whether the joint method improves the accuracy–specificity trade-off beyond a strong flat release with identical back-off.

