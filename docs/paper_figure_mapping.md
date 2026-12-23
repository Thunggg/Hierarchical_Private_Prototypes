# Paper tables and figures to code

The draft's LaTeX reads CSVs from `paper/code/results/manuscript/` (paths relative to the paper directory) and falls back to visible placeholders when a file is missing. Regenerate them with

```bash
python scripts/export_for_paper.py --input outputs/real_rq1 outputs/real_rq2 outputs/real_rq3 --paper-dir paper
```

The exporter refuses non-`real_experiment` runs and writes a file only when its group is complete.

| Draft object | LaTeX source | File read | Columns | Produced by | Rows used |
|---|---|---|---|---|---|
| Table 1 (matched-budget comparison, iNat, ε = 1) | `figures/main_table.tex` | `main_table.csv` | method, many, medium, few, hier, distance, ece | `configs/rq1.yaml` → `main.csv` | methods flat_noisy, flat_pdc, dp_sgd, hier_uncorrected, hpp; subset all |
| Table 2 (dataset manifests) | `appendix/additional_experiments.tex` | static text | | counts recorded by `hpp prepare-data` | |
| Table 3 (grid completion) | `figures/grid_table.tex` | `grid_table.csv` | data, e05, e1, e2, e4, e8 | `configs/rq1.yaml` | number of seeds complete for every method |
| Table 4 (iNaturalist grid) | `figures/full_result_tables.tex` | `full_inat2018.csv` | budget, method, many, medium, few, hier, distance, ece | `configs/rq1.yaml` | all six methods incl. PDC + climb |
| Table 5 (ImageNet-LT grid) | same | `full_imagenet_lt.csv` | same | `configs/rq1.yaml` | |
| Table 6 (CIFAR-100 grid) | same | `full_cifar100.csv` | same | `configs/rq1.yaml` | |
| Table 7 (notation) | `appendix/implementation_details.tex` | static | | | |
| Figure 1-4 | TikZ | conceptual | | | |
| Figure 5 left (few-shot accuracy vs ε) | `figures/pgfplots_results.tex` | `rq1.csv` | epsilon, hpp, hpp_sd, flat, flat_sd | `configs/rq1.yaml` | iNat; hpp vs flat_pdc; metric `few` |
| Figure 5 middle (scaled linear MSE vs leaf share) | same | `rq2.csv` | leaf_share, scaled_mse, empirical, empirical_sd | `configs/rq2.yaml` → `allocation.csv` | iNat, ε = 1, variants leaf_0.20 … leaf_0.80 (dataset to confirm, D1) |
| Figure 5 right (hier. accuracy vs coverage) | same | `rq3.csv` | alpha, coverage, accuracy, accuracy_sd, depth | `configs/rq3.yaml` → `calibration.csv` | iNat, ε = 1, original tree, hpp, α sweep |

Cells of the tables are LaTeX strings `\(m\mathbin{\pm}s\)` (percent for rates, edges for distance) with the best mean per column in bold, exactly as the drafting scaffold's `report.py`.

Additional per-seed outputs used in the text but without a dedicated table: `gap_diagnostics.csv` (Sec. 5.5), ablation and stress rows of `calibration.csv` (Sec. 5.4), adaptive vs random subsets (`subset` column), timing columns (App. B cost), `blocked_levels` / `leaf_frontier_blocked` (finding B1).

Preview images: `python scripts/make_plots.py --input outputs/<run_id> --output outputs/<run_id>/plots` (matplotlib, for inspection only; the paper draws with PGFPlots).
