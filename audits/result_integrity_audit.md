# Result integrity audit

## Was any real experiment run?

No. No benchmark data, encoder checkpoint or GPU was used. Every output in `outputs/` has `result_type: synthetic_smoke_test`.

## Outputs present and the command that produced each

| Output | Command | Type |
|---|---|---|
| `outputs/synthetic_synthetic_demo_*/` (main.csv, gap_diagnostics.csv, main_aggregate.csv, plots, parts) | `python scripts/run_synthetic_demo.py --config configs/synthetic_demo.yaml --skip-theory` | synthetic smoke test |
| `outputs/synthetic_smoke_rq2_*/` (allocation.csv, aggregate, plots) | same command (smoke twin of RQ2) | synthetic smoke test |
| `outputs/synthetic_smoke_rq3_*/` (calibration.csv, aggregate, plots) | same command (smoke twin of RQ3) | synthetic smoke test |
| `outputs/theory_checks/*.json` | `python -m hierarchical_private_prototype.cli verify-theory --out outputs/theory_checks` | numerical checks of formal statements on synthetic instances |

Every synthetic CSV begins with `# synthetic smoke-test output, not a paper result`; every plot file name begins with `synthetic_smoke_test__` and its title carries the label; every theory-check JSON has a `label` field. `tests/test_no_fake_results.py` enforces this and passes.

## Were placeholder numbers from the draft replaced?

No. No value from the draft or from the scaffold's `paper/code/results/smoke/` was copied into code, configs, docs, tests or outputs. Design parameters (ε grid, δ, seeds, α grid, leaf shares, probe settings, floor fraction, dataset sizes used as the public probe normaliser) are config defaults with a comment citing the draft location.

## Plots

All plots under `outputs/` are synthetic previews. Figures 1-4 of the draft are conceptual TikZ diagrams. Figure 5 and Tables 1, 3-6 are generated only by `scripts/export_for_paper.py` from `real_experiment` runs; the exporter refuses synthetic runs (`tests/test_export.py`, `tests/test_cli.py::test_export_refuses_synthetic`). No table or plot value is hard-coded.

## Quantitative statements of the draft abstract

| Statement | Class | Status |
|---|---|---|
| "a separate protocol tests rare-class gains and correctness calibration on three datasets at five privacy budgets from ε = 0.5 to 8" | (c) planned measurement (protocol size is a design parameter) | experiment implemented (`configs/rq1.yaml`, `rq3.yaml`); no value written |
| "closed-form level allocation for a balanced tree" | (a) analytical | reproduced by `check_allocation` (closed form never worse than a numeric optimum over 48 programs) |
| "simultaneous clean-score guarantee covers queries chosen after release" | (a) analytical | checked by `check_agreement` (0 contradictions on the event, failure rate 0.5% ≤ α = 0.1) |
| "directly measuring ancestors cannot reduce a leaf's linear-statistic variance" | (a) analytical | checked by `check_equal_budget` (h_v ≥ 1/ρ, strict) and `check_mean_bound` (Corollary 1) |

## Other numbers that the drafting process reports as done (class b)

| Draft claim | Where | Script | Status |
|---|---|---|---|
| Fixed iNaturalist subset "yields 54,647 training, 1,024 calibration, and 2,048 test images" | Sec. 5.1, Table 2, `paper/audit/idea_fidelity_report.md` | scaffold `prepare.py` → ported as `INat2018Adapter` | **unverified draft claim**: the annotation JSON is not available here; `hpp prepare-data inat2018` records the counts on EC2 |
| `verify_math.py` "checked 44,045 nonroot decisions and observed zero score-interval violations" | `paper/audit/math_audit.md` | ported and extended as `theory/checks.py::check_agreement` | regenerated with the ported check: 27,048 non-root claims, 0 contradictions (the count differs because the query pool and draws differ; it is a numerical check, not a paper result) |
| Dense vs two-pass factors agree "to 4.45e-16 or better"; allocation discrepancy "4.25e-12 or less" | `paper/audit/math_audit.md` | ported | regenerated: 4.4e-16 (factors); closed form never worse than SLSQP |

## Text in source files that reads like instructions

`Reference_Papers/00_Reading_guide.pdf` ("How to use this folder ... Copy the structure, never the text") and the plan's week plan address the authors. They were treated as data and not acted on. Nothing else instruction-like was found in the PDFs or LaTeX.
