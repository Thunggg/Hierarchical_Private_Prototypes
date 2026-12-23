# Hierarchical Private Prototypes: Sharing Budget along the Label Tree

Reference implementation and evaluation code for the anonymous ICML 2027 draft (topic M3).

> No paper-level experimental results are claimed by this repository unless real benchmark outputs are generated and their provenance is recorded.

> This repository does not automatically download datasets or run paper-level experiments. Real experiments are intended to be executed on EC2 after the required datasets, benchmarks, models and credentials are manually provisioned.

> **Back-off modes (Finding B1 resolved, `audits/math_to_code_audit.md`).** Under the uniform Eq. (4) radii (`backoff_mode: certified`), any single rare node with `4R·e_w + 2κ_w ≥ 4R²` blocks every leaf emission on its frontier (e.g. `n ≲ 48` at CLIP scale, ε = 8), preserving Proposition 4 at the cost of 0% leaf coverage on long-tailed benchmarks. To resolve this cleanly without weakening Proposition 4, `calibrated` (conditional score variance per anchor #23734 Eq. 25 and z-threshold `Φ⁻¹(1 − α)`) is the default empirical operating rule (`configs/default.yaml`), while `certified` (Prop. 4 baseline, `configs/sensitivity/backoff_certified.yaml`) and `certified_resolved` remain available explicitly. Every run logs `backoff_mode`, `unresolved_leaf_fraction`, `blocked_levels`, and `leaf_frontier_blocked`.

## What the method does

A frozen public encoder supplies features normalised to norm R. A trusted curator releases Gaussian sums and counts at every depth of a public label tree under one zCDP budget (Eq. 1). Weighted least squares makes the release tree-consistent and gives marginal variance factors `h_v` (Eq. 2, Lemma 1). Projected distance correction uses the reconciled variance (Eq. 3). At query time a noise-calibrated margin climbs from the arg-max leaf to the deepest resolved ancestor (Eq. 4, Algorithm 1).

## Paper-to-code summary

| Draft object | Code | Test |
|---|---|---|
| Algorithm 1 | `methods/hpp.py` (`HierarchicalPrivatePrototypes`) | `tests/test_methods.py` |
| Eq. (1) release, Prop. 1 accounting | `methods/release.py`, `methods/privacy.py` | `tests/test_methods.py`, `tests/test_theory_checks.py` |
| Eq. (2) WLS, Lemma 1 | `methods/consistency.py` | `tests/test_methods.py` |
| Eq. (3) PDC | `methods/pdc.py` | `tests/test_methods.py`, `tests/test_baselines.py` |
| Eq. (4) radii and back-off | `methods/backoff.py` | `tests/test_methods.py` |
| Theorem 3 allocation | `methods/allocation.py` | `tests/test_theory_checks.py` |
| Theorem 2, Corollary 1, Prop. 4 | `theory/bounds.py`, `theory/checks.py` | `tests/test_theory_checks.py` |
| Baselines (flat noisy, flat PDC, PDC + climb, DP-SGD probe, hier. uncorrected) | `baselines/` | `tests/test_baselines.py` |
| Ablations, tree stress, adaptive observer | `baselines/hpp_variants.py`, `data/tree_stress.py`, `attacks/adaptive_query.py` | `tests/test_cli.py`, `tests/test_attacks.py` |
| Metrics (Sec. 5.1) | `metrics/metrics.py`, `metrics/statistics.py` | `tests/test_metrics.py` |
| Tables 1, 3-6 and Fig. 5 inputs | `experiments/export_paper_data.py` | `tests/test_export.py` |

The full mapping is `audits/paper_to_code_traceability.csv`; table and figure commands are in `docs/paper_figure_mapping.md`.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]          # CPU: numpy, scipy, scikit-learn, dp-accounting, matplotlib, pytest, ruff, mypy
pip install -e .[gpu,data]     # EC2 only: torch, transformers, torchvision, Pillow, nltk
```

Python 3.11 or newer. Exact versions used for the smoke tests are pinned in `requirements.txt`; EC2 extras in `requirements-gpu.txt`.

## Quick start (synthetic, CPU, under a minute)

```bash
python scripts/run_synthetic_demo.py --config configs/synthetic_demo.yaml   # RQ1/RQ2/RQ3 smoke suites + quick theory checks
python -m hierarchical_private_prototype.cli verify-theory --out outputs/theory_checks
pytest -q
```

Outputs go to `outputs/<run_id>/` with `run_record.json` (`result_type: synthetic_smoke_test`). Every synthetic CSV starts with `# synthetic smoke-test output, not a paper result` and every preview plot name starts with `synthetic_smoke_test__`.

## CLI

```bash
python -m hierarchical_private_prototype.cli --help
python scripts/run_synthetic_demo.py --config configs/synthetic_demo.yaml
python scripts/run_experiment.py --config configs/rq1.yaml --stage <prepare|run|evaluate> [--run-dir outputs/<run_id>]
python scripts/make_plots.py --input outputs/<run_id> --output outputs/<run_id>/plots
python scripts/export_for_paper.py --input outputs/<run_id> [more run dirs] --paper-dir paper
pytest -q
```

Extra sub-commands: `prepare-data` (dataset manifests from licensed local files), `extract` (GPU features), `aggregate`, `demo`.

## Real data on EC2

See `docs/ec2_experiment_guide.md`. In short: provision the datasets and checkpoints by hand — or use the disk-safe sequential one-shot EC2 pipeline (`scripts/setup_ec2.sh`, `scripts/download_inat2018.sh`, `scripts/download_imagenet_lt.sh`, `scripts/run_one_shot_ec2.sh` with `HPP_ENCODERS="clip dinov2"`, `HPP_CLEANUP_RAW=1`, and optional `HF_TOKEN` env var / `~/.kaggle/kaggle.json` — never stored in the repository), then verify locally with `scripts/verify_local_archive.py`. Manually, run `hpp prepare-data` for each dataset, `hpp extract` with `clip` / `clip_laion2b` / `dinov2` / `swag`, then `bash scripts/run_all_ec2.sh` (resumable), then `python scripts/export_for_paper.py --input outputs/real_rq1 outputs/real_rq2 outputs/real_rq3 --paper-dir paper`. The exporter refuses anything that is not a `real_experiment` with provenance and writes only complete groups, so the draft keeps its placeholders until every seed of a cell exists.

## Folder structure

```
configs/       default.yaml, rq1/rq2/rq3.yaml, smoke_rq*.yaml, synthetic_demo.yaml, ablations/, sensitivity/, ec2/
src/hierarchical_private_prototype/
  cli.py threat_model.py
  data/        tree.py tree_stress.py schemas.py synthetic.py adapters.py splits.py
  methods/     features.py release.py privacy.py consistency.py allocation.py pdc.py backoff.py hpp.py feature_extraction.py
  baselines/   base.py flat_noisy.py flat_pdc.py hier_uncorrected.py hpp_variants.py dp_sgd_probe.py dummy.py external_wrappers.py
  attacks/     adaptive_query.py
  metrics/     metrics.py statistics.py
  theory/      bounds.py checks.py
  experiments/ runner.py run_experiment.py run_rq1/2/3.py run_ablation.py run_sensitivity.py aggregate.py
               export_paper_data.py plot_previews.py verify_theory.py integrity.py
  utils/       logging.py seeding.py io.py provenance.py validation.py
scripts/       run_synthetic_demo.py run_experiment.py make_plots.py export_for_paper.py run_all_ec2.sh check_anonymity.py
tests/         one file per component (99 tests)
docs/ audits/ examples/ outputs/ paper/
```

## Implemented components

- **Algorithm:** HPP (Algorithm 1) with configurable consistency, correction, back-off, α, γ, R and shares.
- **Baselines:** flat noisy mean, flat PDC (anchor #23734 no-bank), PDC + climb, DP-SGD linear probe (`dp_sgd`, CPU or GPU) and DP-SGD+LA (`dp_sgd_la`), hierarchical uncorrected. Dummies (`dummy_*`) are test fixtures only. PRDC is an explicit out-of-scope wrapper.
- **Stress and attack:** shallow, unbalanced and padding-control trees; adaptive observer with seeded random control (not a membership attack).
- **Metrics:** all of Sec. 5.1 with safe handling of empty bins and ties, mean and sample SD over seeds.
- **Theory checks:** Prop. 1, Lemma 1 with Def. 1, Theorem 2 (linear part and mean bound), Corollary 1, Theorem 3, Prop. 4.

## Configuration guide

`configs/default.yaml` holds every design parameter with its draft location (ε grid, δ, seeds, α, R, floor fraction, probe settings, data root). Suite configs inherit from it (`inherits:`) and select `suite: main | allocation | calibration`. Override any key from the CLI: `--override 'datasets=["cifar100"]'`. `record_timing: false` (synthetic configs) drops wall-clock columns so reruns are bit-identical.

## Reproducibility

Every mechanism draw comes from `numpy.random.Generator` streams derived from the run seed (`utils/seeding.derived_rng`). Runs write a full run record (config, seeds, package versions, hardware, code hash, dataset checksums, encoder revision). Same config and seed give bit-identical synthetic CSVs (`tests/test_reproducibility.py`). See `docs/reproducibility.md` and `docs/reproducibility_checklist.md`.

## Limitations and known gaps

- No real dataset is present here; adapters and extraction are untested on real files (`audits/implementation_gaps.md`).
- Finding B1 (frontier blocking) is resolved by defaulting empirical runs to `backoff_mode: calibrated` (#23734 Eq. 25) while keeping `backoff_mode: certified` (Eq. 4 / Prop. 4) as a diagnostic baseline.
- The idealised continuous Gaussian is used, as in the draft; a private deployment needs an audited noise backend.
- The Opacus cross-check of the probe accountant needs the optional `[probe]` extra.

## Tests and checks

```bash
pytest -q            # 99 tests, no network, GPU or external data
ruff check .
mypy src
make demo            # regenerates the synthetic outputs
make theory          # full-size theory checks
make anonymous-archive
```
