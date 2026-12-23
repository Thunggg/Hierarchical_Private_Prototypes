# Reproducibility

- **Seeds.** Mechanism seeds 11, 29, 47 (App. B). Each run seed yields independent streams `derived_rng(seed, "hier_release")`, `derived_rng(seed, "flat_release")`, `derived_rng(seed, "dp_sgd_probe")`, `derived_rng(seed, "adaptive_random_control")`. `seed_everything` also seeds Python, numpy and torch (if installed) as a safety net.
- **Determinism.** Same config and seed give bit-identical synthetic CSVs (`tests/test_reproducibility.py`; wall-clock columns are dropped with `record_timing: false`). Real runs keep timing columns for the cost accounting.
- **Run records.** `run_record.json` holds `result_type`, code version (git commit or source hash), full resolved config, seeds, package versions, hardware, start and end times, dataset checksums, encoder checkpoint and revision, privacy parameters (ε grid, δ, accountant, probe settings).
- **Resume.** Each (suite, dataset, tree) part is written atomically to `parts/`; rerunning with the same `--run-id` skips finished parts.
- **Integrity.** `tests/test_no_fake_results.py` fails if a file under `outputs/` lacks a run record, if a synthetic file lacks its label, or if a `real_experiment` lacks provenance.
- **Paper inputs.** Only complete groups (all three seeds for every method) are exported; anything else keeps the draft's placeholder.
- **Privacy accounting.** Closed-form zCDP (Bun & Steinke 2016) for the prototype releases, cross-checked against Google `dp_accounting`; DP-SGD calibrated with `dp_accounting` RDP.
