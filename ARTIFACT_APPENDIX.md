# Artifact appendix

**Paper.** Hierarchical Private Prototypes: Sharing Budget along the Label Tree (anonymous ICML 2027 submission).

**Contents.** Python package `hierarchical_private_prototype` (method, baselines, metrics, theory checks, experiment runners, paper exporter), configs for RQ1-RQ3, ablations and sensitivity runs, 99 unit tests, synthetic smoke-test outputs (labelled), audits of paper-to-code fidelity.

**Requirements.** CPU with Python ≥ 3.11 for everything except feature extraction; one GPU (≥ 8 GB) for CLIP / DINOv2 extraction. Licensed datasets: iNaturalist 2018, ImageNet / ImageNet-LT, CIFAR-100 (not included).

**Quick check (minutes, no data).**
```bash
pip install -e .[dev]
pytest -q
python scripts/run_synthetic_demo.py --config configs/synthetic_demo.yaml
python -m hierarchical_private_prototype.cli verify-theory --out outputs/theory_checks
```

**Full reproduction.** `docs/ec2_experiment_guide.md`; tables and figures map to commands in `docs/paper_figure_mapping.md`.

**Claims supported by the artifact.** The formal statements are checked numerically (`outputs/theory_checks`). Empirical claims require the EC2 campaign; this artifact ships no benchmark result.

**Known issue.** Finding B1 in `audits/math_to_code_audit.md`.
