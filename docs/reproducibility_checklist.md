# ICML reproducibility checklist (artifact side)

| Item | Where |
|---|---|
| Exact hyperparameters | `configs/default.yaml` (each value cites the draft), suite configs, resolved config in every `run_record.json` |
| Seeds | 11, 29, 47 in configs; per-row `seed` column; derived streams documented in `docs/reproducibility.md` |
| Error bars over repeated runs | mean and sample SD over the three seeds (`*_aggregate.csv`, exporter cells `mean ± SD`) |
| Compute description | `docs/ec2_experiment_guide.md` (planning estimates), measured `*_seconds` columns and `extract_seconds`, hardware in run records |
| Scripts that regenerate every table and figure | `docs/paper_figure_mapping.md` |
| Datasets and licences | `docs/data_format.md` |
| Privacy accounting | `methods/privacy.py`, `baselines/dp_sgd_probe.py`, theory check `prop1_one_release` |
| Statistical tests / intervals | `metrics/statistics.py` (t-interval, Clopper-Pearson, paired differences) |
| Anonymity | `make anonymous-archive` runs `scripts/check_anonymity.py` |
| Code licence | MIT (`LICENSE`) |

To confirm when the ICML 2027 portal opens (see `TODO_IMPLEMENTATION.md`): supplementary size limit, whether code must be anonymised as a zip or a link, and the current checklist wording.
