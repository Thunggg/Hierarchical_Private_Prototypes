# Implementation notes

## How the draft became code

1. Read `paper/main.pdf` and every LaTeX input (sections, appendix, figure and table sources), the paper audit folder, the plan and anchor #23734 (Sec. 3.1, Eqs. 4-7). The specification is `audits/paper_implementation_spec.md`.
2. One module per algorithm step (see the table in `methods/__init__.py`). Each equation is an explicit function whose docstring cites it.
3. Theory: closed forms in `theory/bounds.py`, numerical checks in `theory/checks.py`.
4. The paper's tables and PGFPlots read CSVs at `paper/code/results/manuscript/*.csv`; `experiments/export_paper_data.py` writes exactly those names and columns.

## Reuse of the drafting scaffold (`paper/code`)

The scaffold was read in full. Working logic was reused and restructured; no number from it was trusted or copied.

| Scaffold file | Reused as | Changes |
|---|---|---|
| `hpp.py` `Tree` | `data/tree.py` | frozen dataclass, `incidence`, `is_consistent`, `leaf_alias_mask`, unpadded `original_paths` |
| `hpp.py` `reconcile` | `methods/consistency.py` | unchanged recursion; dense oracle added |
| `hpp.py` `balanced_split`, `public_split` | `methods/allocation.py` | pooling split into `pooled_precisions`; coefficients exposed |
| `hpp.py` `measurement` | `methods/release.py` | separate hierarchical and flat functions; general R and γ |
| `hpp.py` `Prototype`, `candidate_margin`, `predict` | `methods/pdc.py`, `methods/backoff.py` | general R (the scaffold assumed R = 1); radii as a separate object |
| `probe.py` | `baselines/dp_sgd_probe.py` | Google `dp_accounting` RDP calibration instead of Opacus (Opacus kept as optional cross-check) |
| `run.py` | `experiments/runner.py`, `metrics/metrics.py`, `data/tree_stress.py` | mechanism registry, resumable parts, independent seed streams for the hierarchical and flat transcripts |
| `prepare.py` | `data/adapters.py`, `data/splits.py` | same hash namespaces, so manifests match |
| `extract.py` | `methods/feature_extraction.py` | unchanged behaviour; radius parameter |
| `report.py` | `experiments/export_paper_data.py` | provenance gate (refuses synthetic), grid counts actual complete seeds |
| `verify_math.py` | `theory/checks.py` | extended to every formal statement |

Scaffold bug fixed: the CIFAR-100 DP-SGD normaliser was hard-coded to 10,800; the 100-fold tail of Table 2 has 10,847 images. The config now uses the manifest count.

A previous partial build in this workspace was moved to `_backup/previous_session/` (not shipped).

## Design decisions

- Scores omit the per-query constant −‖x‖² (`PrototypeSet.scores`); it cancels in every comparison and in Prop. 4's score difference. `full_scores` gives the exact value.
- Within-release ablations share one hierarchical transcript; flat baselines share one flat transcript; both are drawn from independent seed streams per (seed, ε). Within a seed the same standard-normal draws are reused across ε (common random numbers).
- The uncorrected baseline uses E = 4R e (no κ), which is the sound radius for a score without the plug-in term.
- Isotonic calibration is fitted on non-root calibration outputs; root outputs get confidence one.

## Notation (Table 7)

Code names follow the draft: `a_s`, `a_n`, `h`, `kappa` (`correction`), `b` (`denominators`), `s`, `c`, `e`, `E`, `t`, `rho`, `shares` (ρ_ℓ/ρ), `m` (descendant leaf counts), `q`, `beta`, `c`, `u`.
