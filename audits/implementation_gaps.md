# Implementation gaps

| # | Gap | Impact | What is needed | Tracked in |
|---|---|---|---|---|
| G1 | Finding B1: frontier blocking under Eq. (4) (`certified` mode) makes leaf emission impossible whenever any node on the frontier has `4R e_w + 2κ_w ≥ 4R²` | **Resolved**: separated `certified` (Prop. 4 intact, tracked via `configs/sensitivity/backoff_certified.yaml` and Remark `rem:blocking`) from `calibrated` (default empirical rule via #23734 Eq. 25) and `certified_resolved` | `math_to_code_audit.md` B1, `methods/backoff.py`, `paper/sections/method.tex` |
| G2 | iNaturalist 2018 images and JSON not available | no real RQ1-RQ3 rows | manual download under competition terms | `docs/data_format.md`, TODO |
| G3 | ImageNet images, ImageNet-LT lists, synset order file not available | same | ImageNet access approval, OLTR lists | same |
| G4 | CIFAR-100 not downloaded (off by default) | same | user-approved download or local copy | same |
| G5 | WordNet 3.0 (NLTK) not installed; ImageNet tree reduction untested on real synsets | tree for ImageNet-LT unverified | `nltk.downloader wordnet` on EC2; inspect the resulting depth and duplicates | TODO |
| G6 | CLIP / DINOv2 extraction untested (no torch, no GPU here) | extraction code exercised only by import | first EC2 run; pin revisions | TODO |
| G7 | Opacus cross-check of the DP-SGD accountant not run | probe calibration relies on `dp_accounting` only | `pip install -e .[probe]`, run `OpacusAccountantCheck` | TODO |
| G8 | Fig. 5 middle: dataset of "the allocation control at ε = 1" unspecified | export uses iNaturalist by default | author confirmation | `math_to_code_audit.md` D1 |
| G9 | "Padded balanced control" for the closed-form allocation on real trees unspecified | `balanced_formula` variant appears only for balanced trees | author confirmation | D2 |
| G10 | Gap-study numbers (Sec. 5.5) have no table in the draft | `gap_diagnostics.csv` is produced but not exported | author decision on presentation | plan diff row 14 |
| G11 | Cost table: draft lists what to record but no table | timing columns and `extract_seconds` recorded | author decision on presentation | TODO |
| G12 | Continuous Gaussian noise (as in the draft); no finite-precision-safe sampler | fine for public benchmarks; not for a private deployment | discrete Gaussian or audited backend for deployment | README limitations |
| G13 | ICML 2027 artifact rules not re-checked against the live call | packaging may need changes | check the CFP when the portal opens | TODO |

No baseline API was invented: PRDC and the Opacus check are explicit wrappers that raise `NotImplementedError` when their dependency is missing.
