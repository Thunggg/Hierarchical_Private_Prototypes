# TODO before the real campaign

## Author decisions
- [x] Finding B1 (frontier blocking in Algorithm 1): resolved by separating `certified` (Eq. 4 / Prop. 4 intact + Remark `rem:blocking`) from `calibrated` (primary empirical rule via #23734 Eq. 25) and `certified_resolved`. Every run logs `backoff_mode`, `unresolved_leaf_fraction`, `blocked_levels`, and `leaf_frontier_blocked`.
- [ ] Fig. 5 middle: which dataset is "the allocation control at ε = 1" (default: iNaturalist).
- [ ] What "padded balanced control" means for the closed-form allocation on real trees.
- [ ] Whether the DINOv2 sensitivity also covers RQ2 and RQ3.
- [ ] How the gap diagnostic (Sec. 5.5) and the cost accounting are presented (no table in the draft).
- [ ] Whether isotonic calibration should include root outputs in the fit (currently non-root only).
- [ ] Simplify Theorem 3 (pooling never triggers under its hypotheses, finding T3-a), optional.

## Data and models (manual, EC2)
- [ ] iNaturalist 2018 JSON and images (noncommercial research terms).
- [ ] ImageNet ILSVRC-2012 images (ImageNet terms), ImageNet-LT split lists, synsets in class order.
- [ ] CIFAR-100 Python release (source terms).
- [ ] NLTK WordNet 3.0 corpus.
- [ ] CLIP ViT-B/16 and DINOv2 ViT-B/14 checkpoints; pin the logged revisions.

## Verification
- [ ] Compare `hpp prepare-data` counts with Table 2 (54,647 / 1,024 / 2,048 for iNaturalist).
- [ ] Inspect the WordNet tree (depth, unary chains, class terminals).
- [ ] Run `pytest -q` and `make theory` on EC2 before the campaign.
- [ ] Run the Opacus cross-check of the probe noise multiplier (`[probe]` extra).
- [ ] After the campaign: `make export`, rebuild the paper, check that no placeholder remains where data exist.
- [ ] Independent review of proofs, accounting and code (draft AI-disclosure statement requires it).

## Venue
- [ ] Check the ICML 2027 call for papers and artifact instructions (supplementary format and size, anonymity rules).
- [ ] `make anonymous-archive` with `HPP_ANON_TOKENS` set locally to author and institution names.

## Credentials
- None required. Optional `HF_TOKEN` (environment variable only) for a private model mirror.
