# Plan versus draft differences

Each row was confirmed by reading `M03_Hierarchical_Private_Prototypes_plan.pdf` and the draft LaTeX. The code implements the draft.

| # | Plan statement | Draft statement | Location in draft | Consequence for the code | Question for the authors |
|---|---|---|---|---|---|
| 1 | Datasets: "iNaturalist-2018 subset" | "a fixed 1,024-species subset of iNaturalist 2018, selected by a public hash of category IDs" | Sec. 5.1; Table 2 | Implemented as `INat2018Adapter` (1,024 species, hash namespace `M3-inat-v1`). The automatic diff in the prompt flagged this as missing; it is present under the name "iNaturalist 2018". | None |
| 2 | Baselines: "#23734" | "flat PDC from the prototype anchor"; "the comparison uses its no-bank method" | Sec. 5.1 | `flat_pdc` implements anchor Sec. 3.1 PDC. PRDC (retrieval with a public bank) is `intentionally_out_of_scope` (`external_wrappers.PRDCWrapper`). | Confirm PRDC stays out of every table. |
| 3 | Baselines: "hierarchical histogram without correction" | "hierarchical sufficient statistics without score correction ... uses the same consistency and back-off rule" | Sec. 5.1 | `hier_uncorrected` keeps WLS and back-off, sets κ = 0 (and drops κ from E). | None |
| 4 | Not in plan | Matched-back-off control: flat PDC with identical back-off, ancestors by summing flat leaf statistics | Sec. 5.1 | Added `flat_matched` ("PDC + climb"); appears in Tables 4-6 via the exporter, not in Table 1. | None |
| 5 | Method step 5: "back off one level" when the corrected margin fails | Back-off compares against the *entire frontier* with interval radii E_v (Eq. 4) and requires n̂_v − c_v > 0; padding aliases are skipped | Sec. 4 step 5; Alg. 1 | Implemented exactly. See finding B1 in `math_to_code_audit.md`: one high-uncertainty competitor blocks a whole frontier. | See B1. |
| 6 | Theory: "MSE of the consistent estimator versus flat release" | Narrowed: ancestors can improve, leaves cannot (h_v ≥ 1/ρ); Corollary 1 says interior leaf means are strictly worse for large ρ | Theorem 2, Corollary 1 | Theory checks verify both directions (`thm2_*`). | None |
| 7 | Theory: "closed-form level budget split under Gaussian noise" | Closed form only for balanced strictly refining frontiers and a weighted linear workload; real trees use a numeric public minimiser with a floor | Theorem 3; Sec. 5.3; App. B | `balanced_split` (closed form) and `public_split` (numeric, floor 0.01/(L+1)). | See T3-a and D5. |
| 8 | Not in plan | Simultaneous clean-score guarantee (Prop. 4) and the explicit statement that it does not calibrate label correctness | Prop. 4; Sec. 5.4 | `check_agreement` theory check; label calibration measured empirically by isotonic ECE. | None |
| 9 | Experiments: "stress test with deeper and unbalanced trees" | Shallower contraction, three inserted levels on a hashed subset, and a depth-only padding control | Sec. 5.4; App. B | `tree_stress.py` modes `shallow`, `unbalanced`, `padding_control`. | None |
| 10 | Not in plan §10 (plan §14 mentions an adaptive attacker) | Adaptive observer selects the bottom decile by leaf interval slack; random control; explicitly not a membership attack | App. B | `attacks/adaptive_query.py`; rows with `subset` = adaptive / random. | None |
| 11 | Expected contribution: "large rare-class gains at small ε" | Stated as a hypothesis "pending benchmark measurements" | Sec. 5.2; abstract | No number is written anywhere; the experiment produces it. | None |
| 12 | Encoder: "CLIP ViT-B/16 or DINOv2" | CLIP ViT-B/16 primary, DINOv2 ViT-B/14 sensitivity run | Sec. 5.1 | `configs/sensitivity/dinov2_rq1.yaml`; exporter `--encoder`. | Should DINOv2 also cover RQ2/RQ3? |
| 13 | RQs written as "RQ1-RQ3" in the plan | The draft has subsections "RQ1/RQ2/RQ3" (no "RQn." lines, which is why the prompt detected none) | Sec. 5.2-5.4 | Configs `rq1.yaml`, `rq2.yaml`, `rq3.yaml` map to the subsections. | None |
| 14 | Plan §14: "Measuring the gap" before the method | Kept as Sec. 5.5 (inside experiments), uses benchmark truth only inside the harness | Sec. 5.5 | `runner.gap_diagnostics` writes `gap_diagnostics.csv`. | Which gap numbers go into the text? The draft has no table for them. |

No experiment or baseline of the plan was dropped by the draft except PRDC (row 2), which the draft excludes on information-access grounds.
