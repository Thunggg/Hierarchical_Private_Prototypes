# Idea fidelity report

## LOCKED PAPER SPECIFICATION

| Plan item | Implementation boundary |
| --- | --- |
| M3 and title | Hierarchical Private Prototypes: Sharing Budget along the Label Tree |
| Venue | ICML 2027, at most eight main-body pages |
| Problem | A single example-level DP release supplies prototypes at every node and supports ancestor back-off for unreliable leaves |
| Threat model | Add/remove one labeled example, trusted curator, public frozen encoder and public taxonomy, one release |
| RQ1 | How much do rare leaves gain between ε = 0.5 and ε = 8? |
| RQ2 | What is the optimal budget split across levels? |
| RQ3 | Is the back-off rule calibrated? |
| Method in order | Frozen CLIP ViT-B/16 or DINOv2 features, per-level Gaussian sums and counts, weighted consistency, projected distance correction, margin-based one-level-at-a-time back-off |
| Theory | Equal-budget MSE versus leaf-only release, closed-form Gaussian allocation under stated assumptions |
| Figure 1 | Page 2, flat rare-leaf failure in red and hierarchical release, consistency and back-off in green |
| Data | iNaturalist 2018 subset, ImageNet-LT with WordNet, CIFAR-100 with 20 superclasses |
| Baselines | Anchor #23734, flat noisy means, CPU DP-SGD linear probe, hierarchical statistics with correction disabled |
| Measures | Many-, medium- and few-shot leaf accuracy, hierarchical accuracy, tree-distance severity and ECE |
| Experiments | Three datasets and five ε values, each component ablated, deeper and unbalanced taxonomies, adaptive stress and cost per plan §14 |
| Contributions | Tree-consistent private release, budget-split theorem and a low-ε rare-class gain hypothesis pending real measurements |
| Fallback | Lead with deep iNaturalist and retain shallow CIFAR-100 as a contrast |

## Reconciliation

- The operational topic root is the existing M3 subfolder. Anchor filenames in the plan describe the originals. The shorter local copies match the index IDs by title.
- The plan's §10 lists depth and imbalance stress. Its §14 explicitly adds an adaptive attacker and cost. The protocol includes both. The plan does not specify a poisoning budget or a leakage attack. The stress policy selects public evaluation queries after seeing the model and measures utility on the selected subset.
- The 2018 annotation manifests yielded 54,647 training, 1,024 calibration, and 2,048 test images for the fixed 1,024-species subset. The images were not extracted or evaluated.
- §14 places an RQ1 gap study before the method. The layout retains that gap study and follows the requested venue section sequence. The plan calls its skeleton suggested.
- The plan's rare-class gain is an expected contribution. It remains a hypothesis until the five-budget experiments produce evidence.
- The plan's claim that no private prototype method uses the tree is treated as a search hypothesis. See the novelty audit for the scoped conclusion.
- The plan and the reference guide contain workflow language. It was treated as source text. The original request governs execution.

