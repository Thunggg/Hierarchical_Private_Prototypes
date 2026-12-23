# Reviewer-style audit

**Summary.** The submission studies M3 precisely. A one-shot example-level DP release produces a prototype at each node of a public label tree. Its three contributions are tree-consistent sufficient statistics and covariance-based back-off, a balanced-tree formula for the weighted Gaussian level allocation, and a three-dataset protocol for testing rare-leaf gains and calibration.

**Originality.** The closest existing components are PDC (#23734), hierarchy-based climbing (Goren et al. and #52687), linear consistency and strategy-dependent covariance (Hay et al. and Li et al.), hierarchical Gaussian regression (Ghazi et al.), and weighted DP budget allocation (Qardaji et al. and Ko et al.). The joint use of reconciled sum/count variances in distance correction and selective inference is the manuscript's point of departure. The bibliography and novelty audit explain those distinctions. The two-pass computation, generic consistency and distance correction are prior components.

**Soundness.** The same-budget result exposes the cost of spending some of the budget above the leaves. The Gaussian level split is proved for a fixed balanced linear workload. That theory gives no reason to expect higher leaf accuracy at small ε. The confidence interval handles a random denominator and projection but can be conservative, especially with thousands of competitors. Check the rate of root-only outputs and the specificity-matched trade-off before drawing conclusions.

**Evaluation.** The locked grid, four baselines, matched flat back-off, three ablations and adaptive query selection are implemented. Synthetic checks verify the tree solver, interval logic and pipeline. Results from the actual image benchmarks are absent. A reviewer cannot yet assess efficacy, run-to-run variation, semantic quality of ancestors, calibration across shot groups, or runtime on the declared hardware. A result centered on severe-error reduction at a controlled coverage may be stronger than a leaf-gain claim if the primary hypothesis fails.

**Threat model.** The attacker selects ambiguous public queries after release. This is a utility stress, with the score guarantee addressing agreement with a clean classifier. Stronger promises about corruption, membership auditing, or individual-level privacy would require a different model.

**Presentation.** The official ICML 2027 style, figure pages and complete bibliography were checked. The draft includes impact and AI disclosure sections and marked experiment placeholders. Page positions and rendering status are in the venue and figure audits. Filing requires actual benchmark outcomes, a refreshed anchor check, and independent author review of the theory, implementation, and disclosure.

