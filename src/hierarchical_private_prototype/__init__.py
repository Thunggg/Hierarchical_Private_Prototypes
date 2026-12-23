"""Hierarchical Private Prototypes: Sharing Budget along the Label Tree.

Reference implementation of the ICML 2027 draft (topic M3). The package
implements the one-shot hierarchical Gaussian release (Eq. 1), weighted
least-squares consistency (Eq. 2, Lemma 1), projected distance correction
with reconciled variance (Eq. 3), noise-calibrated back-off (Eq. 4,
Algorithm 1), the balanced allocation theorem (Theorem 3), baselines,
metrics and the experiment runners that produce every table and data figure
of the draft.

No paper-level experimental result is shipped with this package.
"""

__version__ = "0.1.0"

PAPER_TITLE = "Hierarchical Private Prototypes: Sharing Budget along the Label Tree"
SYNTHETIC_LABEL = "synthetic smoke-test output, not a paper result"

__all__ = ["__version__", "PAPER_TITLE", "SYNTHETIC_LABEL"]
