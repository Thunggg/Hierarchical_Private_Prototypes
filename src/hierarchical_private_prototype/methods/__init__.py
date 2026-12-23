"""Core method: one module per step of Algorithm 1 (Hierarchical Private Prototypes).

=========================  =========================================  ======================
Algorithm 1 line / Eq.     Draft object                               Module
=========================  =========================================  ======================
line 1                     bounded frozen features                    ``features``
line 2, Eq. (1)            per-depth Gaussian sums and counts         ``release``
Prop. 1                    zCDP accounting and conversion             ``privacy``
line 3, Eq. (2), Lemma 1   WLS consistency and marginal factors h_v   ``consistency``
Theorem 3                  Gaussian level allocation                  ``allocation``
line 4, Eq. (3)            projected distance correction              ``pdc``
line 4, Eq. (4), l. 5-13   radii and noise-calibrated back-off        ``backoff``
all                        end-to-end classifier                      ``hpp``
=========================  =========================================  ======================
"""
