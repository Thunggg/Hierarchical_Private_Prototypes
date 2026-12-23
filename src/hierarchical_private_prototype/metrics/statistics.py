"""Repeated-seed statistics (draft Appendix B "Public calibration and shot groups").

The draft reports mean and sample SD over three paired mechanism seeds and
absolute paired differences in percentage points. We also provide a
t-interval and Clopper-Pearson intervals for rates on one evaluation set.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import mean, stdev

from scipy import stats as _st


def mean_sd(values: Sequence[float]) -> tuple[float, float] | None:
    """Mean and sample SD (ddof = 1); ``None`` if fewer than two values."""
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if len(vals) < 2:
        return None
    return mean(vals), stdev(vals)


def t_interval(values: Sequence[float], level: float = 0.95) -> tuple[float, float] | None:
    vals = [float(v) for v in values if v is not None]
    if len(vals) < 2:
        return None
    m, s = mean(vals), stdev(vals)
    half = _st.t.ppf(0.5 + level / 2, len(vals) - 1) * s / math.sqrt(len(vals))
    return m - half, m + half


def paired_differences(a: dict[int, float], b: dict[int, float]) -> list[float]:
    """Per-seed a - b over seeds present in both (paired across mechanism seeds)."""
    return [a[s] - b[s] for s in sorted(set(a) & set(b)) if a[s] is not None and b[s] is not None]


def clopper_pearson(successes: int, trials: int, level: float = 0.95) -> tuple[float, float] | None:
    if trials <= 0:
        return None
    alpha = 1 - level
    lo = 0.0 if successes == 0 else float(_st.beta.ppf(alpha / 2, successes, trials - successes + 1))
    hi = 1.0 if successes == trials else float(_st.beta.ppf(1 - alpha / 2, successes + 1, trials - successes))
    return lo, hi
