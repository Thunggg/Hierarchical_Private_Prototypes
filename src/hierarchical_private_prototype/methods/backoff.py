"""Noise-calibrated back-off (draft Eq. 4, Algorithm 1, and anchor #23734 Eq. 25).

Three explicit back-off modes are supported:

* ``"certified"`` (original Algorithm 1, Eq. 4):
  Release-only radii with ``t = log(3|V|/alpha)``:

      s_v = sqrt(a_S h_v) (sqrt(d) + sqrt(2t))
      c_v = sqrt(2 t a_n h_v)
      e_v = min{2R, (s_v + R c_v) / max(1, n_hat_v)}
      E_v = 4 R e_v + kappa_v

  At each frontier, emit ``v`` if ``g_v - E_v > max_{w != v} (g_w + E_w)``,
  ``n_hat_v - c_v > 0`` and ``v`` is not an exhausted padding alias. Preserves
  Proposition 4 (uniform simultaneous clean-score agreement), but triggers
  frontier blocking (finding B1) whenever any node on the frontier has
  ``4 R e_w + 2 kappa_w >= 4 R^2``.

* ``"calibrated"`` (primary empirical rule, anchor #23734 Eq. 25):
  Computes the conditional sum-noise variance of each score at fixed
  denominator ``b_v``:

      v_v = a_S h_v / b_v^2
      Var[g_v(x) | b_v] ~= 4 v_v max(||x - mu_hat_v||^2 - d v_v, 0) + 2 d v_v^2

  and emits ``v`` on its frontier if ``z_margin > Phi^{-1}(1 - alpha)`` (or an
  explicit ``z_threshold``), where
  ``z_margin = (g_v - g_{w*}) / sqrt(Var[g_v] + Var[g_{w*}] + eps)``.
  Drops Proposition 4's uniform post-release worst-case guarantee in exchange
  for non-trivial long-tailed utility.

* ``"certified_resolved"``:
  Same Eq. (4) interval test as ``"certified"``, except competitors ``w != v``
  are restricted to resolved-support nodes (``n_hat_w - c_w > 0``) and the full
  score upper bound ``full_g_w + E_w`` is clipped to ``[-4 R^2, 0]``. Weakens
  Proposition 4 to beating every resolved-support clean competitor on its
  frontier (not unresolved nodes).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

from ..data.schemas import Predictions
from ..data.tree import Tree
from .features import bound_features
from .pdc import PrototypeSet

# Value used for a margin with no competitor on the frontier (single-node frontier).
NO_COMPETITOR_MARGIN = 8.0

BACKOFF_MODES = ("certified", "calibrated", "certified_resolved")


@dataclass
class Radii:
    t: float
    s: np.ndarray
    c: np.ndarray
    e: np.ndarray
    E: np.ndarray
    supported: np.ndarray  # n_hat_v - c_v > 0


def release_radii(protos: PrototypeSet, alpha: float, include_correction: bool = True) -> Radii:
    """Eq. (4). ``include_correction`` adds kappa_v to E_v (zero kappa leaves it unchanged)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    n_nodes, dim = protos.means.shape
    t = math.log(3 * n_nodes / alpha)
    s = np.sqrt(protos.a_s * protos.h) * (math.sqrt(dim) + math.sqrt(2 * t))
    c = np.sqrt(2 * t * protos.a_n * protos.h)
    e = np.minimum(2 * protos.radius, (s + protos.radius * c) / np.maximum(1.0, protos.counts))
    big_e = 4 * protos.radius * e + (protos.correction if include_correction else 0.0)
    return Radii(t, s, c, e, big_e, protos.counts - c > 0)


def blocking_nodes(protos: PrototypeSet, radii: Radii) -> np.ndarray:
    """Release-only mask of nodes that block every emission on their frontier.

    For any query in the R-ball, g_v - E_v = -||x - mu_v||^2 - 4R e_v <= 0 and
    g_w + E_w >= -4R^2 + 4R e_w + 2 kappa_w. Hence if some w on a frontier has
    4R e_w + 2 kappa_w >= 4R^2, no other node on that frontier can satisfy
    line 8 of Algorithm 1 (audits/math_to_code_audit.md, finding B1).
    """
    r = protos.radius
    return 4 * r * radii.e + 2 * protos.correction >= 4 * r**2


def blocked_frontiers(tree: Tree, protos: PrototypeSet, radii: Radii) -> np.ndarray:
    """Per depth: True if at least two nodes and one of them blocks the frontier (diagnostic B1).

    A frontier with exactly one blocking node can still emit that node itself
    only if every other node is non-blocking; we flag the frontier whenever a
    blocker exists, which is the condition reported in the run rows.
    """
    mask = blocking_nodes(protos, radii)
    return np.array([len(f) > 1 and bool(mask[f].any()) for f in tree.frontier])


def candidate_margin(scores: np.ndarray, position: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """(g_v - E_v) - max_{w != v} (g_w + E_w) for the candidate column ``position`` of each row."""
    rows = np.arange(len(scores))
    upper = scores + radius[None, :]
    if scores.shape[1] == 1:
        return np.full(len(scores), NO_COMPETITOR_MARGIN)
    masked = upper.copy()
    masked[rows, position] = -np.inf
    return scores[rows, position] - radius[position] - masked.max(axis=1)


def resolved_candidate_margin(
    full_scores: np.ndarray,
    position: np.ndarray,
    radius: np.ndarray,
    supported: np.ndarray,
    r: float,
) -> np.ndarray:
    """Certified-resolved margin comparing ``full_g_v - E_v`` against resolved competitors only.

    The upper bound ``full_g_w + E_w`` is clipped to ``[-4 R^2, 0]`` (since any
    clean score ``-||x - mu_w||^2`` lies in ``[-4 R^2, 0]``), and unsupported
    competitors (``~supported[w]``) are excluded.
    """
    if full_scores.shape[1] == 1:
        return np.full(len(full_scores), NO_COMPETITOR_MARGIN)
    rows = np.arange(len(full_scores))
    r2 = float(r) ** 2
    upper = np.clip(full_scores + radius[None, :], -4.0 * r2, 0.0)
    upper[:, ~supported] = -np.inf
    upper[rows, position] = -np.inf
    best_other = upper.max(axis=1)
    out = full_scores[rows, position] - radius[position] - best_other
    # If every competitor w != v is unsupported, there is no resolved competitor to beat.
    no_comp = np.isneginf(best_other)
    if np.any(no_comp):
        out = np.where(no_comp, NO_COMPETITOR_MARGIN, out)
    return out


def score_variances(protos: PrototypeSet, q: np.ndarray, sq_dist: np.ndarray | None = None) -> np.ndarray:
    """Conditional sum-noise variance ``Var[g_v(x) | b_v]`` per anchor #23734 Eq. (25).

    Uses reconciled sum variance ``v_v = a_S h_v / b_v^2`` (at fixed denominator
    ``b_v = protos.denominators``):

        sq_dist_clean = max(||x - mu_hat_v||^2 - d * v_v, 0)
        Var[g_v(x) | b_v] = 4 * v_v * sq_dist_clean + 2 * d * v_v^2

    Computes ``||x - mu_hat_v||^2`` directly from ``q`` and ``protos.means`` so
    it never drops ``-||x||^2`` and is invariant to ``protos.correction``.
    """
    dim = protos.means.shape[1]
    v = protos.a_s * protos.h / (protos.denominators ** 2)
    if sq_dist is None:
        q_norm2 = np.sum(q * q, axis=1, keepdims=True)
        m_norm2 = np.sum(protos.means * protos.means, axis=1, keepdims=True).T
        sq_dist = np.maximum(q_norm2 - 2.0 * (q @ protos.means.T) + m_norm2, 0.0)
    else:
        sq_dist = np.maximum(sq_dist, 0.0)
    sq_dist_clean = np.maximum(sq_dist - dim * v[None, :], 0.0)
    return 4.0 * v[None, :] * sq_dist_clean + 2.0 * dim * (v[None, :] ** 2)


def z_threshold_for_alpha(alpha: float) -> float:
    """Gaussian one-sided quantile ``Phi^{-1}(1 - alpha)`` for calibrated back-off."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    return float(ndtri(1.0 - alpha))


def z_score_margin(
    scores: np.ndarray,
    score_vars: np.ndarray,
    position: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Normalised score margin ``(g_v - g_{w*}) / sqrt(Var[g_v] + Var[g_{w*}] + eps)``.

    Uses ``w* = argmax_{w != v} g_w`` with the same public tie-breaking order as
    ``argmax``. Omitting the WLS parent/sibling cross-covariance term
    ``-2 Cov(g_v, g_{w*})`` is an approximation: conservative when sibling
    errors are positively correlated, and exact for the independent flat
    comparator.
    """
    if scores.shape[1] == 1:
        return np.full(len(scores), NO_COMPETITOR_MARGIN)
    rows = np.arange(len(scores))
    masked = scores.copy()
    masked[rows, position] = -np.inf
    runner_up = masked.argmax(axis=1)
    diff = scores[rows, position] - scores[rows, runner_up]
    denom = np.sqrt(score_vars[rows, position] + score_vars[rows, runner_up] + eps)
    return diff / denom


def _resolve_alpha(radii: Radii, n_nodes: int, alpha: float | None) -> float:
    if alpha is not None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must lie in (0, 1)")
        return float(alpha)
    inferred = 3.0 * n_nodes * math.exp(-radii.t)
    return float(min(1.0 - 1e-12, max(1e-12, inferred)))


def predict(
    tree: Tree,
    protos: PrototypeSet,
    radii: Radii,
    x: np.ndarray,
    backoff: bool = True,
    batch_size: int = 256,
    backoff_mode: str = "certified",
    z_threshold: float | None = None,
    alpha: float | None = None,
    require_positive_count: bool = False,
) -> Predictions:
    """Algorithm 1 (and calibrated / certified-resolved variants) for a batch of queries.

    ``backoff=False`` returns the arg-max leaf (forced-leaf prediction) with
    the zero-radius leaf margin as its confidence, as for flat baselines.
    """
    if backoff_mode not in BACKOFF_MODES:
        raise ValueError(f"backoff_mode must be one of {BACKOFF_MODES}, got {backoff_mode!r}")

    tau = 0.0
    if backoff and backoff_mode == "calibrated":
        tau = float(z_threshold) if z_threshold is not None else z_threshold_for_alpha(
            _resolve_alpha(radii, tree.n_nodes, alpha)
        )

    emitted_all, forced_all, margin_all, slack_all = [], [], [], []
    alias = tree.leaf_alias_mask()
    leaf_level = tree.height
    for start in range(0, len(x), batch_size):
        q = bound_features(x[start:start + batch_size], protos.radius)
        scores = protos.scores(q)
        leaves = tree.frontier[leaf_level]
        pos = scores[:, leaves].argmax(axis=1)  # Algorithm 1 line 5
        candidate = leaves[pos].copy()
        forced_all.append(candidate.copy())

        if backoff_mode == "calibrated":
            q_vars = score_variances(protos, q)
            slack_all.append(z_score_margin(scores[:, leaves], q_vars[:, leaves], pos))
        elif backoff_mode == "certified_resolved":
            full_scores = protos.full_scores(q)
            slack_all.append(
                resolved_candidate_margin(full_scores[:, leaves], pos, radii.E[leaves], radii.supported[leaves], protos.radius)
            )
        else:
            slack_all.append(candidate_margin(scores[:, leaves], pos, radii.E[leaves]))

        if not backoff:
            emitted_all.append(candidate)
            margin_all.append(candidate_margin(scores[:, leaves], pos, np.zeros(len(leaves))))
            continue

        emitted = np.zeros(len(candidate), dtype=np.int64)  # root fallback (line 13)
        confidence = np.zeros(len(candidate))
        active = np.ones(len(candidate), dtype=bool)
        for level in range(leaf_level, 0, -1):  # while v != root (line 6)
            current = np.flatnonzero(active)
            if not current.size:
                break
            frontier = tree.frontier[level]
            nodes = candidate[current]
            local = np.searchsorted(frontier, nodes)
            eligible = (level == leaf_level) | ~alias[nodes]

            if backoff_mode == "calibrated":
                margin = z_score_margin(
                    scores[np.ix_(current, frontier)],
                    q_vars[np.ix_(current, frontier)],
                    local,
                )
                pos_ok = (protos.counts[nodes] > 0) if require_positive_count else np.ones(len(nodes), dtype=bool)
                accept = (margin > tau) & pos_ok & eligible
            elif backoff_mode == "certified_resolved":
                margin = resolved_candidate_margin(
                    full_scores[np.ix_(current, frontier)],
                    local,
                    radii.E[frontier],
                    radii.supported[frontier],
                    protos.radius,
                )
                accept = (margin > 0) & radii.supported[nodes] & eligible
            else:
                margin = candidate_margin(scores[np.ix_(current, frontier)], local, radii.E[frontier])  # line 7
                accept = (margin > 0) & radii.supported[nodes] & eligible  # line 8

            accepted = current[accept]
            emitted[accepted] = nodes[accept]  # line 9
            confidence[accepted] = margin[accept]
            active[accepted] = False
            candidate[current[~accept]] = tree.parent[nodes[~accept]]  # line 11
        emitted_all.append(emitted)
        margin_all.append(confidence)
    return Predictions(*(np.concatenate(v) for v in (emitted_all, forced_all, margin_all, slack_all)))


def predict_calibrated_sweep(
    tree: Tree,
    protos: PrototypeSet,
    x: np.ndarray,
    alphas: list[float] | tuple[float, ...],
    batch_size: int = 256,
    require_positive_count: bool = False,
) -> dict[float, Predictions]:
    """Evaluate calibrated back-off across many ``alpha`` thresholds in one pass.

    Returns ``{alpha: Predictions}`` bit-for-bit equivalent to calling
    ``predict(..., backoff=True, backoff_mode='calibrated', alpha=alpha)``
    for each ``alpha``, while computing ``scores`` and ``score_variances`` once.
    """
    alpha_list = [float(a) for a in alphas]
    taus = {a: z_threshold_for_alpha(a) for a in alpha_list}
    alias = tree.leaf_alias_mask()
    leaf_level = tree.height
    leaves = tree.frontier[leaf_level]

    per_alpha_emitted: dict[float, list[np.ndarray]] = {a: [] for a in alpha_list}
    per_alpha_margin: dict[float, list[np.ndarray]] = {a: [] for a in alpha_list}
    forced_all: list[np.ndarray] = []
    slack_all: list[np.ndarray] = []

    for start in range(0, len(x), batch_size):
        q = bound_features(x[start:start + batch_size], protos.radius)
        bs = len(q)
        scores = protos.scores(q)
        q_vars = score_variances(protos, q)
        pos = scores[:, leaves].argmax(axis=1)
        candidate = leaves[pos].copy()
        forced_all.append(candidate.copy())
        slack_all.append(z_score_margin(scores[:, leaves], q_vars[:, leaves], pos))

        path_nodes = np.zeros((leaf_level, bs), dtype=np.int64)
        path_margins = np.full((leaf_level, bs), -np.inf, dtype=np.float64)
        cur = candidate.copy()
        for idx, level in enumerate(range(leaf_level, 0, -1)):
            frontier = tree.frontier[level]
            local = np.searchsorted(frontier, cur)
            eligible = (level == leaf_level) | ~alias[cur]
            margin = z_score_margin(scores[:, frontier], q_vars[:, frontier], local)
            pos_ok = (protos.counts[cur] > 0) if require_positive_count else np.ones(bs, dtype=bool)
            valid = eligible & pos_ok
            path_nodes[idx] = cur
            path_margins[idx] = np.where(valid, margin, -np.inf)
            cur = tree.parent[cur]

        for a in alpha_list:
            tau = taus[a]
            accept_mat = path_margins > tau
            any_accept = accept_mat.any(axis=0)
            first_idx = accept_mat.argmax(axis=0)
            col = np.arange(bs)
            emitted = np.where(any_accept, path_nodes[first_idx, col], 0)
            conf = np.where(any_accept, path_margins[first_idx, col], 0.0)
            per_alpha_emitted[a].append(emitted)
            per_alpha_margin[a].append(conf)

    forced_cat = np.concatenate(forced_all) if forced_all else np.zeros(0, dtype=np.int64)
    slack_cat = np.concatenate(slack_all) if slack_all else np.zeros(0, dtype=np.float64)
    return {
        a: Predictions(
            np.concatenate(per_alpha_emitted[a]) if per_alpha_emitted[a] else np.zeros(0, dtype=np.int64),
            forced_cat.copy(),
            np.concatenate(per_alpha_margin[a]) if per_alpha_margin[a] else np.zeros(0, dtype=np.float64),
            slack_cat.copy(),
        )
        for a in alpha_list
    }
