"""Numerical checks of every formal statement in the draft.

Each ``check_*`` function evaluates a stated bound or identity on small
instances (closed form, exact linear algebra, or Monte Carlo with a stated
tolerance) and returns a JSON-serialisable dict with ``passed``. A failing
check is reported as a possible paper inconsistency, never hidden.

Extends the drafting scaffold ``paper/code/verify_math.py``.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from itertools import product
from typing import Any

import numpy as np
from scipy import stats as st
from scipy.optimize import minimize

from ..data.schemas import ReconciledRelease
from ..data.tree import Tree, balanced_paths
from ..methods.allocation import allocation_coefficients, balanced_objective, balanced_split, pooled_precisions
from ..methods.backoff import predict, release_radii, score_variances
from ..methods.consistency import reconcile, wls_dense
from ..methods.features import bound_features
from ..methods.pdc import PrototypeSet, build_prototypes, clean_prototypes
from ..methods.privacy import account_release, accountant_epsilon, epsilon_for_rho, noise_constants, rho_for_epsilon
from ..methods.release import flat_release, hierarchical_release, sufficient_statistics
from ..metrics.statistics import clopper_pearson
from . import bounds

UNBALANCED_PATHS = [["a", "one"], ["a", "two"], ["b"], ["c", "d", "three"]]


def _ok(**kw: Any) -> dict[str, Any]:
    kw["passed"] = bool(kw.get("passed", True))
    return kw


# ------------------------------------------------------------------ Prop. 1
def check_privacy(dim: int = 16, draws: int = 20000, seed: int = 1) -> dict[str, Any]:
    """Proposition 1: zCDP ledger, conversion, accountant cross-check, noise law."""
    rng = np.random.default_rng(seed)
    tree = Tree.from_paths(UNBALANCED_PATHS)
    shares = np.array([0.1, 0.2, 0.3, 0.4])
    results: dict[str, Any] = {}
    worst_ledger, worst_conv, accountant_ok = 0.0, 0.0, True
    for eps in (0.5, 1, 2, 4, 8):
        rho = rho_for_epsilon(eps, 1e-6)
        ledger = account_release(rho * shares, dim).total
        worst_ledger = max(worst_ledger, abs(ledger - rho))
        worst_conv = max(worst_conv, abs(epsilon_for_rho(rho, 1e-6) - eps))
        acc = accountant_epsilon(rho * shares, dim, 1e-6)
        results[f"accountant_epsilon_at_{eps}"] = acc
        accountant_ok &= acc <= eps + 1e-6
    # noise law: Monte Carlo variance and normality per depth
    rho = rho_for_epsilon(1.0, 1e-6)
    a_s, a_n = noise_constants(dim)
    truth = np.zeros((tree.n_nodes, dim + 1))
    samples = np.stack([hierarchical_release(tree, truth, rho, shares, rng).values for _ in range(draws)])
    ratios, pvals = [], []
    for v in range(tree.n_nodes):
        expected_s = a_s / (rho * shares[tree.depth[v]])
        expected_n = a_n / (rho * shares[tree.depth[v]])
        ratios.append(samples[:, v, :-1].var() / expected_s)
        ratios.append(samples[:, v, -1].var() / expected_n)
        pvals.append(st.kstest(samples[:, v, 0] / math.sqrt(expected_s), "norm").pvalue)
    n_eff = samples.shape[0]
    tol = 6 * math.sqrt(2 / n_eff)  # ~6 SE of a sample variance ratio (count coordinate)
    passed = (worst_ledger < 1e-12 and worst_conv < 1e-9 and accountant_ok
              and max(abs(r - 1) for r in ratios) < tol and min(pvals) > 1e-4)
    return _ok(statement="Proposition 1 (One release)", max_ledger_error=worst_ledger,
               max_conversion_error=worst_conv, accountant_not_looser=accountant_ok,
               max_variance_ratio_deviation=float(max(abs(r - 1) for r in ratios)), tolerance=tol,
               min_ks_pvalue=float(min(pvals)), passed=passed, **results)


# ------------------------------------------------------- Lemma 1 / Def. 1
def check_recursion(seed: int = 2) -> dict[str, Any]:
    """Lemma 1 (two-pass recursion = dense WLS) and Definition 1 (consistency of the output)."""
    rng = np.random.default_rng(seed)
    worst_est, worst_h, consistent = 0.0, 0.0, True
    for paths in (UNBALANCED_PATHS, balanced_paths((3, 2, 2)), [list(p) for p in product("ab", "cde", "f")]):
        tree = Tree.from_paths(paths)
        shares = rng.uniform(0.05, 1.0, size=len(tree.frontier))
        y = rng.normal(size=(tree.n_nodes, 5))
        fast, h = reconcile(tree, shares, y)
        dense, h_dense = wls_dense(tree, shares, y)
        assert fast is not None
        worst_est = max(worst_est, float(np.max(np.abs(fast - dense))))
        worst_h = max(worst_h, float(np.max(np.abs(h - h_dense))))
        consistent &= tree.is_consistent(fast, atol=1e-10)
    passed = worst_est < 1e-10 and worst_h < 1e-12 and consistent
    return _ok(statement="Lemma 1 (Recursive reconciliation) + Definition 1 (Tree consistency)",
               max_estimate_error=worst_est, max_factor_error=worst_h, outputs_consistent=consistent, passed=passed)


# --------------------------------------------------------------- Theorem 2
def check_equal_budget(dim: int = 8, draws: int = 4000, seed: int = 3) -> dict[str, Any]:
    """Theorem 2: unbiasedness, risks d a_S h and a_n h, leaf penalty, internal condition, example, bound."""
    rng = np.random.default_rng(seed)
    tree = Tree.from_paths(UNBALANCED_PATHS)
    shares = np.array([0.35, 0.3, 0.1, 0.25])  # root share > 1/m_root triggers the condition
    rho = 2.0
    a_s, a_n = noise_constants(dim)
    truth = np.zeros((tree.n_nodes, dim + 1))
    truth[tree.leaf_nodes, -1] = [40, 12, 30, 5]
    truth = tree.aggregate(truth[tree.leaf_nodes])
    est: list[np.ndarray] = []
    for _ in range(draws):
        rel = hierarchical_release(tree, truth, rho, shares, rng)
        fit, _ = reconcile(tree, rel.shares, rel.values)  # type: ignore[arg-type]
        assert fit is not None
        est.append(fit)
    est_arr = np.stack(est)
    h = bounds.marginal_factors(tree, rho, shares)
    err = est_arr - truth[None]
    bias = np.abs(err.mean(axis=0))
    sum_mse = (err[:, :, :-1] ** 2).sum(axis=2).mean(axis=0)
    cnt_mse = (err[:, :, -1] ** 2).mean(axis=0)
    rel_sum = np.max(np.abs(sum_mse / bounds.sum_risk(dim, a_s, h) - 1))
    rel_cnt = np.max(np.abs(cnt_mse / bounds.count_risk(a_n, h) - 1))
    tol_sum = 6 * math.sqrt(2 / (draws * dim))
    tol_cnt = 6 * math.sqrt(2 / draws)
    bias_se = np.sqrt(a_s * h / draws).max()
    leaf_h = h[tree.leaf_nodes]
    leaf_ok = bool(np.all(leaf_h >= bounds.leaf_lower_bound(rho) - 1e-12))
    strict = bool(np.all(leaf_h > bounds.leaf_lower_bound(rho) + 1e-12))  # every leaf has a funded ancestor with a sibling leaf
    cond = bounds.internal_improvement_condition(tree, rho, shares)
    flat = bounds.flat_factors(tree, rho)
    improve_ok = bool(np.all(h[cond] < flat[cond]))
    # worked example (four leaves, root share rho/4, leaf share 3 rho/4)
    ex_tree = Tree.from_paths([["l1"], ["l2"], ["l3"], ["l4"]])
    ex_h = bounds.marginal_factors(ex_tree, rho, np.array([0.25, 0.75]))
    ex = bounds.four_leaf_example(rho)
    example_ok = (abs(ex_h[0] - ex["root_factor"]) < 1e-12 and np.allclose(ex_h[ex_tree.leaf_nodes], ex["leaf_factor"]))
    passed = (rel_sum < tol_sum and rel_cnt < tol_cnt and float(bias.max()) < 6 * bias_se and leaf_ok and strict
              and improve_ok and example_ok)
    return _ok(statement="Theorem 2 (Equal-budget error), linear part", max_rel_sum_risk_error=float(rel_sum),
               max_rel_count_risk_error=float(rel_cnt), tolerance_sum=tol_sum, tolerance_count=tol_cnt,
               leaf_lower_bound_holds=leaf_ok, leaf_penalty_strict=strict, internal_condition_nodes=int(cond.sum()),
               internal_improves_when_condition_holds=improve_ok, four_leaf_example_exact=bool(example_ok),
               passed=passed)


def _mean_mse(tree: Tree, truth: np.ndarray, rho: float, shares: np.ndarray | None, draws: int,
              rng: np.random.Generator, leaf: int) -> float:
    mu = truth[leaf, :-1] / truth[leaf, -1]
    errs = []
    for _ in range(draws):
        if shares is None:
            rel = flat_release(tree, truth, rho, rng)
            stat = ReconciledRelease(rel.values, rel.raw_factor, rho, None, True)
        else:
            rel = hierarchical_release(tree, truth, rho, shares, rng)
            fit, h = reconcile(tree, rel.shares, rel.values)  # type: ignore[arg-type]
            stat = ReconciledRelease(fit, h, rho, rel.shares, True)  # type: ignore[arg-type]
        means = build_prototypes(stat, 1.0, corrected=False, projected=True).means
        errs.append(float(np.sum((means[leaf] - mu) ** 2)))
    return float(np.mean(errs))


def check_mean_bound(dim: int = 6, draws: int = 3000, seed: int = 4) -> dict[str, Any]:
    """Theorem 2, Eq. (msebound) and small-noise expansion; Corollary 1 (interior leaf means)."""
    rng = np.random.default_rng(seed)
    tree = Tree.from_paths([["g", "a"], ["g", "b"], ["h", "c"], ["h", "d"]])
    shares = np.array([0.1, 0.2, 0.7])
    x = bound_features(rng.normal(size=(200, dim)))
    y = np.repeat(np.arange(4), [80, 50, 50, 20])
    truth = sufficient_statistics(tree, x, y)
    a_s, a_n = noise_constants(dim)
    leaf = int(tree.leaf_nodes[3])
    n = truth[leaf, -1]
    mu_sq = float(np.sum((truth[leaf, :-1] / n) ** 2))
    rows, bound_ok = [], True
    for rho in (0.05, 0.5, 5.0):
        h = bounds.marginal_factors(tree, rho, shares)[leaf]
        emp = _mean_mse(tree, truth, rho, shares, draws, rng, leaf)
        bnd = bounds.mean_mse_bound(dim, a_s, a_n, 1.0, h, n)
        bound_ok &= emp <= bnd
        rows.append({"rho": rho, "empirical": emp, "bound": bnd})
    # small-noise expansion at large rho: empirical / leading term -> 1
    rho_big = 500.0
    h_big = bounds.marginal_factors(tree, rho_big, shares)[leaf]
    lead = bounds.mean_mse_leading(dim, a_s, a_n, mu_sq, h_big, n)
    emp_big = _mean_mse(tree, truth, rho_big, shares, draws, rng, leaf)
    ratio = emp_big / lead
    # Corollary 1: coherent leaf mean MSE exceeds equal-budget flat for large rho
    flat_big = _mean_mse(tree, truth, rho_big, None, draws, rng, leaf)
    factor_ratio = h_big / (1.0 / rho_big)
    cor_ok = emp_big > flat_big and factor_ratio > 1.0
    se = math.sqrt(2.0 / draws) * 6  # loose MC tolerance for a chi-square-like mean
    passed = bound_ok and abs(ratio - 1) < se and cor_ok
    return _ok(statement="Theorem 2 Eq. (msebound) + small-noise term; Corollary 1", bound_rows=rows,
               small_noise_ratio=ratio, small_noise_tolerance=se, coherent_over_flat_factor=factor_ratio,
               coherent_mean_mse=emp_big, flat_mean_mse=flat_big, corollary_holds=bool(cor_ok), passed=passed)


# --------------------------------------------------------------- Theorem 3
def check_allocation(programs: int = 48, seed: int = 5) -> dict[str, Any]:
    """Theorem 3 closed form versus constrained numerical minimisation; eigenvalues u_k of B."""
    rng = np.random.default_rng(seed)
    tree = Tree.from_paths([list(p) for p in product("abc", "de", "fg")])
    sizes = np.array([12.0, 4.0, 2.0, 1.0])
    a = tree.incidence()
    blocks = [a[idx].T @ a[idx] for idx in tree.frontier]
    worst, pooled, eig_err = 0.0, 0, 0.0
    for _ in range(programs):
        w = np.exp(rng.normal(0, 2, size=4))
        workload = np.einsum("i,ijk->jk", w, blocks)

        def objective(s: np.ndarray, workload: np.ndarray = workload) -> float:
            info = np.einsum("i,ijk->jk", s, blocks)
            return float(np.trace(np.linalg.solve(info, workload)))

        formula = balanced_split(sizes, w)
        co = allocation_coefficients(sizes, w)
        pooled += int(np.any(np.diff(co.r) > 0))
        res = minimize(lambda s, workload=workload: objective(s) / workload.trace(), np.full(4, 0.25), method="SLSQP",
                       bounds=[(0, 1)] * 3 + [(1e-8, 1)],
                       constraints=[{"type": "eq", "fun": lambda s: s.sum() - 1}],
                       options={"ftol": 1e-12, "maxiter": 400})
        worst = max(worst, (objective(formula) - res.fun * workload.trace()) / workload.trace())
        # closed-form objective sum beta_k/u_k equals the trace objective
        eig_err = max(eig_err, abs(balanced_objective(sizes, w, formula) - objective(formula)) / objective(formula))
        assert abs(formula.sum() - 1) < 1e-12 and np.all(formula >= -1e-14)
    # eigenvalues of B = A^T W A are u_k with multiplicity q_k
    s = np.array([0.1, 0.2, 0.3, 0.4])
    info = np.einsum("i,ijk->jk", s, blocks)
    eig = np.sort(np.linalg.eigvalsh(info))
    co = allocation_coefficients(sizes, np.ones(4))
    u = bounds.balanced_eigenvalues(sizes, s)
    expected = np.sort(np.repeat(u, co.q.astype(int)))
    eig_ok = bool(np.allclose(eig, expected))
    # q_k / c_k = m_0 for all k under the theorem's hypotheses -> r_k strictly decreasing (no pooling)
    ratio_const = bool(np.allclose(co.q / co.c, sizes[0]))
    # general pooling routine: KKT certificate from the proof of Theorem 3 and a numeric comparison
    pool_gap, kkt_ok = 0.0, True
    for _ in range(max(4, programs // 4)):
        beta = np.exp(rng.normal(0, 1.5, size=5))
        c = np.exp(rng.normal(0, 1.5, size=5))
        u_star = pooled_precisions(beta, c, 1.0)
        # lambda = (sum_J sqrt(B_J C_J) / rho)^2 equals beta_k / (c_k u_k^2) aggregated per block
        lam = float(np.sum(beta / u_star) / np.sum(c * u_star))  # sum beta/u = lambda sum c u at the optimum
        nu = np.cumsum(lam * c - beta / u_star**2)
        blocks_end = np.r_[np.flatnonzero(np.abs(np.diff(u_star)) > 1e-12), len(u_star) - 1]
        kkt_ok &= bool(np.all(nu >= -1e-9 * np.abs(beta / u_star**2).max()))
        kkt_ok &= bool(np.allclose(nu[blocks_end], 0.0, atol=1e-8 * np.abs(beta / u_star**2).max()))
        kkt_ok &= bool(np.all(np.diff(u_star) <= 1e-12) and abs(c @ u_star - 1) < 1e-12)
        cons = [{"type": "eq", "fun": lambda u, c=c: c @ u - 1.0}]
        cons += [{"type": "ineq", "fun": lambda u, k=k: u[k] - u[k + 1]} for k in range(4)]
        res = minimize(lambda u, beta=beta: float(np.sum(beta / u)), np.full(5, 1.0 / c.sum()), method="SLSQP",
                       bounds=[(1e-9, None)] * 5, constraints=cons, options={"ftol": 1e-13, "maxiter": 1000})
        pool_gap = max(pool_gap, (float(np.sum(beta / u_star)) - res.fun) / res.fun)
    # numeric solver tolerates ~1e-8 monotonicity violations, hence the loose numeric tolerance
    passed = worst < 2e-6 and eig_err < 1e-9 and eig_ok and kkt_ok and pool_gap < 1e-4
    return _ok(statement="Theorem 3 (Gaussian level allocation)", programs=programs, pooled_programs=pooled,
               max_relative_gap_to_numeric=float(worst), closed_form_objective_error=float(eig_err),
               eigenvalues_match=eig_ok, q_over_c_equals_m0=ratio_const,
               pooling_never_triggered_under_hypotheses=bool(pooled == 0 and ratio_const),
               general_pooling_max_relative_gap=float(pool_gap), general_pooling_kkt_certificate=kkt_ok,
               passed=passed)


# --------------------------------------------------------------- Prop. 4
def check_agreement(releases: int = 600, alpha: float = 0.1, seed: int = 6) -> dict[str, Any]:
    """Proposition 4 on a synthetic balanced control: event frequency and clean-margin agreement."""
    rng = np.random.default_rng(seed)
    tree = Tree.from_paths([["genus-a", "sp-1"], ["genus-a", "sp-2"], ["genus-b", "sp-3"], ["genus-b", "sp-4"]])
    centres = bound_features(np.array([[.9, .1, 0], [.7, -.2, .4], [-.8, .2, 0], [-.9, -.1, -.1]]))
    y = np.repeat(np.arange(4), [35, 200, 230, 35])
    x = bound_features(centres[y] + rng.normal(0, .04, size=(len(y), 3)))
    truth = sufficient_statistics(tree, x, y)
    clean = clean_prototypes(truth)
    rho = rho_for_epsilon(8, 1e-6)
    shares = np.array([0.08, 0.32, 0.60])
    queries = bound_features(np.vstack([centres, rng.normal(size=(48, 3))]))
    clean_scores = clean.scores(queries)
    violations, claims, wrong = 0, 0, 0
    pos = truth[:, -1] > 0
    for _ in range(releases):
        rel = hierarchical_release(tree, truth, rho, shares, rng)
        fit, h = reconcile(tree, rel.shares, rel.values)  # type: ignore[arg-type]
        protos = build_prototypes(ReconciledRelease(fit, h, rho, rel.shares, True))  # type: ignore[arg-type]
        radii = release_radii(protos, alpha)
        scores = protos.scores(queries)
        # radii event on statistics (what the union bound controls)
        stat_event = (np.all(np.linalg.norm(fit[:, :-1] - truth[:, :-1], axis=1) <= radii.s)  # type: ignore[index]
                      and np.all(np.abs(fit[:, -1] - truth[:, -1]) <= radii.c))  # type: ignore[index]
        violations += int(not stat_event)
        score_event = bool(np.all(np.abs(scores - clean_scores)[:, pos] <= radii.E[pos] + 1e-9))
        if stat_event and not score_event:
            wrong += 1  # would contradict the deterministic step of the proof
        pred = predict(tree, protos, radii, queries, backoff=True, backoff_mode="certified")
        for i, v in enumerate(pred.emitted):
            if v == 0:
                continue
            claims += 1
            if stat_event:
                fr = tree.frontier[tree.depth[v]]
                comp = [w for w in fr if w != v and pos[w]]
                if not (pos[v] and all(clean_scores[i, v] > clean_scores[i, w] for w in comp)):
                    wrong += 1
    upper = clopper_pearson(violations, releases)
    assert upper is not None
    passed = wrong == 0 and upper[0] <= alpha and claims > 0
    return _ok(statement="Proposition 4 (Simultaneous clean-score agreement)", releases=releases, alpha=alpha,
               event_failures=violations, failure_rate=violations / releases, failure_rate_cp95=list(upper),
               nonroot_claims_checked=claims, contradictions_on_event=wrong, passed=passed)


def check_score_variances(dim: int = 16, draws: int = 6000, seed: int = 4) -> dict[str, Any]:
    """Verify anchor #23734 Eq. (25) conditional score variance ``Var[g_v(x) | b_v]``."""
    rng = np.random.default_rng(seed)
    q = bound_features(rng.normal(size=(1, dim)), radius=1.0)[0]
    mu_cond = np.vstack([
        bound_features(rng.normal(size=(1, dim)), radius=0.6)[0],
        bound_features(rng.normal(size=(1, dim)), radius=0.2)[0],
    ])
    b = np.array([10.0, 25.0])
    h = np.array([0.4, 0.2])
    a_s = 1.0
    v = a_s * h / (b ** 2)

    z = rng.normal(0.0, 1.0, size=(draws, 2, dim)) * np.sqrt(a_s * h)[None, :, None]
    mu_hat = mu_cond[None, :, :] + z / b[None, :, None]
    g_draws = -np.sum((q[None, None, :] - mu_hat) ** 2, axis=2) + dim * v[None, :]
    emp_var = np.var(g_draws, axis=0, ddof=1)
    exact_var = 4.0 * v * np.sum((q[None, :] - mu_cond) ** 2, axis=1) + 2.0 * dim * (v ** 2)

    est_vars = np.vstack([
        score_variances(
            PrototypeSet(mu_hat[i], b, dim * v, b, h, a_s, 1.0, 1.0),
            q[None, :],
        )[0]
        for i in range(draws)
    ])
    mean_est_var = est_vars.mean(axis=0)
    tol = 6.0 * math.sqrt(2.0 / max(1, draws - 1))
    emp_rel_err = float(np.max(np.abs(emp_var - exact_var) / exact_var))
    est_rel_err = float(np.max(np.abs(mean_est_var - exact_var) / exact_var))
    passed = bool(np.all(est_vars >= 0.0) and np.all(np.isfinite(est_vars))
                  and emp_rel_err <= tol and est_rel_err <= tol)
    return _ok(
        statement="Anchor #23734 Eq. (25) (Conditional score variance)",
        draws=draws,
        dim=dim,
        empirical_var=emp_var.tolist(),
        exact_var=exact_var.tolist(),
        mean_estimated_var=mean_est_var.tolist(),
        empirical_rel_err=emp_rel_err,
        estimated_rel_err=est_rel_err,
        tol=tol,
        passed=passed,
    )


ALL_CHECKS: dict[str, Callable[..., dict[str, Any]]] = {
    "prop1_one_release": check_privacy,
    "lemma1_def1_recursion_consistency": check_recursion,
    "thm2_equal_budget_linear": check_equal_budget,
    "thm2_cor1_mean_bound": check_mean_bound,
    "thm3_allocation": check_allocation,
    "prop4_agreement": check_agreement,
    "calibrated_score_variance": check_score_variances,
}

QUICK_KWARGS: dict[str, dict[str, Any]] = {
    "prop1_one_release": {"draws": 4000},
    "thm2_equal_budget_linear": {"draws": 1500},
    "thm2_cor1_mean_bound": {"draws": 1200},
    "thm3_allocation": {"programs": 12},
    "prop4_agreement": {"releases": 200},
    "calibrated_score_variance": {"draws": 1500},
}


def run_all(quick: bool = False) -> dict[str, dict[str, Any]]:
    return {name: fn(**(QUICK_KWARGS.get(name, {}) if quick else {})) for name, fn in ALL_CHECKS.items()}
