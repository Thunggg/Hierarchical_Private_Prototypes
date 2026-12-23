"""Numerical checks of every formal statement (quick sizes). A failure is a possible paper inconsistency."""
import numpy as np
import pytest

from hierarchical_private_prototype.data.tree import Tree
from hierarchical_private_prototype.methods.allocation import allocation_coefficients, pooled_precisions
from hierarchical_private_prototype.theory import bounds
from hierarchical_private_prototype.theory.checks import ALL_CHECKS, QUICK_KWARGS


@pytest.mark.parametrize("name", sorted(ALL_CHECKS))
def test_formal_statement(name):
    result = ALL_CHECKS[name](**QUICK_KWARGS.get(name, {}))
    assert result["passed"], result


def test_four_leaf_example_closed_form():
    tree = Tree.from_paths([["l1"], ["l2"], ["l3"], ["l4"]])
    h = bounds.marginal_factors(tree, 3.0, np.array([0.25, 0.75]))
    ex = bounds.four_leaf_example(3.0)
    assert h[0] == pytest.approx(ex["root_factor"]) and h[tree.leaf_nodes[0]] == pytest.approx(ex["leaf_factor"])
    assert ex["root_factor"] < ex["root_flat"] and ex["leaf_factor"] > ex["leaf_flat"]


def test_pooling_vacuous_under_theorem_hypotheses():
    """Finding T3-a: q_k / c_k = m_0, so r_k is strictly decreasing for positive weights."""
    rng = np.random.default_rng(0)
    for sizes in ([12, 4, 2, 1], [27, 9, 3, 1], [6, 1]):
        co = allocation_coefficients(sizes, np.exp(rng.normal(size=len(sizes))))
        np.testing.assert_allclose(co.q / co.c, sizes[0])
        assert np.all(np.diff(co.r) < 0)


def test_pooling_routine_handles_increasing_ratios():
    u = pooled_precisions([1.0, 4.0], [1.0, 1.0])  # r increases -> one pooled block
    assert u[0] == pytest.approx(u[1]) and u.sum() == pytest.approx(1.0)


def test_mean_bound_requires_positive_count():
    with pytest.raises(ValueError):
        bounds.mean_mse_bound(4, 1.0, 1.0, 1.0, 0.1, 0.0)
