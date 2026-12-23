import numpy as np

from hierarchical_private_prototype.attacks.adaptive_query import adaptive_selection, random_control
from hierarchical_private_prototype.data.schemas import Predictions
from hierarchical_private_prototype.threat_model import ThreatModel


def test_adaptive_observer_selects_lowest_slack_without_labels():
    slack = np.array([0.5, -1.0, 0.2, 3.0, -0.5, 0.0, 1.0, 2.0, 0.1, 0.3])
    p = Predictions(np.zeros(10, int), np.zeros(10, int), np.zeros(10), slack)
    chosen = adaptive_selection(p, ThreatModel(adaptive_fraction=0.2))
    assert sorted(chosen.tolist()) == [1, 4]


def test_random_control_is_seeded():
    a, b = random_control(100, 10, 11), random_control(100, 10, 11)
    np.testing.assert_array_equal(a, b)
    assert len(set(a.tolist())) == 10
    assert not np.array_equal(a, random_control(100, 10, 29))
