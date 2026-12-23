"""Baselines of the draft (Section 5.1, "Privacy and baselines").

Direct implementations (fully specified by the draft or anchor #23734):
``flat_noisy``, ``flat_pdc`` (with the matched-back-off variant
``flat_matched``), ``hier_uncorrected`` and ``dp_sgd_probe``. Wrappers for
external code live in ``external_wrappers``; ``dummy`` is for tests only.
"""
from .base import MECHANISMS, MechanismContext, get_mechanism

__all__ = ["MECHANISMS", "MechanismContext", "get_mechanism"]
