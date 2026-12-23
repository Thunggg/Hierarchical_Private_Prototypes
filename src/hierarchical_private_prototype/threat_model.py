"""Explicit threat model (draft Assumption 1 and "Threat model" paragraph).

Every mechanism, baseline and the adaptive-query stress read the privacy
parameters and observer capabilities from a ``ThreatModel`` instance built
from the ``threat_model`` section of the config.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .methods.privacy import epsilon_for_rho, rho_for_epsilon


@dataclass(frozen=True)
class ThreatModel:
    # Privacy unit and neighbouring relation (Assumption 1)
    privacy_unit: str = "one labelled training example"
    adjacency: str = "add/remove one labelled example"
    model: str = "central (trusted curator sees raw records)"
    releases: int = 1  # one release; repeated scoring is postprocessing
    # Public, data-independent inputs (Assumption 1)
    public_inputs: tuple[str, ...] = ("taxonomy", "encoder checkpoint", "clipping radius R",
                                      "allocation weights", "hyperparameters", "shot-bin manifests")
    # Observer (adversary) capabilities
    observer_can: tuple[str, ...] = ("inspect the released model",
                                     "choose an arbitrary adaptive sequence of queries")
    observer_cannot: tuple[str, ...] = ("access curator state", "alter the training set",
                                        "alter taxonomy or checkpoint")
    # Out of scope (Section "Threat model")
    out_of_scope: tuple[str, ...] = ("privacy of a queried image", "multiple records per person",
                                     "participation in pretraining", "finite-precision noise attacks")
    # Budget
    epsilons: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)
    delta: float = 1e-6
    # Adaptive-query stress (Appendix B): success criterion of the observer is
    # to expose poor utility or trivial back-off on selected queries; it is
    # not a membership-inference attack.
    adaptive_fraction: float = 0.10
    adaptive_success_metrics: tuple[str, ...] = ("distance", "root")
    extra: dict[str, Any] = field(default_factory=dict)

    def rho(self, epsilon: float) -> float:
        return rho_for_epsilon(epsilon, self.delta)

    def guarantee(self, epsilon: float) -> dict[str, float]:
        rho = self.rho(epsilon)
        return {"epsilon": epsilon, "delta": self.delta, "rho": rho,
                "epsilon_from_rho": epsilon_for_rho(rho, self.delta)}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> ThreatModel:
        cfg = dict(cfg or {})
        for key in ("epsilons", "public_inputs", "observer_can", "observer_cannot", "out_of_scope",
                    "adaptive_success_metrics"):
            if key in cfg:
                cfg[key] = tuple(cfg[key])
        if cfg.get("releases", 1) != 1:
            raise ValueError("the draft analyses exactly one release; more releases need new accounting")
        return cls(**cfg)
