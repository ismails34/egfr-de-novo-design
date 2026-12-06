"""Predictive Surrogate Models (`PotencyEnsemble` & Docking Surrogate)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.models.potency_ensemble import (
        MemberMetrics,
        PotencyEnsemble,
        PotencyPredictionBatch,
        SplitEnsembleReport,
        compute_inverse_variance_weights,
        compute_max_train_tanimoto,
        fit_variance_scale_on_val,
        run_step5_training,
        train_potency_ensemble_for_seed,
    )

__all__ = [
    "MemberMetrics",
    "PotencyEnsemble",
    "PotencyPredictionBatch",
    "SplitEnsembleReport",
    "compute_inverse_variance_weights",
    "compute_max_train_tanimoto",
    "fit_variance_scale_on_val",
    "run_step5_training",
    "train_potency_ensemble_for_seed",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.models import potency_ensemble

        return getattr(potency_ensemble, name)
    raise AttributeError(f"module 'src.models' has no attribute {name!r}")
