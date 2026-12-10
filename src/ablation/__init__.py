"""Phase 6A - the B0-B4 x seed ablation matrix and the beta sensitivity sweep."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.ablation.arms import Arm, beta_sweep_arms, enumerate_arms, matrix_arms
    from src.ablation.runner import ArmResult, run_ablation_matrix, run_arm

__all__ = [
    "Arm",
    "ArmResult",
    "beta_sweep_arms",
    "enumerate_arms",
    "matrix_arms",
    "run_ablation_matrix",
    "run_arm",
]

_ARMS = {"Arm", "beta_sweep_arms", "enumerate_arms", "matrix_arms"}


def __getattr__(name: str) -> Any:
    if name in _ARMS:
        from src.ablation import arms

        return getattr(arms, name)
    if name in __all__:
        from src.ablation import runner

        return getattr(runner, name)
    raise AttributeError(f"module 'src.ablation' has no attribute {name!r}")
