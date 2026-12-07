"""Generative Reinforcement Learning (`REINVENT4` + Murcko Scaffold Memory + Reward Bridge)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.rl.reinvent_driver import (
        RLRunResult,
        RLStepMetrics,
        annotate_novelty_and_scaffolds,
        load_diversity_state,
        run_reinvent_rl,
        run_step7_smoke_verification,
        save_diversity_state,
    )
    from src.rl.reinvent_env import ReinventEnvironment, ensure_reinvent4_ready

__all__ = [
    "RLRunResult",
    "RLStepMetrics",
    "ReinventEnvironment",
    "annotate_novelty_and_scaffolds",
    "ensure_reinvent4_ready",
    "load_diversity_state",
    "run_reinvent_rl",
    "run_step7_smoke_verification",
    "save_diversity_state",
]


def __getattr__(name: str) -> Any:
    if name in ("ReinventEnvironment", "ensure_reinvent4_ready"):
        from src.rl import reinvent_env

        return getattr(reinvent_env, name)
    if name in __all__:
        from src.rl import reinvent_driver

        return getattr(reinvent_driver, name)
    raise AttributeError(f"module 'src.rl' has no attribute {name!r}")
