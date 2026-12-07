"""Phase 4 - the 3-round active-learning bridge that closes the B4 loop."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.active_learning.al_loop import (
        AcquisitionResult,
        ActiveLearningReport,
        RoundReport,
        compute_candidate_descriptors,
        run_active_learning,
        select_acquisition_batch,
    )

__all__ = [
    "AcquisitionResult",
    "ActiveLearningReport",
    "RoundReport",
    "compute_candidate_descriptors",
    "run_active_learning",
    "select_acquisition_batch",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.active_learning import al_loop

        return getattr(al_loop, name)
    raise AttributeError(f"module 'src.active_learning' has no attribute {name!r}")
