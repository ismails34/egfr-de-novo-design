"""Phase 5 (Step 9): Physical (`PoseBusters`), biological (`ProLIF`), and novelty validation."""

from __future__ import annotations

from typing import Any

__all__ = [
    "CORE_POSEBUSTERS_CHECKS",
    "PROLIF_INTERACTIONS",
    "LoadedPoseRecord",
    "compute_internal_diversity",
    "compute_novelty_and_chemotypes",
    "evaluate_posebusters",
    "evaluate_prolif_interactions",
    "generic_murcko_scaffold",
    "load_pose_record",
    "read_poses_from_sdf",
    "render_step9_figure",
    "run_step9_validation",
    "summarize_validated_subset",
]


def __getattr__(name: str) -> Any:
    if name == "render_step9_figure":
        from src.validation.plot_step9 import render_step9_figure

        return render_step9_figure
    if name in __all__:
        from src.validation import pose_and_interactions as _mod

        return getattr(_mod, name)
    raise AttributeError(f"module 'src.validation' has no attribute {name!r}")
