"""3D Molecular Docking & Receptor Preparation (`GNINA` + `AutoDock Vina` fallback)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.docking.gnina_runner import (
        DockingPose,
        DockingResult,
        EngineInfo,
        RedockingReport,
        SeedRedockMetrics,
        compute_inplace_heavy_rmsd,
        detect_docking_engine,
        dock_smiles,
        dock_smiles_batch,
        prepare_ligand_from_smiles,
        run_erlotinib_redocking,
    )
    from src.docking.receptor_prep import (
        ReceptorPrepResult,
        get_hinge_donor_coordinates,
        prepare_receptor_structures,
    )

__all__ = [
    "DockingPose",
    "DockingResult",
    "EngineInfo",
    "ReceptorPrepResult",
    "RedockingReport",
    "SeedRedockMetrics",
    "compute_inplace_heavy_rmsd",
    "detect_docking_engine",
    "dock_smiles",
    "dock_smiles_batch",
    "get_hinge_donor_coordinates",
    "prepare_ligand_from_smiles",
    "prepare_receptor_structures",
    "run_erlotinib_redocking",
]


def __getattr__(name: str) -> Any:
    if name in {
        "DockingPose",
        "DockingResult",
        "EngineInfo",
        "RedockingReport",
        "SeedRedockMetrics",
        "compute_inplace_heavy_rmsd",
        "detect_docking_engine",
        "dock_smiles",
        "dock_smiles_batch",
        "prepare_ligand_from_smiles",
        "run_erlotinib_redocking",
    }:
        from src.docking import gnina_runner

        return getattr(gnina_runner, name)
    if name in {
        "ReceptorPrepResult",
        "get_hinge_donor_coordinates",
        "prepare_receptor_structures",
    }:
        from src.docking import receptor_prep

        return getattr(receptor_prep, name)
    raise AttributeError(f"module 'src.docking' has no attribute {name!r}")
