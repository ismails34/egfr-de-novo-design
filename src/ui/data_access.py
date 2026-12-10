"""Read-only loaders for the evidence the Step 11 interface displays.

Every artefact here was produced and sealed by an earlier step. This module
opens them and never writes: the interface must not be able to change the
numbers it is reporting.

Turkish-path safety (CLAUDE.md rule 2.2): the project directory contains `İ`,
`ç` and spaces, and RDKit's C++ file readers are not reliable on such paths.
Nothing in this module hands a path to a C/C++ reader. Files are read as bytes
by Python and parsed from memory (`MolFromMolBlock`), and the receptor is
handed to py3Dmol as a string. That removes the failure mode rather than
working around it, so no ASCII staging is needed on this path.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem

from src.utils.config import load_config
from src.utils.paths import RESULTS_DIR, STRUCTURES_DIR

# --- sealed artefacts this interface reads ---------------------------------
TOP10_CSV: Path = RESULTS_DIR / "step9_validated_top10.csv"
TOP100_CSV: Path = RESULTS_DIR / "step9_validated_top100.csv"
STEP9_METRICS: Path = RESULTS_DIR / "step9_validation_metrics.json"
STEP3_REDOCK: Path = RESULTS_DIR / "step3_redocking_validation.json"
STEP10_METRICS: Path = RESULTS_DIR / "step10_ablation_metrics.json"
STEP10_ABLATION_CSV: Path = RESULTS_DIR / "step10_ablation_table.csv"
STEP10_BETA_CSV: Path = RESULTS_DIR / "step10_beta_sensitivity.csv"

RECEPTOR_PDB: Path = STRUCTURES_DIR / "1M17_receptor_clean.pdb"
RECEPTOR_PDB_PH: Path = STRUCTURES_DIR / "1M17_receptor_pH74.pdb"
CRYSTAL_LIGAND_SDF: Path = STRUCTURES_DIR / "AQ4_crystal_ref.sdf"
BOX_JSON: Path = STRUCTURES_DIR / "1M17_box.json"


class MissingArtifactError(FileNotFoundError):
    """A sealed artefact the interface depends on is not on disk."""


def _require(path: Path, produced_by: str) -> Path:
    if not path.exists():
        raise MissingArtifactError(
            f"{path.name} is missing; it is produced by {produced_by}. "
            f"Expected at: {path}"
        )
    return path


def _read_text(path: Path) -> str:
    """Read a structure file without letting a C++ reader see the path."""
    return path.read_bytes().decode("utf-8", errors="replace")


# --- tabular evidence -------------------------------------------------------
def load_top10() -> pd.DataFrame:
    """The ten chemotype-diverse validated leads Step 9 exported."""
    return pd.read_csv(_require(TOP10_CSV, "Step 9"))


def load_top100() -> pd.DataFrame:
    """The wider validated set, for the distribution context plots."""
    return pd.read_csv(_require(TOP100_CSV, "Step 9"))


def load_step9_metrics() -> dict[str, Any]:
    return json.loads(_require(STEP9_METRICS, "Step 9").read_text(encoding="utf-8"))


def load_step3_redocking() -> dict[str, Any]:
    return json.loads(_require(STEP3_REDOCK, "Step 3").read_text(encoding="utf-8"))


def load_step10_tables() -> dict[str, pd.DataFrame]:
    """Ablation and beta tables, if Step 10 has been run."""
    out: dict[str, pd.DataFrame] = {}
    if STEP10_ABLATION_CSV.exists():
        out["ablation"] = pd.read_csv(STEP10_ABLATION_CSV)
    if STEP10_BETA_CSV.exists():
        out["beta"] = pd.read_csv(STEP10_BETA_CSV)
    return out


def load_erlotinib_reference() -> dict[str, Any]:
    """Crystal AQ4 as Step 9 validated it: the anchor every lead is read against."""
    return load_step9_metrics()["erlotinib_references"]["AQ4_crystal_ref"]


def load_all_poses() -> pd.DataFrame:
    """Every pose Step 9 audited, references included."""
    return pd.read_csv(_require(TOP100_CSV.with_name("step9_validation_all_poses.csv"), "Step 9"))


#: The three Erlotinib rows Step 9 carries, and what each one is good for.
REFERENCE_ROWS: dict[str, str] = {
    "AQ4_crystal_ref": "Crystal pose (1M17, as deposited)",
    "AQ4_gnina_redock_s42": "GNINA redock, seed 42",
    "AQ4_vina_redock_s42": "Vina redock, seed 42",
}


def load_reference_row(mol_id: str = "AQ4_crystal_ref") -> pd.Series:
    """One Erlotinib reference row, already carrying Step 9's desirabilities.

    Read from disk rather than recomputed. The scorer that produced the `d_*`
    columns needs the potency ensemble, the docking surrogate and the ADMET
    model in memory at once, which this project's VRAM budget does not allow a
    UI to do (CLAUDE.md rule 2.3) -- and recomputing would risk the reference
    drifting from the leads it is meant to calibrate.

    Note that the crystal row was never docked, so its `d_real_docking` falls
    back to the surrogate's prediction (0.698); the GNINA redock row carries a
    measured one (0.245). The interface says which is on screen.
    """
    frame = load_all_poses()
    hit = frame[frame["mol_id"].astype(str) == mol_id]
    if hit.empty:
        raise MissingArtifactError(
            f"Reference row {mol_id!r} is not in step9_validation_all_poses.csv"
        )
    return hit.iloc[0]


# --- 3D structures ----------------------------------------------------------
def load_receptor_pdb_text() -> str:
    """The cleaned 1M17 receptor, as text for py3Dmol."""
    path = RECEPTOR_PDB if RECEPTOR_PDB.exists() else RECEPTOR_PDB_PH
    return _read_text(_require(path, "Step 2"))


def load_crystal_ligand_text() -> str:
    """Crystal Erlotinib (AQ4) in its deposited pose."""
    return _read_text(_require(CRYSTAL_LIGAND_SDF, "Step 2"))


def load_docking_box() -> dict[str, Any]:
    return json.loads(_require(BOX_JSON, "Step 2").read_text(encoding="utf-8"))


def pose_sdf_path(row: pd.Series) -> Path:
    """Resolve the exported pose for one lead, as Step 9 recorded it."""
    from src.utils.paths import PROJECT_ROOT

    rel = str(row["exported_pose_sdf"])
    path = Path(rel)
    if not path.is_absolute():
        path = PROJECT_ROOT / rel
    return path


def load_pose_text(row: pd.Series) -> str:
    """The lead's docked pose as an SDF string."""
    return _read_text(_require(pose_sdf_path(row), "Step 9"))


def load_pose_mol(row: pd.Series) -> Chem.Mol:
    """Parse the lead's pose from memory, never through a C++ file reader."""
    mol = Chem.MolFromMolBlock(load_pose_text(row), removeHs=False, sanitize=True)
    if mol is None:
        # Fall back to an unsanitised read rather than hiding the pose: a
        # molecule that will not sanitise is still worth looking at in 3D,
        # and the validation table already records what it failed.
        mol = Chem.MolFromMolBlock(load_pose_text(row), removeHs=False, sanitize=False)
    if mol is None:
        raise ValueError(f"Could not parse pose for {row.get('mol_id', '?')}")
    return mol


def load_crystal_mol() -> Chem.Mol:
    mol = Chem.MolFromMolBlock(load_crystal_ligand_text(), removeHs=False, sanitize=True)
    if mol is None:
        mol = Chem.MolFromMolBlock(load_crystal_ligand_text(), removeHs=False, sanitize=False)
    if mol is None:
        raise ValueError("Could not parse the crystal AQ4 ligand")
    return mol


# --- hinge geometry, for drawing the H-bond --------------------------------
@dataclass(frozen=True)
class HingeContact:
    """One drawable hinge hydrogen bond.

    `donor_*` is the MET769 backbone amide; `acceptor_xyz` is the ligand atom
    that engages it. Distances are heavy-atom (N...X) and H...X in Angstrom,
    matching the convention Step 3 used when it set the 3.6 A cutoff.
    """

    donor_n_xyz: np.ndarray
    donor_h_xyz: np.ndarray
    acceptor_xyz: np.ndarray
    acceptor_idx: int
    acceptor_symbol: str
    n_distance: float
    h_distance: float
    formed: bool
    residue_label: str


ACCEPTOR_ELEMENTS: frozenset[str] = frozenset({"N", "O", "F", "S"})


@lru_cache(maxsize=4)
def _hinge_donor_coordinates(chain_id: str, hinge_label: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Backbone N and amide H of the hinge residue, cached per label.

    Reuses the Step 3 receptor parser so the interface cannot drift from the
    geometry the docking campaign actually scored against.
    """
    from src.docking.receptor_prep import get_hinge_donor_coordinates

    path = RECEPTOR_PDB_PH if RECEPTOR_PDB_PH.exists() else RECEPTOR_PDB
    n_xyz, h_xyz = get_hinge_donor_coordinates(
        _require(path, "Step 2"), chain_id=chain_id, hinge_label=hinge_label
    )
    return tuple(float(v) for v in n_xyz), tuple(float(v) for v in h_xyz)


def hinge_contact(mol: Chem.Mol, config: dict[str, Any] | None = None) -> HingeContact | None:
    """Find the ligand atom that engages the MET769 hinge NH, for display.

    Step 9 already decided whether the bond is there; this re-derives *which*
    atom makes it so the viewer can draw the line. It applies the same cutoff
    the docking step used, so a contact drawn here is a contact that counted.
    Returns the nearest candidate even when it falls outside the cutoff, with
    `formed=False`, so a lead without the bond shows why rather than nothing.
    """
    cfg = config if config is not None else load_config()
    target = cfg["target"]
    chain_id = str(target["chain_id"])
    hinge_label = str(target["hinge_residue_pdb_1m17"])
    cutoff = float(cfg["docking"].get("hinge_hbond_max_heavy_dist_angstrom", 3.6))

    n_t, h_t = _hinge_donor_coordinates(chain_id, hinge_label)
    n_xyz = np.asarray(n_t, dtype=float)
    h_xyz = np.asarray(h_t, dtype=float)

    if mol.GetNumConformers() == 0:
        return None
    conf = mol.GetConformer()

    best: tuple[float, float, int, str] | None = None
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in ACCEPTOR_ELEMENTS:
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        xyz = np.array([pos.x, pos.y, pos.z], dtype=float)
        d_n = float(np.linalg.norm(xyz - n_xyz))
        d_h = float(np.linalg.norm(xyz - h_xyz))
        if best is None or d_n < best[0]:
            best = (d_n, d_h, atom.GetIdx(), atom.GetSymbol())

    if best is None:
        return None

    d_n, d_h, idx, symbol = best
    pos = conf.GetAtomPosition(idx)
    return HingeContact(
        donor_n_xyz=n_xyz,
        donor_h_xyz=h_xyz,
        acceptor_xyz=np.array([pos.x, pos.y, pos.z], dtype=float),
        acceptor_idx=idx,
        acceptor_symbol=symbol,
        n_distance=d_n,
        h_distance=d_h,
        formed=bool(d_n <= cutoff),
        residue_label=f"{hinge_label}.{chain_id}",
    )


# --- PoseBusters detail -----------------------------------------------------
def posebusters_checks(row: pd.Series) -> pd.DataFrame:
    """The per-check PoseBusters verdict for one lead, as a tidy table.

    Reported in full rather than as a pass count: a reader deciding whether to
    trust a pose needs to see which of the twenty-two checks were applied and
    how each came out.
    """
    records: list[dict[str, Any]] = []
    for key, value in row.items():
        name = str(key)
        if not name.startswith("pb_"):
            continue
        if pd.isna(value):
            verdict = "not applicable"
        elif bool(value):
            verdict = "pass"
        else:
            verdict = "FAIL"
        records.append(
            {
                "check": name[3:].replace("_", " "),
                "result": verdict,
            }
        )
    return pd.DataFrame(records)


#: Curated ChEMBL EGFR measurements, the ensemble's training distribution.
CURATED_IC50_CSV: Path = Path(__file__).resolve().parents[2] / "data" / "processed" / "egfr_ic50_curated.csv"


@lru_cache(maxsize=1)
def training_potency_reference() -> dict[str, float]:
    """Where measured EGFR potency actually sits, for calibrating a prediction.

    A predicted pIC50 shown on its own invites a reader to take 10.2 as
    simply "better than 9.2". It is not: Step 10 found that generative runs
    push the potency ensemble into the thin upper tail of its training data,
    where it has few examples to learn from. The page therefore places each
    prediction against this distribution rather than quoting it bare.

    Read from the curated set rather than hardcoded, per CLAUDE.md rule 2.1.
    """
    frame = pd.read_csv(_require(CURATED_IC50_CSV, "Step 4"))
    column = next(c for c in frame.columns if c.lower() == "pic50")
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    return {
        "n": float(len(values)),
        "min": float(values.min()),
        "median": float(values.median()),
        "p90": float(values.quantile(0.90)),
        "p99": float(values.quantile(0.99)),
        "max": float(values.max()),
    }


def potency_percentile(pic50: float) -> float:
    """Share of measured actives this prediction exceeds, as a percentage."""
    frame = pd.read_csv(_require(CURATED_IC50_CSV, "Step 4"))
    column = next(c for c in frame.columns if c.lower() == "pic50")
    values = pd.to_numeric(frame[column], errors="coerce").dropna().to_numpy()
    if not np.isfinite(pic50) or values.size == 0:
        return float("nan")
    return float((values < float(pic50)).mean() * 100.0)


def prolif_contacts(row: pd.Series) -> pd.DataFrame:
    """Residue contacts ProLIF recorded for the lead's mode-1 pose."""
    summary = row.get("prolif_contact_summary")
    if not isinstance(summary, str) or not summary.strip():
        return pd.DataFrame(columns=["residue", "interaction"])
    records = []
    for item in summary.split(";"):
        item = item.strip()
        if not item:
            continue
        residue, _, interaction = item.partition(":")
        records.append({"residue": residue, "interaction": interaction or "contact"})
    return pd.DataFrame(records)
