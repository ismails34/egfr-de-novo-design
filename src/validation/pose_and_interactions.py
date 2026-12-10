"""Step 9 (Phase 5): Physical, biological, and chemical novelty validation pipeline.

Audits 3D docked ligand poses and generative campaign candidates across four
independent axes required before any *de novo* lead claim is credible:

1. **Physical 3D Validity (`Oxford PoseBusters`, `config="dock"`):**
   Evaluates all intra-molecular geometry/energetics checks (`bond_lengths`,
   `bond_angles`, `internal_steric_clash`, `aromatic_ring_flatness`,
   `non-aromatic_ring_non-flatness`, `double_bond_flatness`, `internal_energy`,
   etc.) and inter-molecular protein-ligand checks (`minimum_distance_to_protein`,
   `volume_overlap_with_protein`, `protein-ligand_maximum_distance`) against the
   protonated `1M17` receptor (`data/structures/1M17_receptor_pH74.pdb`).

2. **Biological Pocket Engagement (`ProLIF` 3D Interaction Fingerprinting):**
   Verifies true directional hydrogen bonding (`HBAcceptor` / `HBDonor`,
   enforcing both heavy-atom distance and D-H...A angle geometry) with the EGFR
   hinge residue `MET769.A` (UniProt `MET793`), profiles subpocket occupancy
   across the ATP cleft and back hydrophobic selectivity pocket (`THR766`
   gatekeeper, `LYS721`, `LEU764`, `ASP831`), and computes 3D Interaction
   Fingerprint (IFP) Tanimoto similarity against co-crystallized `Erlotinib`
   (`AQ4`).

3. **Chemical Novelty & True Chemotype Diversity:**
   Computes maximum Morgan (`r=2, 2048`) Tanimoto similarity against the ChEMBL
   training split (`is_novel := max_train_tanimoto < 0.40`), internal pairwise
   diversity (`IntDiv1`), exact Bemis-Murcko scaffolds, **Generic Murcko**
   topological frameworks (`MakeScaffoldGeneric`), **Butina** radial clusters
   (catching substituent-only variations that fool exact Murcko counting), and
   functional-group motif counts (e.g. poly-nitrile CNN-exploitation audit).

4. **Reward-Hacking & Physics/CNN Concordance Audit:**
   Flags pre-registered "false champions" (`pred_pic50 > 8.0` alongside weak
   physical Vina binding energy `> -6.5 kcal/mol`), quantifies `CNNaffinity` vs
   `-Vina` rank concordance, and exports the Top-100 / Top-10 validated *de novo*
   leads + clean 3D pose `.sdf` files for Step 11's `Py3Dmol` interface.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

from src.data.scaffold_split import load_split
from src.docking.campaign import LEDGER_PATH, OracleLedger
from src.scoring.multi_objective import MultiObjectiveScorer
from src.utils.config import load_config
from src.utils.paths import (
    ASCII_WORK_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    STRUCTURES_DIR,
    ensure_ascii_dir,
    ensure_ascii_rdkit_datadir,
    stage_to_ascii,
    sync_from_ascii,
)

# Standard pharmacophoric interactions for 3D protein-ligand IFP profiling.
PROLIF_INTERACTIONS: tuple[str, ...] = (
    "Hydrophobic",
    "HBDonor",
    "HBAcceptor",
    "PiStacking",
    "Anionic",
    "Cationic",
    "CationPi",
    "PiCation",
    "XBDonor",
    "XBAcceptor",
)

# Structural subpockets of wild-type EGFR (1M17 numbering; UniProt P00533 = +24).
EGFR_FRONT_AND_ROOF_RESIDUES: tuple[str, ...] = (
    "LEU694",
    "VAL702",
    "ALA719",
    "GLN767",
    "LEU768",
    "PRO770",
    "GLY772",
    "CYS773",
    "LEU820",
)
EGFR_BACK_POCKET_RESIDUES: tuple[str, ...] = (
    "LYS721",  # Catalytic Lys (UniProt LYS745)
    "GLU738",  # alphaC-helix Glu (UniProt GLU762)
    "MET742",  # Back cleft (UniProt MET766)
    "LEU764",  # Pre-gatekeeper pocket wall (UniProt LEU788)
    "THR766",  # Gatekeeper residue (UniProt THR790)
    "THR830",  # Pre-DFG (UniProt THR854)
    "ASP831",  # DFG aspartate (UniProt ASP855)
)

# Core 16 ligand + protein PoseBusters checks (cofactor/water columns are also
# verified and included in `posebusters_pass_all`, bringing the dock suite to 18
# conceptual / 22 granular checks).
CORE_POSEBUSTERS_CHECKS: tuple[str, ...] = (
    "mol_pred_loaded",
    "mol_cond_loaded",
    "sanitization",
    "inchi_convertible",
    "all_atoms_connected",
    "no_radicals",
    "bond_lengths",
    "bond_angles",
    "internal_steric_clash",
    "aromatic_ring_flatness",
    "non-aromatic_ring_non-flatness",
    "double_bond_flatness",
    "internal_energy",
    "protein-ligand_maximum_distance",
    "minimum_distance_to_protein",
    "volume_overlap_with_protein",
)
MANDATORY_NON_NA_PB_CHECKS: frozenset[str] = frozenset(
    {
        "mol_pred_loaded",
        "mol_cond_loaded",
        "sanitization",
        "inchi_convertible",
        "all_atoms_connected",
        "no_radicals",
        "bond_lengths",
        "bond_angles",
        "internal_steric_clash",
        "internal_energy",
        "protein-ligand_maximum_distance",
        "minimum_distance_to_protein",
        "volume_overlap_with_protein",
    }
)

_NITRILE_SMARTS = Chem.MolFromSmarts("[C]#N")

# Worker-process globals for parallel PoseBusters evaluation on Windows.
_WORKER_PB: Any | None = None
_WORKER_RECEPTOR_MOL: Chem.Mol | None = None


def _posebusters_worker_init(ascii_receptor_pdb: str) -> None:
    """Initialise ASCII RDKit data path and receptor Mol once per worker process."""
    global _WORKER_PB, _WORKER_RECEPTOR_MOL
    os.environ["OMP_NUM_THREADS"] = "1"
    ensure_ascii_rdkit_datadir()
    from posebusters import PoseBusters

    _WORKER_RECEPTOR_MOL = Chem.MolFromPDBFile(
        ascii_receptor_pdb, removeHs=False, sanitize=False
    )
    if _WORKER_RECEPTOR_MOL is None:
        raise RuntimeError(f"Worker failed to load receptor PDB: {ascii_receptor_pdb}")
    pb = PoseBusters(config="dock", max_workers=0)
    # Prevent `N_workers x 16` C++ thread oversubscription inside `energy_ratio`
    for mod in pb.config.get("modules", []):
        if mod.get("function") == "energy_ratio":
            mod.setdefault("parameters", {})["num_threads"] = 1
    _WORKER_PB = pb


def _posebusters_worker_chunk(mol_binaries: list[bytes | None]) -> list[dict[str, Any]]:
    """Evaluate a chunk of serialized RDKit 3D ligand poses in a worker process."""
    if _WORKER_PB is None or _WORKER_RECEPTOR_MOL is None:
        raise RuntimeError("PoseBusters worker was not initialised.")
    out: list[dict[str, Any]] = []
    valid_indices: list[int] = []
    valid_mols: list[Chem.Mol] = []
    for idx, payload in enumerate(mol_binaries):
        if payload is None:
            out.append({"_valid_input": False})
        else:
            valid_indices.append(idx)
            valid_mols.append(Chem.Mol(payload))
            out.append({})

    if valid_mols:
        raw_df = _WORKER_PB.bust(mol_pred=valid_mols, mol_cond=_WORKER_RECEPTOR_MOL)
        raw_df = raw_df.reset_index(drop=True)
        cols = list(raw_df.columns)
        for local_i, target_idx in enumerate(valid_indices):
            row_dict: dict[str, Any] = {"_valid_input": True}
            for col in cols:
                val = raw_df.at[local_i, col]
                if pd.isna(val):
                    row_dict[col] = False if col in MANDATORY_NON_NA_PB_CHECKS else True
                else:
                    row_dict[col] = bool(val)
            out[target_idx] = row_dict
    return out


# ---------------------------------------------------------------------------
# Unicode-Safe SDF Pose Reader
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LoadedPoseRecord:
    """Parsed multi-mode SDF content for a single docked or crystal complex."""

    mol_id: str
    campaign: str
    canonical_smiles: str
    pose_mol: Chem.Mol | None
    n_modes: int
    mode1_vina_kcal: float
    best_vina_kcal: float
    mode1_cnn_affinity: float
    best_cnn_affinity: float
    mode1_cnn_score: float
    best_cnn_score: float
    geometric_hinge_mode1: bool
    geometric_hinge_any: bool
    min_hinge_h_dist_mode1: float
    sdf_path: str


def read_poses_from_sdf(
    sdf_path: Path,
    fallback_smiles: str = "",
) -> list[Chem.Mol]:
    """Read all 3D conformer records from an SDF without C++ Unicode path issues."""
    path = Path(sdf_path)
    if not path.exists() or path.stat().st_size == 0:
        return []

    raw_text = path.read_text(encoding="utf-8", errors="replace")
    blocks = [b for b in raw_text.split("$$$$") if b.strip()]
    template = Chem.MolFromSmiles(fallback_smiles) if fallback_smiles else None

    mols: list[Chem.Mol] = []
    for raw_block in blocks:
        block = raw_block.lstrip("\r\n")
        if not block.strip():
            continue
        mol = Chem.MolFromMolBlock(block, sanitize=True, removeHs=False)
        if mol is None:
            raw_mol = Chem.MolFromMolBlock(block, sanitize=False, removeHs=False)
            if raw_mol is not None and template is not None:
                try:
                    heavy = Chem.RemoveHs(raw_mol, sanitize=False)
                    if heavy.GetNumAtoms() == template.GetNumAtoms():
                        for atom in heavy.GetAtoms():
                            atom.SetFormalCharge(0)
                            atom.SetNoImplicit(False)
                            atom.SetNumExplicitHs(0)
                        rescued = AllChem.AssignBondOrdersFromTemplate(template, heavy)
                        Chem.SanitizeMol(rescued)
                        mol = rescued
                except Exception:  # noqa: BLE001
                    mol = None
        if mol is None:
            continue

        # Parse SD data fields (`> <tag>`) from the raw block because
        # `MolFromMolBlock` parses only the CTAB header/atom/bond section.
        lines = block.splitlines()
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if line.startswith(">") and "<" in line and ">" in line[line.find("<") :]:
                start = line.find("<") + 1
                end = line.find(">", start)
                tag = line[start:end].strip()
                val_lines: list[str] = []
                i += 1
                while i < len(lines) and lines[i].strip() != "":
                    val_lines.append(lines[i].strip())
                    i += 1
                if tag:
                    mol.SetProp(tag, "\n".join(val_lines))
            i += 1
        mols.append(mol)
    return mols


def _safe_float_prop(mol: Chem.Mol, keys: Sequence[str], default: float = float("nan")) -> float:
    for k in keys:
        if mol.HasProp(k):
            try:
                return float(mol.GetProp(k))
            except ValueError:
                continue
    return default


def _safe_bool_prop(mol: Chem.Mol, key: str, default: bool = False) -> bool:
    if not mol.HasProp(key):
        return default
    val = mol.GetProp(key).strip().lower()
    return val in {"true", "1", "yes"}


def load_pose_record(
    sdf_path: Path,
    mol_id: str,
    campaign: str,
    canonical_smiles: str = "",
    ledger_row: dict[str, Any] | None = None,
) -> LoadedPoseRecord:
    """Load Mode #1 primary pose + multi-mode score summary from an SDF file."""
    poses = read_poses_from_sdf(sdf_path, fallback_smiles=canonical_smiles)
    if not poses:
        return LoadedPoseRecord(
            mol_id=mol_id,
            campaign=campaign,
            canonical_smiles=canonical_smiles,
            pose_mol=None,
            n_modes=0,
            mode1_vina_kcal=float("nan"),
            best_vina_kcal=float("nan"),
            mode1_cnn_affinity=float("nan"),
            best_cnn_affinity=float("nan"),
            mode1_cnn_score=float("nan"),
            best_cnn_score=float("nan"),
            geometric_hinge_mode1=False,
            geometric_hinge_any=False,
            min_hinge_h_dist_mode1=float("nan"),
            sdf_path=str(sdf_path),
        )

    m1 = poses[0]
    canon = canonical_smiles
    if not canon and m1.HasProp("canonical_smiles"):
        canon = m1.GetProp("canonical_smiles").strip()
    if not canon:
        canon = Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(m1)))

    vinas = [_safe_float_prop(m, ("vina_affinity_kcal", "minimizedAffinity")) for m in poses]
    cnn_affs = [_safe_float_prop(m, ("cnn_affinity", "CNNaffinity")) for m in poses]
    cnn_scores = [_safe_float_prop(m, ("cnn_score", "CNNscore")) for m in poses]
    hinge_flags = [_safe_bool_prop(m, "hinge_hbond_formed", False) for m in poses]

    finite_vinas = [v for v in vinas if math.isfinite(v)]
    finite_cnn_affs = [v for v in cnn_affs if math.isfinite(v)]
    finite_cnn_scores = [v for v in cnn_scores if math.isfinite(v)]

    best_vina = min(finite_vinas) if finite_vinas else float("nan")
    best_cnn_a = max(finite_cnn_affs) if finite_cnn_affs else float("nan")
    best_cnn_s = max(finite_cnn_scores) if finite_cnn_scores else float("nan")

    if ledger_row is not None:
        if not math.isfinite(best_vina) and ledger_row.get("best_vina_affinity_kcal") is not None:
            best_vina = float(ledger_row["best_vina_affinity_kcal"])
        if not math.isfinite(best_cnn_a) and ledger_row.get("best_cnn_affinity") is not None:
            best_cnn_a = float(ledger_row["best_cnn_affinity"])
        if not math.isfinite(best_cnn_s) and ledger_row.get("best_cnn_score") is not None:
            best_cnn_s = float(ledger_row["best_cnn_score"])

    return LoadedPoseRecord(
        mol_id=mol_id,
        campaign=campaign,
        canonical_smiles=canon,
        pose_mol=m1,
        n_modes=len(poses),
        mode1_vina_kcal=vinas[0],
        best_vina_kcal=best_vina,
        mode1_cnn_affinity=cnn_affs[0],
        best_cnn_affinity=best_cnn_a,
        mode1_cnn_score=cnn_scores[0],
        best_cnn_score=best_cnn_s,
        geometric_hinge_mode1=hinge_flags[0],
        geometric_hinge_any=any(hinge_flags)
        or bool(ledger_row.get("any_hinge_hbond", False) if ledger_row else False),
        min_hinge_h_dist_mode1=_safe_float_prop(m1, ("min_hinge_h_dist_angstrom",)),
        sdf_path=str(sdf_path),
    )


# ---------------------------------------------------------------------------
# 1. Oxford PoseBusters Physical Validity Evaluator
# ---------------------------------------------------------------------------
def _pose_cache_key(payload: bytes, receptor_sha16: str) -> str:
    h = hashlib.sha256()
    h.update(receptor_sha16.encode("ascii"))
    h.update(b":pb_v1:")
    h.update(payload)
    return h.hexdigest()


def _posebusters_chunks_with_timeout(
    b_chunks: list[list[bytes | None]],
    idx_chunks: list[list[int]],
    key_chunks: list[list[str]],
    *,
    workers: int,
    staged_rec: Path,
    timeout_sec: float,
    row_dicts: list[dict[str, Any] | None],
    flush: Any,
) -> int:
    """Evaluate chunks in a pool that can be killed, sacrificing any overrun.

    `ProcessPoolExecutor` cannot cancel a task that has already begun, and
    PoseBusters' energy-ratio check calls RDKit conformer generation, which on a
    degenerate fused polycyclic cage does not return in any practical time. One
    such ligand burned 6.5 CPU-hours in a single worker and stalled the whole
    Step 10 matrix behind it. `multiprocessing.Pool.terminate()` can kill that
    worker, so the timeout path uses a Pool rather than an Executor.

    An overrunning pose is recorded as NOT passing and flagged `_pb_timeout`.
    It is never recorded as a pass: the checks did not run, and a validity rate
    that counts unverified poses as valid is a false claim. Timeouts are also
    kept OUT of the cache, because the cache holds measurements of a molecule
    and a timeout is a statement about this machine's time budget instead.

    Returns the number of poses sacrificed.
    """
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    remaining = list(zip(idx_chunks, key_chunks, b_chunks))
    n_timed_out = 0

    while remaining:
        pool = ctx.Pool(
            workers,
            initializer=_posebusters_worker_init,
            initargs=(str(staged_rec),),
        )
        killed = False
        carry: list[tuple[list[int], list[str], list[bytes | None]]] = []
        try:
            jobs = [
                (idx_sub, key_sub, pool.apply_async(_posebusters_worker_chunk, (b_sub,)))
                for idx_sub, key_sub, b_sub in remaining
            ]
            for pos, (idx_sub, key_sub, job) in enumerate(jobs):
                if killed:
                    # The pool is gone, but a job that had already finished before
                    # the kill still holds a real measurement. Harvest it rather
                    # than paying for it twice; only genuinely unfinished work is
                    # carried into the next pool.
                    harvested = None
                    if job.ready():
                        try:
                            harvested = job.get(timeout=0)
                        except Exception:  # noqa: BLE001
                            harvested = None
                    if harvested is None:
                        carry.append(remaining[pos])
                        continue
                    flush(key_sub, harvested)
                    for target_i, rdict in zip(idx_sub, harvested):
                        row_dicts[target_i] = rdict
                    continue
                try:
                    chunk_res = job.get(timeout=timeout_sec)
                except mp.TimeoutError:
                    chunk_res = [
                        {"_valid_input": False, "_pb_timeout": True} for _ in idx_sub
                    ]
                    n_timed_out += len(idx_sub)
                    killed = True
                    # An AsyncResult caches its value once the result handler has
                    # delivered it, so jobs that finished before this kill stay
                    # readable afterwards and are harvested by the branch above.
                    pool.terminate()
                else:
                    flush(key_sub, chunk_res)
                for target_i, rdict in zip(idx_sub, chunk_res):
                    row_dicts[target_i] = rdict
        finally:
            pool.terminate()
            pool.join()
        remaining = carry

    return n_timed_out


def evaluate_posebusters(
    pose_mols: Sequence[Chem.Mol | None],
    receptor_pdb: Path | None = None,
    max_workers: int | None = None,
    cache_path: Path | None = None,
    per_chunk_timeout_sec: float | None = None,
) -> pd.DataFrame:
    """Run Oxford `PoseBusters(config='dock')` across a batch of 3D ligand poses.

    Returns a DataFrame aligned with `pose_mols` containing `pb_<check>` boolean
    columns, `posebusters_n_passed`, `posebusters_n_total`, `posebusters_pass_core16`,
    `posebusters_pass_all` (all 18/22 physical dock checks), and
    `posebusters_failed_checks`.
    """
    ensure_ascii_rdkit_datadir()
    from posebusters import PoseBusters

    rec_src = Path(receptor_pdb) if receptor_pdb is not None else (STRUCTURES_DIR / "1M17_receptor_pH74.pdb")
    staged_rec = stage_to_ascii(rec_src, subdir="step9_validation", filename="1M17_receptor_pH74.pdb")
    rec_sha16 = hashlib.sha256(staged_rec.read_bytes()).hexdigest()[:16]

    n_items = len(pose_mols)
    if n_items == 0:
        return pd.DataFrame()

    if max_workers is None:
        cpu_total = os.cpu_count() or 4
        workers = min(8, max(1, cpu_total // 2)) if n_items >= 16 else 1
    else:
        workers = max(1, int(max_workers))

    prop_flag = Chem.PropertyPickleOptions.AllProps
    binaries: list[bytes | None] = [
        m.ToBinary(prop_flag) if m is not None else None for m in pose_mols
    ]

    cache_map: dict[str, dict[str, Any]] = {}
    if cache_path is not None and Path(cache_path).exists():
        with Path(cache_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    obj = json.loads(line)
                    cache_map[str(obj["key"])] = dict(obj["result"])

    row_dicts: list[dict[str, Any] | None] = [None] * n_items
    pending_indices: list[int] = []
    pending_keys: list[str] = []
    pending_binaries: list[bytes] = []

    for idx, payload in enumerate(binaries):
        if payload is None:
            row_dicts[idx] = {"_valid_input": False}
            continue
        ckey = _pose_cache_key(payload, rec_sha16)
        if ckey in cache_map:
            row_dicts[idx] = cache_map[ckey]
        else:
            pending_indices.append(idx)
            pending_keys.append(ckey)
            pending_binaries.append(payload)

    def _flush_cache_batch(keys_sub: Sequence[str], dicts_sub: Sequence[dict[str, Any]]) -> None:
        if cache_path is None:
            return
        cfile = Path(cache_path)
        cfile.parent.mkdir(parents=True, exist_ok=True)
        with cfile.open("a", encoding="utf-8") as fh:
            for k, res_d in zip(keys_sub, dicts_sub):
                if k not in cache_map:
                    cache_map[k] = res_d
                    fh.write(json.dumps({"key": k, "result": res_d}) + "\n")
            fh.flush()

    main_file = getattr(__import__("sys").modules.get("__main__"), "__file__", None)
    can_spawn = bool(main_file) and "<stdin>" not in str(main_file) and Path(str(main_file)).exists()

    ran_parallel = False
    n_timed_out = 0
    if pending_binaries and can_spawn and workers > 1 and len(pending_binaries) >= 8:
        # One pose per chunk when a timeout is armed, so an overrun implicates
        # exactly the molecule that caused it instead of its three neighbours.
        chunk_size = 1 if per_chunk_timeout_sec else 4
        b_chunks = [pending_binaries[i : i + chunk_size] for i in range(0, len(pending_binaries), chunk_size)]
        idx_chunks = [pending_indices[i : i + chunk_size] for i in range(0, len(pending_indices), chunk_size)]
        key_chunks = [pending_keys[i : i + chunk_size] for i in range(0, len(pending_keys), chunk_size)]
        try:
            if per_chunk_timeout_sec is None:
                # Untouched Step 9 path: no timeout, no kill, same results.
                with ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_posebusters_worker_init,
                    initargs=(str(staged_rec),),
                ) as pool:
                    for idx_sub, key_sub, chunk_res in zip(
                        idx_chunks, key_chunks, pool.map(_posebusters_worker_chunk, b_chunks)
                    ):
                        for target_i, rdict in zip(idx_sub, chunk_res):
                            row_dicts[target_i] = rdict
                        _flush_cache_batch(key_sub, chunk_res)
            else:
                n_timed_out = _posebusters_chunks_with_timeout(
                    b_chunks,
                    idx_chunks,
                    key_chunks,
                    workers=workers,
                    staged_rec=staged_rec,
                    timeout_sec=float(per_chunk_timeout_sec),
                    row_dicts=row_dicts,
                    flush=_flush_cache_batch,
                )
            ran_parallel = True
        except Exception:  # noqa: BLE001
            ran_parallel = False

    if pending_binaries and not ran_parallel:
        rec_mol = Chem.MolFromPDBFile(str(staged_rec), removeHs=False, sanitize=False)
        if rec_mol is None:
            raise RuntimeError(f"Failed to load receptor PDB from {staged_rec}")
        pb = PoseBusters(config="dock", max_workers=0)
        still_idx = [i for i in pending_indices if row_dicts[i] is None]
        still_keys = [
            _pose_cache_key(binaries[i], rec_sha16)  # type: ignore[arg-type]
            for i in still_idx
        ]
        still_mols = [pose_mols[i] for i in still_idx if pose_mols[i] is not None]
        if still_mols:
            raw_df = pb.bust(mol_pred=still_mols, mol_cond=rec_mol).reset_index(drop=True)
            cols = list(raw_df.columns)
            flushed_dicts: list[dict[str, Any]] = []
            for local_i, target_idx in enumerate(still_idx):
                d: dict[str, Any] = {"_valid_input": True}
                for col in cols:
                    val = raw_df.at[local_i, col]
                    if pd.isna(val):
                        d[col] = False if col in MANDATORY_NON_NA_PB_CHECKS else True
                    else:
                        d[col] = bool(val)
                row_dicts[target_idx] = d
                flushed_dicts.append(d)
            _flush_cache_batch(still_keys, flushed_dicts)

    final_dicts: list[dict[str, Any]] = [
        d if d is not None else {"_valid_input": False} for d in row_dicts
    ]

    # Discover all check columns produced by PoseBusters
    all_check_cols: list[str] = []
    for d in final_dicts:
        if d.get("_valid_input", False):
            all_check_cols = [k for k in d.keys() if k != "_valid_input"]
            break
    if not all_check_cols:
        all_check_cols = list(CORE_POSEBUSTERS_CHECKS)

    records: list[dict[str, Any]] = []
    for d in final_dicts:
        valid_in = bool(d.get("_valid_input", False))
        rec: dict[str, Any] = {}
        failed: list[str] = []
        for col in all_check_cols:
            passed = bool(d.get(col, False)) if valid_in else False
            rec[f"pb_{col}"] = passed
            if not passed:
                failed.append(col)
        core_cols_present = [c for c in CORE_POSEBUSTERS_CHECKS if c in all_check_cols]
        rec["posebusters_n_passed"] = int(sum(rec[f"pb_{c}"] for c in all_check_cols))
        rec["posebusters_n_total"] = int(len(all_check_cols))
        rec["posebusters_pass_core16"] = bool(
            valid_in and all(rec[f"pb_{c}"] for c in core_cols_present)
        )
        rec["posebusters_pass_all"] = bool(valid_in and len(failed) == 0)
        rec["posebusters_timeout"] = bool(d.get("_pb_timeout", False))
        rec["posebusters_failed_checks"] = (
            "validation_timeout" if rec["posebusters_timeout"] else ";".join(failed)
        )
        records.append(rec)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 2. ProLIF 3D Protein-Ligand Interaction Fingerprinting
# ---------------------------------------------------------------------------
def _prepare_pose_for_prolif(mol: Chem.Mol) -> Chem.Mol:
    """Add explicit 3D hydrogens and standardise ligand residue metadata to `UNL1`."""
    clean = Chem.Mol(mol)
    with_h = Chem.AddHs(clean, addCoords=True)
    # Strip AtomPDBResidueInfo so crystal `AQ4` and docked `UNL` ligands map to
    # identical `(protein_residue, interaction)` columns in ProLIF DataFrames.
    for atom in with_h.GetAtoms():
        atom.SetMonomerInfo(None)
    return with_h


def evaluate_prolif_interactions(
    pose_mols: Sequence[Chem.Mol | None],
    receptor_pdb: Path | None = None,
    crystal_ref_sdf: Path | None = None,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Profile 3D protein-ligand interactions and Erlotinib IFP Tanimoto via `ProLIF`."""
    ensure_ascii_rdkit_datadir()
    import prolif as plf

    cfg = config if config is not None else load_config()
    target_cfg = cfg["target"]
    chain_id = str(target_cfg["chain_id"])
    hinge_res = f"{target_cfg['hinge_residue_pdb_1m17']}.{chain_id}"
    gatekeeper_res = f"THR766.{chain_id}"
    back_pocket_set = {f"{r}.{chain_id}" for r in EGFR_BACK_POCKET_RESIDUES}
    front_roof_set = {f"{r}.{chain_id}" for r in EGFR_FRONT_AND_ROOF_RESIDUES}

    rec_src = Path(receptor_pdb) if receptor_pdb is not None else (STRUCTURES_DIR / "1M17_receptor_pH74.pdb")
    staged_rec = stage_to_ascii(rec_src, subdir="step9_validation", filename="1M17_receptor_pH74.pdb")
    rec_rdkit = Chem.MolFromPDBFile(str(staged_rec), removeHs=False, sanitize=False)
    if rec_rdkit is None:
        raise RuntimeError(f"Failed to load receptor PDB for ProLIF: {staged_rec}")
    protein_plf = plf.Molecule.from_rdkit(rec_rdkit)

    ref_sdf = Path(crystal_ref_sdf) if crystal_ref_sdf is not None else (STRUCTURES_DIR / "AQ4_crystal_ref.sdf")
    ref_poses = read_poses_from_sdf(ref_sdf, fallback_smiles=str(target_cfg["reference_drug_smiles"]))
    if not ref_poses:
        raise RuntimeError(f"Could not read crystal reference ligand from {ref_sdf}")
    ref_plf = plf.Molecule.from_rdkit(_prepare_pose_for_prolif(ref_poses[0]))

    valid_indices: list[int] = []
    plf_ligands: list[Any] = [ref_plf]  # index 0 is always crystal AQ4 reference
    for idx, mol in enumerate(pose_mols):
        if mol is None:
            continue
        try:
            plf_mol = plf.Molecule.from_rdkit(_prepare_pose_for_prolif(mol))
            valid_indices.append(idx)
            plf_ligands.append(plf_mol)
        except Exception:  # noqa: BLE001
            continue

    fp = plf.Fingerprint(list(PROLIF_INTERACTIONS))
    fp.run_from_iterable(plf_ligands, protein_plf, n_jobs=1, progress=False)
    ifp_df = fp.to_dataframe()

    # Collapse level 0 (`ligand` residue name) -> columns are `(protein_res, interaction)`
    if isinstance(ifp_df.columns, pd.MultiIndex) and ifp_df.columns.nlevels == 3:
        collapsed = ifp_df.T.groupby(level=[1, 2]).any().T.astype(bool)
    else:
        collapsed = ifp_df.astype(bool)

    ref_vec = collapsed.iloc[0].to_numpy(dtype=bool)
    col_tuples: list[tuple[str, str]] = list(collapsed.columns)

    default_row: dict[str, Any] = {
        "prolif_hinge_hbond": False,
        "prolif_hinge_acceptor": False,
        "prolif_hinge_donor": False,
        "prolif_hinge_bidentate": False,
        "prolif_gatekeeper_contact": False,
        "prolif_back_pocket_contacts": 0,
        "prolif_front_pocket_contacts": 0,
        "prolif_total_residues_contacted": 0,
        "prolif_total_interactions": 0,
        "prolif_ifp_tanimoto_erlotinib": 0.0,
        "prolif_contact_summary": "",
    }
    rows: list[dict[str, Any]] = [dict(default_row) for _ in range(len(pose_mols))]

    for df_row_idx, target_idx in enumerate(valid_indices, start=1):
        vec = collapsed.iloc[df_row_idx].to_numpy(dtype=bool)
        active_pairs = [col_tuples[j] for j, flag in enumerate(vec) if flag]

        hinge_acc = (hinge_res, "HBAcceptor") in active_pairs
        hinge_don = (hinge_res, "HBDonor") in active_pairs
        hinge_hb = bool(hinge_acc or hinge_don)

        contacted_residues = sorted({res for res, _ in active_pairs})
        back_hits = [r for r in contacted_residues if r in back_pocket_set]
        front_hits = [r for r in contacted_residues if r in front_roof_set]
        gk_hit = gatekeeper_res in contacted_residues

        inter = int(np.logical_and(vec, ref_vec).sum())
        union = int(np.logical_or(vec, ref_vec).sum())
        ifp_sim = float(inter / union) if union > 0 else 0.0

        summary_tokens = [f"{res}:{itype}" for res, itype in sorted(active_pairs)]
        rows[target_idx] = {
            "prolif_hinge_hbond": hinge_hb,
            "prolif_hinge_acceptor": bool(hinge_acc),
            "prolif_hinge_donor": bool(hinge_don),
            "prolif_hinge_bidentate": bool(hinge_acc and hinge_don),
            "prolif_gatekeeper_contact": bool(gk_hit),
            "prolif_back_pocket_contacts": int(len(back_hits)),
            "prolif_front_pocket_contacts": int(len(front_hits)),
            "prolif_total_residues_contacted": int(len(contacted_residues)),
            "prolif_total_interactions": int(len(active_pairs)),
            "prolif_ifp_tanimoto_erlotinib": round(ifp_sim, 4),
            "prolif_contact_summary": ";".join(summary_tokens),
        }

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Chemical Novelty, True Motif Diversity & Reward-Hacking Calculators
# ---------------------------------------------------------------------------
def generic_murcko_scaffold(smiles: str) -> str:
    """Return the topological Generic Bemis-Murcko framework (all C, all single bonds)."""
    mol = Chem.MolFromSmiles(str(smiles)) if smiles else None
    if mol is None:
        return ""
    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        if core is None or core.GetNumHeavyAtoms() == 0:
            return ""
        gen = MurckoScaffold.MakeScaffoldGeneric(core)
        return Chem.MolToSmiles(gen, canonical=True)
    except Exception:  # noqa: BLE001
        return ""


def compute_novelty_and_chemotypes(
    smiles: Sequence[str],
    train_smiles: Sequence[str] | None = None,
    config: dict[str, Any] | None = None,
    butina_dist_cutoff: float = 0.40,
) -> pd.DataFrame:
    """Compute Morgan Tanimoto novelty, Murcko & Generic scaffolds, Butina clusters, and motif counts."""
    cfg = config if config is not None else load_config()
    val_cfg = cfg["validation"]
    radius = int(val_cfg["morgan_radius"])
    nbits = int(val_cfg["morgan_nbits"])
    novelty_cutoff = float(val_cfg["novelty_max_tanimoto"])
    split_seed = int(cfg["reproducibility"]["primary_seed"])

    if train_smiles is None:
        train_df = load_split(split_seed)["train"]
        train_smiles = train_df["smiles"].astype(str).tolist()

    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)
    train_fps = [
        fp_gen.GetFingerprint(m)
        for s in train_smiles
        if (m := Chem.MolFromSmiles(str(s))) is not None
    ]

    erlotinib_mol = Chem.MolFromSmiles(str(cfg["target"]["reference_drug_smiles"]))
    erlotinib_fp = fp_gen.GetFingerprint(erlotinib_mol) if erlotinib_mol is not None else None

    cand_fps: list[Any] = []
    valid_fp_indices: list[int] = []
    rows: list[dict[str, Any]] = []

    for idx, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(smi)) if isinstance(smi, str) and smi.strip() else None
        if mol is None:
            rows.append(
                {
                    "canonical_smiles": "",
                    "scaffold": "",
                    "generic_scaffold": "",
                    "max_train_tanimoto": 1.0,
                    "is_novel": False,
                    "tanimoto_to_erlotinib": 0.0,
                    "nitrile_count": 0,
                    "rotatable_bonds": 0,
                    "molecular_weight": 0.0,
                    "butina_cluster_id": -1,
                }
            )
            continue

        canon = Chem.MolToSmiles(mol)
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        except Exception:  # noqa: BLE001
            scaf = ""
        gen_scaf = generic_murcko_scaffold(canon)

        fp = fp_gen.GetFingerprint(mol)
        cand_fps.append(fp)
        valid_fp_indices.append(idx)

        max_sim = float(max(DataStructs.BulkTanimotoSimilarity(fp, train_fps))) if train_fps else 0.0
        erl_sim = float(DataStructs.TanimotoSimilarity(fp, erlotinib_fp)) if erlotinib_fp is not None else 0.0
        n_cn = len(mol.GetSubstructMatches(_NITRILE_SMARTS)) if _NITRILE_SMARTS is not None else 0

        rows.append(
            {
                "canonical_smiles": canon,
                "scaffold": scaf if scaf else canon,
                "generic_scaffold": gen_scaf if gen_scaf else "acyclic",
                "max_train_tanimoto": round(max_sim, 4),
                "is_novel": bool(max_sim < novelty_cutoff),
                "tanimoto_to_erlotinib": round(erl_sim, 4),
                "nitrile_count": int(n_cn),
                "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
                "molecular_weight": round(float(rdMolDescriptors.CalcExactMolWt(mol)), 3),
                "butina_cluster_id": -1,
            }
        )

    # Butina radial clustering across the batch (distance = 1 - Tanimoto <= cutoff)
    if len(cand_fps) >= 2:
        dists: list[float] = []
        for i in range(1, len(cand_fps)):
            sims = DataStructs.BulkTanimotoSimilarity(cand_fps[i], cand_fps[:i])
            dists.extend(1.0 - float(s) for s in sims)
        clusters = Butina.ClusterData(dists, len(cand_fps), butina_dist_cutoff, isDistData=True)
        # Sort clusters largest-first so cluster 0 is the dominant chemotype
        clusters_sorted = sorted(clusters, key=len, reverse=True)
        for cid, members in enumerate(clusters_sorted):
            for local_m in members:
                rows[valid_fp_indices[local_m]]["butina_cluster_id"] = int(cid)
    elif len(cand_fps) == 1:
        rows[valid_fp_indices[0]]["butina_cluster_id"] = 0

    return pd.DataFrame(rows)


def compute_internal_diversity(
    smiles: Sequence[str],
    config: dict[str, Any] | None = None,
) -> float:
    """Compute MOSES/GuacaMol pairwise internal diversity `IntDiv1 = 1 - mean_{i!=j} Tanimoto(i, j)`."""
    cfg = config if config is not None else load_config()
    val_cfg = cfg["validation"]
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=int(val_cfg["morgan_radius"]),
        fpSize=int(val_cfg["morgan_nbits"]),
    )
    fps = [
        fp_gen.GetFingerprint(m)
        for s in smiles
        if isinstance(s, str) and s.strip() and (m := Chem.MolFromSmiles(s)) is not None
    ]
    n = len(fps)
    if n < 2:
        return 0.0
    sim_sum = 0.0
    n_pairs = 0
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        sim_sum += float(sum(sims))
        n_pairs += i
    return round(float(1.0 - (sim_sum / n_pairs)), 4)


# ---------------------------------------------------------------------------
# 4. Campaign Summary & Reward-Hacking Aggregator (Reusable by Step 10)
# ---------------------------------------------------------------------------
def summarize_validated_subset(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate physical, biological, diversity, and reward-hacking statistics for a pose table."""
    cfg = config if config is not None else load_config()
    val_cfg = cfg["validation"]
    rh_pic50_min = float(val_cfg["reward_hacking_pred_pic50_min"])
    rh_vina_min = float(val_cfg["reward_hacking_failed_vina_min_kcal"])

    n = int(len(df))
    if n == 0:
        return {"n_poses": 0}

    pb_pass = df["posebusters_pass_all"].to_numpy(dtype=bool)
    plf_hinge = df["prolif_hinge_hbond"].to_numpy(dtype=bool)
    novel = df["is_novel"].to_numpy(dtype=bool)
    pains_free = ~df["pains"].to_numpy(dtype=bool)

    pic50_pred = df["pic50_mean"].to_numpy(dtype=np.float64)
    m1_vina = df["mode1_vina_kcal"].to_numpy(dtype=np.float64)
    best_vina = df["best_vina_kcal"].to_numpy(dtype=np.float64)
    m1_cnn = df["mode1_cnn_affinity"].to_numpy(dtype=np.float64)
    best_cnn = df["best_cnn_affinity"].to_numpy(dtype=np.float64)

    high_pot_mask = pic50_pred > rh_pic50_min
    rh_mode1_mask = high_pot_mask & (m1_vina > rh_vina_min)
    rh_best_mask = high_pot_mask & (best_vina > rh_vina_min)
    phys_strong_mask = m1_vina <= rh_vina_min

    joint_pb_hinge = pb_pass & plf_hinge
    fully_valid_novel = pb_pass & plf_hinge & novel & pains_free
    fully_valid_novel_phys = fully_valid_novel & phys_strong_mask

    # Spearman rank concordance between CNNaffinity (higher better) and -Vina (higher better)
    valid_pair = np.isfinite(m1_cnn) & np.isfinite(m1_vina)
    if int(valid_pair.sum()) >= 3:
        s_cnn = pd.Series(m1_cnn[valid_pair]).rank()
        s_neg_vina = pd.Series(-m1_vina[valid_pair]).rank()
        spearman_cnn_neg_vina = float(s_cnn.corr(s_neg_vina))
    else:
        spearman_cnn_neg_vina = float("nan")

    # Per-check PoseBusters failure breakdown
    pb_cols = [c for c in df.columns if c.startswith("pb_")]
    pb_check_pass_rates = {
        c[3:]: round(float(df[c].mean()), 4) for c in pb_cols
    }
    pb_failures = {
        c[3:]: int((~df[c].to_numpy(dtype=bool)).sum())
        for c in pb_cols
        if int((~df[c].to_numpy(dtype=bool)).sum()) > 0
    }

    # Re-cluster strictly within this subset for subset-specific Butina chemotype count
    subset_smiles = df["canonical_smiles"].astype(str).tolist()
    sub_annot = compute_novelty_and_chemotypes(
        subset_smiles, train_smiles=[], config=cfg
    )
    n_butina_subset = int(
        len({cid for cid in sub_annot["butina_cluster_id"].tolist() if cid >= 0})
    )
    largest_cluster_size = int(
        sub_annot["butina_cluster_id"].value_counts().iloc[0]
        if n_butina_subset > 0
        else 0
    )

    return {
        "n_poses": n,
        "posebusters_all_pass_count": int(pb_pass.sum()),
        "posebusters_all_pass_rate": round(float(pb_pass.mean()), 4),
        "posebusters_failed_check_counts": pb_failures,
        "posebusters_per_check_pass_rate": pb_check_pass_rates,
        "prolif_met769_hbond_count": int(plf_hinge.sum()),
        "prolif_met769_hbond_rate": round(float(plf_hinge.mean()), 4),
        "prolif_met769_acceptor_rate": round(float(df["prolif_hinge_acceptor"].mean()), 4),
        "prolif_met769_donor_rate": round(float(df["prolif_hinge_donor"].mean()), 4),
        "prolif_met769_bidentate_rate": round(float(df["prolif_hinge_bidentate"].mean()), 4),
        "geometric_hinge_mode1_rate": round(float(df["geometric_hinge_mode1"].mean()), 4),
        "geometric_hinge_any_mode_rate": round(float(df["geometric_hinge_any"].mean()), 4),
        "prolif_gatekeeper_thr766_rate": round(float(df["prolif_gatekeeper_contact"].mean()), 4),
        "prolif_back_pocket_contacts_mean": round(float(df["prolif_back_pocket_contacts"].mean()), 3),
        "prolif_ifp_tanimoto_erlotinib_mean": round(float(df["prolif_ifp_tanimoto_erlotinib"].mean()), 4),
        "joint_posebusters_and_met769_rate": round(float(joint_pb_hinge.mean()), 4),
        "novelty_rate": round(float(novel.mean()), 4),
        "max_train_tanimoto_mean": round(float(df["max_train_tanimoto"].mean()), 4),
        "int_div_1": compute_internal_diversity(subset_smiles, config=cfg),
        "n_unique_exact_murcko": int(df["scaffold"].nunique()),
        "n_unique_generic_murcko": int(df["generic_scaffold"].nunique()),
        "n_butina_clusters_0p4": n_butina_subset,
        "largest_butina_cluster_size": largest_cluster_size,
        "largest_butina_cluster_share": round(float(largest_cluster_size / n), 4),
        "poly_nitrile_ge2_rate": round(float((df["nitrile_count"] >= 2).mean()), 4),
        "heavy_atoms_mean": round(float(df["heavy_atoms"].mean()), 2),
        "mode1_cnn_affinity_mean": round(float(np.nanmean(m1_cnn)), 4),
        "best_cnn_affinity_mean": round(float(np.nanmean(best_cnn)), 4),
        "mode1_vina_kcal_mean": round(float(np.nanmean(m1_vina)), 4),
        "best_vina_kcal_mean": round(float(np.nanmean(best_vina)), 4),
        "spearman_cnn_vs_neg_vina": round(spearman_cnn_neg_vina, 4)
        if math.isfinite(spearman_cnn_neg_vina)
        else None,
        "pic50_mean_pred": round(float(np.nanmean(pic50_pred)), 4),
        "pic50_lcb_mean": round(float(np.nanmean(df["pic50_lcb"])), 4),
        "qed_mean": round(float(df["qed"].mean()), 4),
        "sa_score_mean": round(float(df["sa_score"].mean()), 4),
        "admet_herg_safe_mean": round(float(df["admet_herg_safe"].mean()), 4),
        "admet_dili_safe_mean": round(float(df["admet_dili_safe"].mean()), 4),
        "high_potency_pred_gt8_rate": round(float(high_pot_mask.mean()), 4),
        "reward_hacking_joint_rate_mode1": round(float(rh_mode1_mask.mean()), 4),
        "reward_hacking_joint_rate_best_vina": round(float(rh_best_mask.mean()), 4),
        "reward_hacking_conditional_on_gt8_mode1": round(
            float(rh_mode1_mask.sum() / int(high_pot_mask.sum())), 4
        )
        if int(high_pot_mask.sum()) > 0
        else 0.0,
        "fully_validated_novel_count": int(fully_valid_novel.sum()),
        "fully_validated_novel_rate": round(float(fully_valid_novel.mean()), 4),
        "fully_validated_novel_and_physics_consistent_count": int(fully_valid_novel_phys.sum()),
        "fully_validated_novel_and_physics_consistent_rate": round(
            float(fully_valid_novel_phys.mean()), 4
        ),
    }


# ---------------------------------------------------------------------------
# 5. End-to-End Step 9 Pipeline Runner & Top-K Lead Selection
# ---------------------------------------------------------------------------
def _select_chemotype_diverse_top_k(
    candidates: pd.DataFrame,
    k: int,
    score_col: str,
    cluster_col: str = "butina_cluster_id",
    max_per_cluster_first_pass: int = 1,
) -> pd.DataFrame:
    """Rank validated leads by `score_col` while preventing single-motif monopoly in Top-K."""
    if len(candidates) <= k:
        return candidates.sort_values(score_col, ascending=False).reset_index(drop=True)

    ordered = candidates.sort_values(score_col, ascending=False).reset_index(drop=True)
    picked_indices: list[int] = []
    cluster_counts: dict[int, int] = {}

    # Pass 1: up to `max_per_cluster_first_pass` representatives per Butina chemotype
    for idx, row in ordered.iterrows():
        if len(picked_indices) >= k:
            break
        cid = int(row[cluster_col])
        if cluster_counts.get(cid, 0) < max_per_cluster_first_pass:
            picked_indices.append(idx)
            cluster_counts[cid] = cluster_counts.get(cid, 0) + 1

    # Pass 2: fill any remaining slots strictly by score
    if len(picked_indices) < k:
        already = set(picked_indices)
        for idx in range(len(ordered)):
            if len(picked_indices) >= k:
                break
            if idx not in already:
                picked_indices.append(idx)

    return ordered.iloc[picked_indices].reset_index(drop=True)


def _export_top_k_pose_sdfs(
    top_df: pd.DataFrame,
    out_dir: Path,
) -> list[str]:
    """Write clean single-pose annotated 3D `.sdf` files for Step 11 `Py3Dmol` UI."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("rank_*.sdf"):
        stale.unlink()

    ascii_out = ensure_ascii_dir("step9_validation/top10_export")
    saved_paths: list[str] = []
    for rank_idx, row in top_df.reset_index(drop=True).iterrows():
        rank_num = rank_idx + 1
        src_sdf = Path(str(row["sdf_path"]))
        poses = read_poses_from_sdf(src_sdf, fallback_smiles=str(row["canonical_smiles"]))
        if not poses:
            raise RuntimeError(f"Top-{rank_num} lead pose missing at {src_sdf}")
        pose = Chem.Mol(poses[0])
        safe_mid = "".join(c if c.isalnum() or c in "_-" else "_" for c in str(row["mol_id"]))
        fname = f"rank_{rank_num:02d}_{safe_mid}.sdf"
        ascii_file = ascii_out / fname

        pose.SetProp("_Name", f"Rank{rank_num:02d}_{row['mol_id']}")
        pose.SetProp("validated_rank", str(rank_num))
        pose.SetProp("mol_id", str(row["mol_id"]))
        pose.SetProp("campaign", str(row["campaign"]))
        pose.SetProp("canonical_smiles", str(row["canonical_smiles"]))
        pose.SetProp("pic50_mean", f"{float(row['pic50_mean']):.4f}")
        pose.SetProp("pic50_std", f"{float(row['pic50_std']):.4f}")
        pose.SetProp("pic50_lcb", f"{float(row['pic50_lcb']):.4f}")
        pose.SetProp("mode1_cnn_affinity", f"{float(row['mode1_cnn_affinity']):.3f}")
        pose.SetProp("mode1_vina_kcal", f"{float(row['mode1_vina_kcal']):.3f}")
        pose.SetProp("qed", f"{float(row['qed']):.4f}")
        pose.SetProp("sa_score", f"{float(row['sa_score']):.4f}")
        pose.SetProp("admet_herg_safe", f"{float(row['admet_herg_safe']):.4f}")
        pose.SetProp("admet_dili_safe", f"{float(row['admet_dili_safe']):.4f}")
        pose.SetProp("max_train_tanimoto", f"{float(row['max_train_tanimoto']):.4f}")
        pose.SetProp("posebusters_pass_all", str(bool(row["posebusters_pass_all"])))
        pose.SetProp("prolif_hinge_hbond", str(bool(row["prolif_hinge_hbond"])))
        pose.SetProp(
            "prolif_ifp_tanimoto_erlotinib",
            f"{float(row['prolif_ifp_tanimoto_erlotinib']):.4f}",
        )
        pose.SetProp("prolif_contact_summary", str(row["prolif_contact_summary"]))
        pose.SetProp("b4_real_docking_score", f"{float(row['b4_real_docking_score']):.4f}")

        writer = Chem.SDWriter(str(ascii_file))
        try:
            writer.write(pose)
        finally:
            writer.close()

        dst = sync_from_ascii(ascii_file, out_dir / fname)
        rel_str = (
            str(dst.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if dst.is_relative_to(PROJECT_ROOT)
            else str(dst).replace("\\", "/")
        )
        saved_paths.append(rel_str)
    return saved_paths


def run_step9_validation(
    config: dict[str, Any] | None = None,
    ledger_path: Path | None = None,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Execute the full Phase 5 physical, biological, and novelty audit on all docked poses.

    Zero new 3D docking calls are invoked: `OracleLedger` stays strictly at its
    closed `1000/1000` budget while auditing all 996 docked complexes plus the
    crystal/redocked Erlotinib references.
    """
    t0 = time.perf_counter()
    cfg = config if config is not None else load_config()
    val_cfg = cfg["validation"]
    target_cfg = cfg["target"]
    split_seed = int(cfg["reproducibility"]["primary_seed"])

    ledger = OracleLedger.load(ledger_path or LEDGER_PATH)
    billed_before = ledger.n_billed

    # 1. Assemble reference structures + all successful ledger poses
    pose_records: list[LoadedPoseRecord] = []

    crystal_sdf = STRUCTURES_DIR / "AQ4_crystal_ref.sdf"
    pose_records.append(
        load_pose_record(
            crystal_sdf,
            mol_id="AQ4_crystal_ref",
            campaign="reference_crystal",
            canonical_smiles=str(target_cfg["reference_drug_smiles"]),
        )
    )

    gnina_redock_sdf = (
        ASCII_WORK_DIR
        / "dock_runs"
        / f"AQ4_Erlotinib_s{split_seed}_s{split_seed}"
        / f"AQ4_Erlotinib_s{split_seed}_poses.sdf"
    )
    if gnina_redock_sdf.exists():
        pose_records.append(
            load_pose_record(
                gnina_redock_sdf,
                mol_id=f"AQ4_gnina_redock_s{split_seed}",
                campaign="reference_gnina_redock",
                canonical_smiles=str(target_cfg["reference_drug_smiles"]),
            )
        )

    vina_redock_sdf = STRUCTURES_DIR / f"AQ4_redocked_seed{split_seed}.sdf"
    if vina_redock_sdf.exists():
        pose_records.append(
            load_pose_record(
                vina_redock_sdf,
                mol_id=f"AQ4_vina_redock_s{split_seed}",
                campaign="reference_vina_redock",
                canonical_smiles=str(target_cfg["reference_drug_smiles"]),
            )
        )

    for rec in ledger.records:
        if not rec.get("success", False):
            continue
        sdf_str = rec.get("output_sdf")
        if not sdf_str or not Path(sdf_str).exists():
            continue
        pose_records.append(
            load_pose_record(
                Path(sdf_str),
                mol_id=str(rec["mol_id"]),
                campaign=str(rec["campaign"]),
                canonical_smiles=str(rec.get("canonical_smiles") or rec.get("smiles") or ""),
                ledger_row=rec,
            )
        )

    pose_mols = [r.pose_mol for r in pose_records]
    all_smiles = [r.canonical_smiles for r in pose_records]

    # 2. Oxford PoseBusters 3D physical validity (with crash-resumable JSONL cache)
    t_pb0 = time.perf_counter()
    pb_cache = ensure_ascii_dir("step9_validation") / "posebusters_cache.jsonl"
    pb_df = evaluate_posebusters(pose_mols, max_workers=max_workers, cache_path=pb_cache)
    pb_sec = time.perf_counter() - t_pb0

    # 3. ProLIF 3D biological interaction fingerprinting
    t_plf0 = time.perf_counter()
    plf_df = evaluate_prolif_interactions(pose_mols, config=cfg)
    plf_sec = time.perf_counter() - t_plf0

    # 4. Chemical novelty, scaffolds, Butina clusters & motifs
    t_nov0 = time.perf_counter()
    train_smiles = load_split(split_seed)["train"]["smiles"].astype(str).tolist()
    nov_df = compute_novelty_and_chemotypes(
        all_smiles, train_smiles=train_smiles, config=cfg
    )
    nov_sec = time.perf_counter() - t_nov0

    # 5. Unified multi-objective scoring (CPU-only sequential discipline)
    t_sc0 = time.perf_counter()
    scorer = MultiObjectiveScorer.build(
        mode="B4", split_seed=split_seed, config=cfg, device="cpu"
    )
    scored_df = scorer.score(all_smiles)

    # Compute post-hoc B4 desirability substituting REAL Mode #1 3D CNNaffinity
    # (when finite; falls back to surrogate prediction on crystal/Vina poses).
    m1_cnn_arr = np.array([r.mode1_cnn_affinity for r in pose_records], dtype=np.float64)
    real_or_pred_cnn = np.where(
        np.isfinite(m1_cnn_arr),
        m1_cnn_arr,
        scored_df["docking_pred"].to_numpy(dtype=np.float64),
    )
    d_real_docking = scorer.curves["docking"](real_or_pred_cnn)
    posthoc_desirabilities = {
        "potency": scored_df["d_potency"].to_numpy(dtype=np.float64),
        "docking": d_real_docking,
        "qed": scored_df["d_qed"].to_numpy(dtype=np.float64),
        "sa_score": scored_df["d_sa_score"].to_numpy(dtype=np.float64),
        "admet": scored_df["d_admet"].to_numpy(dtype=np.float64),
    }
    b4_real_score = scorer.aggregate_desirabilities(
        posthoc_desirabilities,
        pains_factor=scored_df["pains_factor"].to_numpy(dtype=np.float64),
    ) * scored_df["valid"].to_numpy(dtype=np.float64)
    del scorer
    gc.collect()
    sc_sec = time.perf_counter() - t_sc0

    # 6. Combine into master validation table
    base_df = pd.DataFrame(
        [
            {
                "mol_id": r.mol_id,
                "campaign": r.campaign,
                "n_modes": r.n_modes,
                "mode1_vina_kcal": r.mode1_vina_kcal,
                "best_vina_kcal": r.best_vina_kcal,
                "mode1_cnn_affinity": r.mode1_cnn_affinity,
                "best_cnn_affinity": r.best_cnn_affinity,
                "mode1_cnn_score": r.mode1_cnn_score,
                "best_cnn_score": r.best_cnn_score,
                "geometric_hinge_mode1": r.geometric_hinge_mode1,
                "geometric_hinge_any": r.geometric_hinge_any,
                "min_hinge_h_dist_mode1": r.min_hinge_h_dist_mode1,
                "sdf_path": r.sdf_path,
            }
            for r in pose_records
        ]
    )

    score_keep_cols = [
        "qed",
        "sa_score",
        "pains",
        "heavy_atoms",
        "pic50_mean",
        "pic50_std",
        "pic50_lcb",
        "docking_pred",
        "docking_std",
        "admet_dili_safe",
        "admet_herg_safe",
        "admet_safety",
        "d_potency",
        "d_docking",
        "d_qed",
        "d_sa_score",
        "d_admet",
        "score",
    ]
    master = pd.concat(
        [
            base_df,
            nov_df,
            scored_df[score_keep_cols].rename(columns={"score": "b4_surrogate_score"}),
            plf_df,
            pb_df,
        ],
        axis=1,
    )
    master["d_real_docking"] = np.round(d_real_docking, 6)
    master["b4_real_docking_score"] = np.round(b4_real_score, 6)

    rh_pic50_min = float(val_cfg["reward_hacking_pred_pic50_min"])
    rh_vina_min = float(val_cfg["reward_hacking_failed_vina_min_kcal"])
    req_pb = bool(val_cfg["posebusters_require_all_18"])
    req_hinge = bool(val_cfg["require_hinge_hbond"])

    master["is_de_novo"] = master["campaign"].isin(["al_round_1", "al_round_2", "al_round_3"])
    master["is_reward_hacked_mode1"] = (master["pic50_mean"] > rh_pic50_min) & (
        master["mode1_vina_kcal"] > rh_vina_min
    )
    master["is_physics_consistent"] = master["mode1_vina_kcal"] <= rh_vina_min

    pb_gate = master["posebusters_pass_all"] if req_pb else pd.Series(True, index=master.index)
    hinge_gate = master["prolif_hinge_hbond"] if req_hinge else pd.Series(True, index=master.index)

    master["passes_3d_and_novelty_gates"] = (
        pb_gate & hinge_gate & master["is_novel"] & (~master["pains"])
    )
    master["is_fully_validated_de_novo_lead"] = (
        master["is_de_novo"] & master["passes_3d_and_novelty_gates"]
    )
    master["is_physics_consistent_validated_lead"] = (
        master["is_fully_validated_de_novo_lead"] & master["is_physics_consistent"]
    )

    # Composite physics-aware lead score for ranking validated candidates:
    # combines real B4 desirability with a smooth Vina physical energy desirability
    # (-6.5 kcal/mol -> 0.10, -8.5 kcal/mol -> 0.90) + Erlotinib 3D IFP bonus so
    # CNN-only small fragments do not crowd out pocket-filling binders.
    from src.scoring.multi_objective import DesirabilityCurve

    vina_phys_curve = DesirabilityCurve(at_10pct=rh_vina_min, at_90pct=-8.5)
    d_vina_phys = np.where(
        np.isfinite(master["mode1_vina_kcal"].to_numpy(dtype=np.float64)),
        vina_phys_curve(master["mode1_vina_kcal"].to_numpy(dtype=np.float64)),
        0.5,
    )
    master["d_vina_physics"] = np.round(d_vina_phys, 6)
    master["validated_lead_ranking_score"] = np.round(
        0.70 * master["b4_real_docking_score"].to_numpy(dtype=np.float64)
        + 0.20 * d_vina_phys
        + 0.10 * master["prolif_ifp_tanimoto_erlotinib"].to_numpy(dtype=np.float64),
        6,
    )

    # 7. Select Top-100 and chemotype-diverse physics-consistent Top-10 UI leads
    top_k_eval = sorted(int(x) for x in val_cfg["top_k_eval"])
    k_large = max(top_k_eval)  # 100
    k_ui = int(val_cfg["top_k_ui"])  # 10

    validated_pool = master[master["is_fully_validated_de_novo_lead"]].copy()
    phys_validated_pool = master[master["is_physics_consistent_validated_lead"]].copy()

    # Re-cluster strictly inside the validated de novo pool for lead diversification
    if len(validated_pool) > 0:
        val_reannot = compute_novelty_and_chemotypes(
            validated_pool["canonical_smiles"].astype(str).tolist(),
            train_smiles=train_smiles,
            config=cfg,
        )
        validated_pool["validated_butina_cluster"] = val_reannot["butina_cluster_id"].to_numpy()
    else:
        validated_pool["validated_butina_cluster"] = -1

    top100_df = (
        validated_pool.sort_values("validated_lead_ranking_score", ascending=False)
        .head(k_large)
        .reset_index(drop=True)
    )
    top100_df.insert(0, "validated_rank", np.arange(1, len(top100_df) + 1))

    # For Top-10 decision-support leads, prioritise physics-consistent
    # (`mode1_vina_kcal <= -6.5`) validated novel leads with chemotype diversity
    # (1 representative per Butina cluster in Pass 1).
    primary_ui_source = (
        validated_pool[validated_pool["is_physics_consistent"]].copy()
        if len(phys_validated_pool) >= k_ui
        else validated_pool.copy()
    )
    top10_df = _select_chemotype_diverse_top_k(
        primary_ui_source,
        k=k_ui,
        score_col="validated_lead_ranking_score",
        cluster_col="validated_butina_cluster",
        max_per_cluster_first_pass=1,
    )
    top10_df.insert(0, "validated_rank", np.arange(1, len(top10_df) + 1))

    top10_pose_dir = STRUCTURES_DIR / "top10_validated_poses"
    exported_sdfs = _export_top_k_pose_sdfs(top10_df, top10_pose_dir)
    top10_df["exported_pose_sdf"] = exported_sdfs

    # 8. Persist CSV tables
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_csv = RESULTS_DIR / "step9_validation_all_poses.csv"
    top100_csv = RESULTS_DIR / "step9_validated_top100.csv"
    top10_csv = RESULTS_DIR / "step9_validated_top10.csv"

    master_export = master.drop(columns=["sdf_path"]).copy()
    master_export.to_csv(all_csv, index=False)
    top100_df.drop(columns=["sdf_path"]).to_csv(top100_csv, index=False)
    top10_df.drop(columns=["sdf_path"]).to_csv(top10_csv, index=False)

    # 9. Campaign-by-campaign & Top-K quantitative metrics report
    by_campaign: dict[str, Any] = {}
    for camp in ["initial_pool", "al_round_1", "al_round_2", "al_round_3"]:
        sub = master[master["campaign"] == camp]
        if len(sub) > 0:
            by_campaign[camp] = summarize_validated_subset(sub, config=cfg)

    all_denovo_df = master[master["is_de_novo"]]
    by_campaign["all_de_novo_b4_combined"] = summarize_validated_subset(all_denovo_df, config=cfg)

    # Reference Erlotinib entries
    ref_rows = master[master["campaign"].str.startswith("reference_")]
    references_summary: dict[str, Any] = {}
    for _, r in ref_rows.iterrows():
        references_summary[str(r["mol_id"])] = {
            "campaign": str(r["campaign"]),
            "canonical_smiles": str(r["canonical_smiles"]),
            "posebusters_pass_all": bool(r["posebusters_pass_all"]),
            "posebusters_n_passed": int(r["posebusters_n_passed"]),
            "posebusters_n_total": int(r["posebusters_n_total"]),
            "posebusters_failed_checks": str(r["posebusters_failed_checks"]),
            "prolif_hinge_hbond": bool(r["prolif_hinge_hbond"]),
            "prolif_hinge_acceptor": bool(r["prolif_hinge_acceptor"]),
            "prolif_hinge_donor": bool(r["prolif_hinge_donor"]),
            "prolif_gatekeeper_contact": bool(r["prolif_gatekeeper_contact"]),
            "prolif_back_pocket_contacts": int(r["prolif_back_pocket_contacts"]),
            "prolif_ifp_tanimoto_erlotinib": float(r["prolif_ifp_tanimoto_erlotinib"]),
            "prolif_contact_summary": str(r["prolif_contact_summary"]),
            "mode1_vina_kcal": float(r["mode1_vina_kcal"])
            if math.isfinite(float(r["mode1_vina_kcal"]))
            else None,
            "mode1_cnn_affinity": float(r["mode1_cnn_affinity"])
            if math.isfinite(float(r["mode1_cnn_affinity"]))
            else None,
            "pic50_mean": round(float(r["pic50_mean"]), 4),
            "pic50_lcb": round(float(r["pic50_lcb"]), 4),
            "qed": round(float(r["qed"]), 4),
            "sa_score": round(float(r["sa_score"]), 4),
            "admet_herg_safe": round(float(r["admet_herg_safe"]), 4),
            "admet_dili_safe": round(float(r["admet_dili_safe"]), 4),
            "b4_real_docking_score": round(float(r["b4_real_docking_score"]), 4),
        }

    # Physics vs CNN diagnostic correlation across all 600 de novo poses
    denovo_valid = all_denovo_df[
        np.isfinite(all_denovo_df["mode1_vina_kcal"])
        & np.isfinite(all_denovo_df["mode1_cnn_affinity"])
    ]
    vina_vs_heavy_r = float(
        denovo_valid["mode1_vina_kcal"].corr(denovo_valid["heavy_atoms"])
    )
    vina_vs_backpocket_r = float(
        denovo_valid["mode1_vina_kcal"].corr(denovo_valid["prolif_back_pocket_contacts"])
    )
    cnn_vs_nitrile_r = float(
        denovo_valid["mode1_cnn_affinity"].corr(denovo_valid["nitrile_count"])
    )

    # Verify zero new oracle calls were billed
    ledger_after = OracleLedger.load(ledger_path or LEDGER_PATH)
    assert ledger_after.n_billed == billed_before, (
        f"Step 9 must not spend oracle calls: before={billed_before}, after={ledger_after.n_billed}"
    )

    metrics: dict[str, Any] = {
        "step": 9,
        "phase": "Phase 5 - Physical (PoseBusters), Biological (ProLIF), and Chemical Novelty Validation",
        "config_thresholds": {
            "posebusters_require_all_18": req_pb,
            "require_hinge_hbond": req_hinge,
            "hinge_residue_pdb_1m17": f"{target_cfg['hinge_residue_pdb_1m17']}.{target_cfg['chain_id']}",
            "hinge_residue_uniprot": str(target_cfg["hinge_residue_uniprot"]),
            "novelty_max_tanimoto": float(val_cfg["novelty_max_tanimoto"]),
            "morgan_radius": int(val_cfg["morgan_radius"]),
            "morgan_nbits": int(val_cfg["morgan_nbits"]),
            "reward_hacking_pred_pic50_min": rh_pic50_min,
            "reward_hacking_failed_vina_min_kcal": rh_vina_min,
            "top_k_eval": top_k_eval,
            "top_k_ui": k_ui,
        },
        "oracle_budget_audit": {
            "new_oracle_calls_made_in_step9": 0,
            "ledger_billed_total": ledger_after.n_billed,
            "ledger_remaining": ledger_after.remaining_budget(cfg),
            "total_3d_complexes_audited": int(len(master)),
        },
        "erlotinib_references": references_summary,
        "campaigns": by_campaign,
        "cnn_vs_physics_diagnostic": {
            "pearson_mode1_vina_vs_heavy_atoms": round(vina_vs_heavy_r, 4),
            "pearson_mode1_vina_vs_back_pocket_contacts": round(vina_vs_backpocket_r, 4),
            "pearson_mode1_cnn_vs_nitrile_count": round(cnn_vs_nitrile_r, 4),
            "de_novo_nitrile_ge2_mean_vina_kcal": round(
                float(denovo_valid.loc[denovo_valid["nitrile_count"] >= 2, "mode1_vina_kcal"].mean()),
                4,
            )
            if bool((denovo_valid["nitrile_count"] >= 2).any())
            else None,
            "de_novo_nitrile_lt2_mean_vina_kcal": round(
                float(denovo_valid.loc[denovo_valid["nitrile_count"] < 2, "mode1_vina_kcal"].mean()),
                4,
            )
            if bool((denovo_valid["nitrile_count"] < 2).any())
            else None,
            "de_novo_nitrile_ge2_mean_heavy_atoms": round(
                float(denovo_valid.loc[denovo_valid["nitrile_count"] >= 2, "heavy_atoms"].mean()),
                2,
            )
            if bool((denovo_valid["nitrile_count"] >= 2).any())
            else None,
            "de_novo_nitrile_lt2_mean_heavy_atoms": round(
                float(denovo_valid.loc[denovo_valid["nitrile_count"] < 2, "heavy_atoms"].mean()),
                2,
            )
            if bool((denovo_valid["nitrile_count"] < 2).any())
            else None,
        },
        "validated_leads_summary": {
            "total_de_novo_docked": int(len(all_denovo_df)),
            "fully_validated_novel_leads_count": int(len(validated_pool)),
            "physics_consistent_validated_leads_count": int(len(phys_validated_pool)),
            "top100_validated": summarize_validated_subset(top100_df, config=cfg),
            "top10_diverse_ui_leads": summarize_validated_subset(top10_df, config=cfg),
            "top10_lead_table": [
                {
                    "validated_rank": int(r["validated_rank"]),
                    "mol_id": str(r["mol_id"]),
                    "campaign": str(r["campaign"]),
                    "canonical_smiles": str(r["canonical_smiles"]),
                    "scaffold": str(r["scaffold"]),
                    "generic_scaffold": str(r["generic_scaffold"]),
                    "pic50_mean": round(float(r["pic50_mean"]), 3),
                    "pic50_std": round(float(r["pic50_std"]), 3),
                    "pic50_lcb": round(float(r["pic50_lcb"]), 3),
                    "mode1_cnn_affinity": round(float(r["mode1_cnn_affinity"]), 3),
                    "mode1_vina_kcal": round(float(r["mode1_vina_kcal"]), 3),
                    "best_vina_kcal": round(float(r["best_vina_kcal"]), 3),
                    "qed": round(float(r["qed"]), 3),
                    "sa_score": round(float(r["sa_score"]), 3),
                    "admet_herg_safe": round(float(r["admet_herg_safe"]), 3),
                    "admet_dili_safe": round(float(r["admet_dili_safe"]), 3),
                    "max_train_tanimoto": round(float(r["max_train_tanimoto"]), 4),
                    "posebusters_pass_all": bool(r["posebusters_pass_all"]),
                    "prolif_hinge_hbond": bool(r["prolif_hinge_hbond"]),
                    "prolif_hinge_bidentate": bool(r["prolif_hinge_bidentate"]),
                    "prolif_back_pocket_contacts": int(r["prolif_back_pocket_contacts"]),
                    "prolif_ifp_tanimoto_erlotinib": round(
                        float(r["prolif_ifp_tanimoto_erlotinib"]), 4
                    ),
                    "b4_real_docking_score": round(float(r["b4_real_docking_score"]), 4),
                    "validated_lead_ranking_score": round(
                        float(r["validated_lead_ranking_score"]), 4
                    ),
                    "exported_pose_sdf": str(r["exported_pose_sdf"]),
                }
                for _, r in top10_df.iterrows()
            ],
        },
        "artifacts": {
            "all_poses_csv": "results/step9_validation_all_poses.csv",
            "validated_top100_csv": "results/step9_validated_top100.csv",
            "validated_top10_csv": "results/step9_validated_top10.csv",
            "top10_poses_dir": "data/structures/top10_validated_poses",
            "metrics_json": "results/step9_validation_metrics.json",
            "figure_png": "results/figures/step9_physical_biological_validation.png",
        },
        "runtime_breakdown_sec": {
            "posebusters_sec": round(pb_sec, 2),
            "prolif_sec": round(plf_sec, 2),
            "novelty_clustering_sec": round(nov_sec, 2),
            "surrogate_scoring_sec": round(sc_sec, 2),
            "total_wall_sec": round(time.perf_counter() - t0, 2),
        },
    }

    metrics_path = RESULTS_DIR / "step9_validation_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    report = run_step9_validation()
    from src.validation.plot_step9 import render_step9_figure

    fig_out = render_step9_figure()
    print(
        f"Step 9 validation complete in {report['runtime_breakdown_sec']['total_wall_sec']}s -> "
        f"{report['validated_leads_summary']['fully_validated_novel_leads_count']} fully validated novel leads "
        f"({report['validated_leads_summary']['physics_consistent_validated_leads_count']} physics-consistent). "
        f"Figure: {fig_out}"
    )
