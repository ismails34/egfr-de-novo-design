"""Step 3 (Phase 0B): Unified 3D molecular docking runner (`GNINA` + `Vina` fallback).

Architecture role
-----------------
* Primary engine (`gnina` v1.3.2): Executed natively on Linux or via WSL2 on
  Windows, providing both empirical Vina binding energy (`kcal/mol`) and 3D-CNN
  pose/affinity scores (`CNNscore`, `CNNaffinity`). Includes automatic `--no_gpu`
  fallback if WSL2 `libcudnn` mismatches occur (Risk 1 in architecture spec).
* Fallback engine (`vina` v1.2.7): When WSL2 is not yet installed on a Windows
  host, automatically downloads/uses the official Scripps/Forli Lab standalone
  `AutoDock Vina` executable in `ASCII_WORK_DIR/bin/` with identical input/output
  contracts (`DockingResult` + multi-pose annotated `.sdf`).
* Zero coordinate leakage: `dock_smiles()` and `run_erlotinib_redocking()` build
  3D conformers strictly from 1D SMILES (`ETKDGv3` + `MMFF94s`/`UFF`) and never
  read crystal coordinates during pose generation.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import meeko
import numpy as np
import requests
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign

from src.data.pdb_prep import load_docking_box, prepare_target
from src.docking.receptor_prep import (
    get_hinge_donor_coordinates,
    prepare_receptor_structures,
)
from src.utils.config import load_config
from src.utils.paths import (
    RESULTS_DIR,
    STRUCTURES_DIR,
    ensure_ascii_dir,
    stage_to_ascii,
    sync_from_ascii,
    to_wsl_path,
)

VINA_RELEASE_URLS: dict[tuple[str, str], str] = {
    ("1.2.7", "nt"): (
        "https://github.com/forlilab/AutoDock-Vina/releases/download/v1.2.7/vina_1.2.7_win.exe"
    ),
    ("1.2.7", "posix"): (
        "https://github.com/forlilab/AutoDock-Vina/releases/download/v1.2.7/vina_1.2.7_linux_x86_64"
    ),
}


@dataclass(frozen=True)
class EngineInfo:
    """Resolved 3D docking engine details."""

    engine: str  # "gnina" or "vina"
    mode: str  # "native", "wsl2", or "fallback_binary"
    executable: str
    version: str


@dataclass(frozen=True)
class DockingPose:
    """Per-mode docking metrics and hinge interaction check."""

    mode_rank: int
    vina_affinity_kcal: float
    cnn_score: float | None
    cnn_affinity: float | None
    min_hinge_n_dist_angstrom: float
    min_hinge_h_dist_angstrom: float
    hinge_hbond_formed: bool


@dataclass(frozen=True)
class DockingResult:
    """Unified output returned for every docked molecule across Steps 3, 6, 8, 9."""

    mol_id: str
    input_smiles: str
    canonical_smiles: str
    engine_used: str
    engine_version: str
    seed: int
    success: bool
    error: str | None
    best_vina_affinity_kcal: float | None
    best_hinge_affinity_kcal: float | None
    best_cnn_score: float | None
    best_cnn_affinity: float | None
    any_hinge_hbond: bool
    n_poses: int
    poses: list[DockingPose]
    output_sdf: str | None
    runtime_sec: float


@dataclass(frozen=True)
class SeedRedockMetrics:
    """Redocking results for a single random seed starting strictly from 1D SMILES."""

    seed: int
    engine_used: str
    runtime_sec: float
    best_vina_affinity_kcal: float
    best_hinge_affinity_kcal: float | None
    top1_rmsd_angstrom: float
    best_rmsd_angstrom: float
    best_rmsd_mode_rank: int
    hinge_best_rmsd_angstrom: float | None
    crystal_local_opt_affinity_kcal: float | None
    passes_threshold: bool
    output_sdf: str


@dataclass(frozen=True)
class RedockingReport:
    """Phase 0B validation summary persisted to `results/step3_redocking_validation.json`."""

    pdb_id: str
    ligand_code: str
    drug_name: str
    canonical_smiles: str
    rmsd_threshold_angstrom: float
    box_center: tuple[float, float, float]
    box_size: tuple[float, float, float]
    box_padding_angstrom: float
    engine_used: str
    engine_version: str
    all_seeds_passed: bool
    mean_best_rmsd_angstrom: float
    mean_best_affinity_kcal: float
    per_seed: list[SeedRedockMetrics]


# ---------------------------------------------------------------------------
# Engine Resolution & Auto-Bootstrap
# ---------------------------------------------------------------------------
def _probe_wsl_gnina() -> tuple[str, str] | None:
    """Return `(wsl_gnina_path, version_line)` if WSL2 + GNINA are operational."""
    if os.name != "nt":
        return None
    if shutil.which("wsl") is None:
        return None
    try:
        probe = subprocess.run(
            [
                "wsl",
                "-e",
                "bash",
                "-lc",
                'for p in "$(command -v gnina 2>/dev/null)" "$HOME/.local/bin/gnina" "$HOME/bin/gnina"; '
                'do if [ -n "$p" ] && [ -x "$p" ]; then "$p" --version | head -n 1; echo "PATH:$p"; break; fi; done',
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if probe.returncode != 0 or not probe.stdout or "PATH:" not in probe.stdout:
        return None

    lines = [ln.strip() for ln in probe.stdout.splitlines() if ln.strip()]
    path_line = next((ln[5:] for ln in lines if ln.startswith("PATH:")), None)
    ver_line = next((ln for ln in lines if not ln.startswith("PATH:")), "gnina")
    if not path_line:
        return None
    return path_line, ver_line


def ensure_vina_binary(vina_version: str = "1.2.7") -> Path:
    """Locate or download the standalone AutoDock Vina binary in `ASCII_WORK_DIR/bin`."""
    bin_dir = ensure_ascii_dir("bin")
    exe_name = "vina.exe" if os.name == "nt" else "vina"
    cached = bin_dir / exe_name
    if cached.exists() and cached.stat().st_size > 100_000:
        return cached

    on_path = shutil.which("vina")
    if on_path:
        return Path(on_path)

    key = (vina_version, "nt" if os.name == "nt" else "posix")
    url = VINA_RELEASE_URLS.get(key)
    if url is None:
        raise RuntimeError(f"Unsupported Vina auto-download target: {key}")

    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    cached.write_bytes(resp.content)
    if os.name != "nt":
        cached.chmod(0o755)
    return cached


def detect_docking_engine(
    config: dict[str, Any] | None = None,
    force_engine: str | None = None,
) -> EngineInfo:
    """Resolve `gnina` (native/WSL2) or fall back cleanly to `vina`."""
    cfg = config if config is not None else load_config()
    dock_cfg = cfg["docking"]
    preferred = (force_engine or str(dock_cfg["primary_engine"])).lower()
    vina_ver = str(dock_cfg.get("vina_version", "1.2.7"))

    if preferred == "gnina":
        if os.name != "nt":
            native_gnina = shutil.which("gnina") or str(Path.home() / ".local/bin/gnina")
            if native_gnina and Path(native_gnina).exists():
                ver = subprocess.run(
                    [native_gnina, "--version"], capture_output=True, text=True, timeout=10
                )
                if ver.returncode == 0:
                    first = (ver.stdout or ver.stderr).splitlines()[0].strip()
                    return EngineInfo("gnina", "native", str(native_gnina), first)
        else:
            wsl_hit = _probe_wsl_gnina()
            if wsl_hit is not None:
                wsl_bin, ver_str = wsl_hit
                return EngineInfo("gnina", "wsl2", wsl_bin, ver_str)

        if force_engine == "gnina":
            raise RuntimeError(
                "GNINA was explicitly requested (`force_engine='gnina'`), but WSL2/GNINA is "
                "not installed yet. Run `wsl --install -d Ubuntu-24.04` as Administrator, "
                "reboot, and run `wsl bash scripts/setup_wsl_gnina.sh`."
            )

    vina_bin = ensure_vina_binary(vina_version=vina_ver)
    ver = subprocess.run([str(vina_bin), "--version"], capture_output=True, text=True, timeout=10)
    ver_line = (ver.stdout or ver.stderr).strip().splitlines()[0] if ver.returncode == 0 else f"AutoDock Vina v{vina_ver}"
    return EngineInfo("vina", "fallback_binary", str(vina_bin), ver_line)


# ---------------------------------------------------------------------------
# Ligand Preparation & Pose Reconstruction
# ---------------------------------------------------------------------------
def clean_meeko_pdbqt_types(pdbqt_text: str) -> str:
    """Normalize Meeko macrocycle/glue atom types (`CG0`/`G0` -> standard AD4 types)."""
    fixed: list[str] = []
    for line in pdbqt_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            parts = line.split()
            if len(parts) >= 3:
                atype = parts[-1]
                if atype in ("CG0", "C0", "G0"):
                    line = line[:77] + "C  " + line[80:]
                elif atype in ("OG0", "O0"):
                    line = line[:77] + "OA " + line[80:]
                elif atype in ("NG0", "N0"):
                    line = line[:77] + "NA " + line[80:]
                elif atype in ("SG0", "S0"):
                    line = line[:77] + "SA " + line[80:]
        fixed.append(line)
    return "\n".join(fixed) + "\n"


def prepare_ligand_from_smiles(
    smiles: str,
    mol_id: str,
    seed: int,
    out_pdbqt: Path,
    out_input_sdf: Path | None = None,
) -> tuple[Chem.Mol, str]:
    """Generate a de novo 3D conformer from 1D SMILES and export Meeko `.pdbqt`."""
    mol_2d = Chem.MolFromSmiles(smiles)
    if mol_2d is None:
        raise ValueError(f"Invalid SMILES for {mol_id}: {smiles!r}")

    # Keep largest organic fragment if salt counterions are accidentally passed
    frags = Chem.GetMolFrags(mol_2d, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        mol_2d = max(frags, key=lambda m: m.GetNumHeavyAtoms())

    canonical_smiles = Chem.MolToSmiles(Chem.RemoveHs(mol_2d))
    mol_3d = Chem.AddHs(Chem.MolFromSmiles(canonical_smiles))
    mol_3d.SetProp("_Name", mol_id)

    ri = mol_3d.GetRingInfo()
    is_macro = any(len(r) >= 12 for r in ri.AtomRings())

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useMacrocycleTorsions = is_macro
    params.numThreads = 1
    if AllChem.EmbedMolecule(mol_3d, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol_3d, params) != 0:
            raise ValueError(f"ETKDGv3 3D conformer embedding failed for {mol_id}: {canonical_smiles}")

    if AllChem.MMFFHasAllMoleculeParams(mol_3d):
        AllChem.MMFFOptimizeMolecule(mol_3d, mmffVariant="MMFF94s", maxIters=500)
    else:
        AllChem.UFFOptimizeMolecule(mol_3d, maxIters=500)

    if out_input_sdf is not None:
        w = Chem.SDWriter(str(out_input_sdf))
        try:
            w.write(mol_3d)
        finally:
            w.close()

    preparator = meeko.MoleculePreparation(rigid_macrocycles=is_macro)
    setups = preparator.prepare(mol_3d)
    if not setups:
        raise ValueError(f"Meeko produced zero setups for {mol_id}")
    pdbqt_str, is_ok, err_msg = meeko.PDBQTWriterLegacy.write_string(setups[0])
    if not is_ok:
        raise ValueError(f"Meeko PDBQT export failed for {mol_id}: {err_msg}")

    out_pdbqt.write_text(clean_meeko_pdbqt_types(pdbqt_str), encoding="ascii")
    return mol_3d, canonical_smiles


def _parse_vina_affinities(pdbqt_text: str) -> list[float]:
    affinities: list[float] = []
    for line in pdbqt_text.splitlines():
        if line.startswith("REMARK VINA RESULT:"):
            parts = line.split()
            if len(parts) >= 4:
                affinities.append(float(parts[3]))
        elif line.startswith("REMARK minimizedAffinity"):
            parts = line.split()
            if len(parts) >= 3:
                affinities.append(float(parts[2]))
    return affinities


def _evaluate_hinge_contact(
    pose_mol_no_h: Chem.Mol,
    hinge_n_xyz: np.ndarray,
    hinge_h_xyz: np.ndarray,
    max_heavy_dist: float,
) -> tuple[float, float, bool]:
    """Check whether any H-bond acceptor (`N`, `O`, `F`, `S`) engages the hinge NH."""
    conf = pose_mol_no_h.GetConformer()
    acceptor_coords: list[np.ndarray] = []
    for atom in pose_mol_no_h.GetAtoms():
        if atom.GetSymbol() in ("N", "O", "F", "S"):
            # Exclude quaternary/positively charged nitrogens with no lone pair
            if atom.GetSymbol() == "N" and atom.GetFormalCharge() > 0:
                continue
            p = conf.GetAtomPosition(atom.GetIdx())
            acceptor_coords.append(np.array([p.x, p.y, p.z], dtype=float))

    if not acceptor_coords:
        return 99.9, 99.9, False

    arr = np.asarray(acceptor_coords, dtype=float)
    d_n = np.linalg.norm(arr - hinge_n_xyz[None, :], axis=1)
    d_h = np.linalg.norm(arr - hinge_h_xyz[None, :], axis=1)
    best_idx = int(np.argmin(d_h))
    min_n = round(float(d_n[best_idx]), 3)
    min_h = round(float(d_h[best_idx]), 3)
    formed = bool(min_n <= max_heavy_dist and min_h <= 2.75)
    return min_n, min_h, formed


def compute_inplace_heavy_rmsd(
    docked_mol: Chem.Mol,
    crystal_ref_mol: Chem.Mol,
    conf_id: int = 0,
) -> float:
    """Compute symmetry-corrected IN-PLACE heavy-atom RMSD (no superimposition!).

    Uses `rdMolAlign.CalcRMS` which enumerates graph automorphisms between
    `docked_mol` and `crystal_ref_mol` while keeping coordinates strictly fixed
    in the receptor pocket frame.
    """
    probe_single = Chem.Mol(docked_mol, False, int(conf_id))
    probe_heavy = Chem.RemoveHs(probe_single)
    ref_heavy = Chem.RemoveHs(Chem.Mol(crystal_ref_mol))

    if probe_heavy.GetNumAtoms() != ref_heavy.GetNumAtoms():
        raise ValueError(
            f"Heavy-atom count mismatch in RMSD: docked={probe_heavy.GetNumAtoms()} "
            f"vs ref={ref_heavy.GetNumAtoms()}"
        )
    return float(rdMolAlign.CalcRMS(probe_heavy, ref_heavy))


# ---------------------------------------------------------------------------
# Docking Execution (`GNINA` + `Vina`)
# ---------------------------------------------------------------------------
def _run_vina_cli(
    exe_path: str,
    receptor_pdbqt: Path,
    ligand_pdbqt: Path,
    out_pdbqt: Path,
    box: dict[str, Any],
    exhaustiveness: int,
    num_modes: int,
    seed: int,
) -> None:
    n_cpu = max(1, min(8, os.cpu_count() or 4))
    cmd = [
        exe_path,
        "--receptor",
        str(receptor_pdbqt),
        "--ligand",
        str(ligand_pdbqt),
        "--center_x",
        f"{float(box['center_x']):.3f}",
        "--center_y",
        f"{float(box['center_y']):.3f}",
        "--center_z",
        f"{float(box['center_z']):.3f}",
        "--size_x",
        f"{float(box['size_x']):.3f}",
        "--size_y",
        f"{float(box['size_y']):.3f}",
        "--size_z",
        f"{float(box['size_z']):.3f}",
        "--exhaustiveness",
        str(int(exhaustiveness)),
        "--num_modes",
        str(int(num_modes)),
        "--seed",
        str(int(seed)),
        "--cpu",
        str(n_cpu),
        "--out",
        str(out_pdbqt),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0:
        raise RuntimeError(f"AutoDock Vina failed (exit {res.returncode}): {res.stderr.strip()}")


def _recover_gnina_pose_mol(
    raw_sdf_path: Path,
    canonical_smiles: str,
) -> list[Chem.Mol]:
    """Read GNINA output SDF poses, rescuing zwitterionic sulfoxides/N-oxides.

    OpenBabel inside GNINA sometimes writes `[S+]([O-])` or `[N+]([O-])=O` as
    hypervalent neutral `S=O` / `N(=O)=O`, causing RDKit's strict default
    sanitization (`SDMolSupplier(sanitize=True)`) to return `None` (`pool_0210`
    in Step 6). When strict parsing returns `None` for a pose record, we fall
    back to `sanitize=False`, preserve all GNINA SDF score tags and 3D heavy-atom
    coordinates, and restore formal charges / bond orders from `canonical_smiles`.
    """
    strict_suppl = Chem.SDMolSupplier(str(raw_sdf_path), sanitize=True, removeHs=False)
    lazy_suppl: Chem.SDMolSupplier | None = None
    template = Chem.MolFromSmiles(canonical_smiles)

    poses: list[Chem.Mol] = []
    for idx in range(len(strict_suppl)):
        m = strict_suppl[idx]
        if m is not None:
            poses.append(m)
            continue

        if lazy_suppl is None:
            lazy_suppl = Chem.SDMolSupplier(str(raw_sdf_path), sanitize=False, removeHs=False)
        raw_m = lazy_suppl[idx]
        if raw_m is None or template is None:
            continue
        saved_props = {k: raw_m.GetProp(k) for k in raw_m.GetPropNames()}
        try:
            heavy = Chem.RemoveHs(raw_m, sanitize=False)
            if heavy.GetNumAtoms() != template.GetNumAtoms():
                continue
            for atom in heavy.GetAtoms():
                atom.SetFormalCharge(0)
                atom.SetNoImplicit(False)
                atom.SetNumExplicitHs(0)
            rescued = AllChem.AssignBondOrdersFromTemplate(template, heavy)
            Chem.SanitizeMol(rescued)
            for k, v in saved_props.items():
                rescued.SetProp(str(k), str(v))
            poses.append(rescued)
        except Exception:  # noqa: BLE001
            continue
    return poses


def _run_gnina_cli(
    engine_info: EngineInfo,
    receptor_pdb: Path,
    ligand_sdf: Path,
    out_sdf: Path,
    box: dict[str, Any],
    exhaustiveness: int,
    num_modes: int,
    cnn_scoring: str,
    seed: int,
) -> None:
    n_cpu = max(1, min(8, os.cpu_count() or 4))
    rec_arg = to_wsl_path(receptor_pdb) if engine_info.mode == "wsl2" else str(receptor_pdb)
    lig_arg = to_wsl_path(ligand_sdf) if engine_info.mode == "wsl2" else str(ligand_sdf)
    out_arg = to_wsl_path(out_sdf) if engine_info.mode == "wsl2" else str(out_sdf)

    base_args = [
        engine_info.executable,
        "-r",
        rec_arg,
        "-l",
        lig_arg,
        "--center_x",
        f"{float(box['center_x']):.3f}",
        "--center_y",
        f"{float(box['center_y']):.3f}",
        "--center_z",
        f"{float(box['center_z']):.3f}",
        "--size_x",
        f"{float(box['size_x']):.3f}",
        "--size_y",
        f"{float(box['size_y']):.3f}",
        "--size_z",
        f"{float(box['size_z']):.3f}",
        "--exhaustiveness",
        str(int(exhaustiveness)),
        "--num_modes",
        str(int(num_modes)),
        "--cnn_scoring",
        cnn_scoring,
        "--seed",
        str(int(seed)),
        "--cpu",
        str(n_cpu),
        "-o",
        out_arg,
    ]

    def _invoke(extra: list[str]) -> subprocess.CompletedProcess[str]:
        full = base_args + extra
        if engine_info.mode == "wsl2":
            quoted = " ".join(f'"{a}"' for a in full)
            # Use Linux `timeout` inside WSL so timed-out gnina child processes
            # are reaped immediately instead of hanging WSL pipes.
            return subprocess.run(
                ["wsl", "-e", "bash", "-lc", f"timeout --kill-after=10s 300s {quoted}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=330,
            )
        return subprocess.run(
            full,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=330,
        )

    res = _invoke([])
    if res.returncode != 0:
        # Exit code 124/137 from Linux `timeout` means conformational search timed
        # out on a huge flexible molecule; retrying slower `--no_gpu` would only
        # waste another 300 s, so only fall back to `--no_gpu` on non-timeout errors.
        if res.returncode in (124, 137):
            raise RuntimeError(f"GNINA GPU run timed out after 300s (exit {res.returncode})")
        res_cpu = _invoke(["--no_gpu"])
        if res_cpu.returncode != 0:
            raise RuntimeError(
                f"GNINA failed with GPU ({res.stderr.strip()}) and --no_gpu ({res_cpu.stderr.strip()})"
            )


def dock_smiles(
    smiles: str,
    mol_id: str = "ligand",
    seed: int | None = None,
    config: dict[str, Any] | None = None,
    output_sdf: Path | None = None,
    force_engine: str | None = None,
) -> DockingResult:
    """Dock a 1D SMILES molecule into the prepared target pocket and export 3D poses."""
    cfg = config if config is not None else load_config()
    dock_cfg = cfg["docking"]
    target_cfg = cfg["target"]
    run_seed = int(seed if seed is not None else cfg["reproducibility"]["primary_seed"])

    t0 = time.perf_counter()
    engine_info = detect_docking_engine(cfg, force_engine=force_engine)
    rec_prep = prepare_receptor_structures(cfg)
    box = load_docking_box()

    hinge_n, hinge_h = get_hinge_donor_coordinates(
        Path(rec_prep.receptor_pdbqt),
        chain_id=str(target_cfg["chain_id"]),
        hinge_label=str(target_cfg["hinge_residue_pdb_1m17"]),
    )
    max_hinge_heavy = float(dock_cfg.get("hinge_hbond_max_heavy_dist_angstrom", 3.6))

    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", mol_id) or "ligand"
    work = ensure_ascii_dir(f"dock_runs/{safe_id}_s{run_seed}")
    staged_rec_pdbqt = stage_to_ascii(
        Path(rec_prep.receptor_pdbqt), subdir="dock_receptor", filename="receptor.pdbqt"
    )
    staged_rec_pdb = stage_to_ascii(
        Path(rec_prep.protonated_receptor_pdb), subdir="dock_receptor", filename="receptor_pH74.pdb"
    )

    lig_pdbqt = work / f"{safe_id}_in.pdbqt"
    lig_in_sdf = work / f"{safe_id}_in.sdf"

    try:
        _, canonical_smiles = prepare_ligand_from_smiles(
            smiles=smiles,
            mol_id=mol_id,
            seed=run_seed,
            out_pdbqt=lig_pdbqt,
            out_input_sdf=lig_in_sdf,
        )
    except Exception as exc:  # noqa: BLE001
        return DockingResult(
            mol_id=mol_id,
            input_smiles=smiles,
            canonical_smiles="",
            engine_used=engine_info.engine,
            engine_version=engine_info.version,
            seed=run_seed,
            success=False,
            error=f"ligand_prep_error: {exc}",
            best_vina_affinity_kcal=None,
            best_hinge_affinity_kcal=None,
            best_cnn_score=None,
            best_cnn_affinity=None,
            any_hinge_hbond=False,
            n_poses=0,
            poses=[],
            output_sdf=None,
            runtime_sec=round(time.perf_counter() - t0, 3),
        )

    staged_final_sdf = work / f"{safe_id}_poses.sdf"
    poses_meta: list[DockingPose] = []
    pose_mols_to_write: list[Chem.Mol] = []

    try:
        if engine_info.engine == "gnina":
            raw_gnina_sdf = work / f"{safe_id}_gnina_raw.sdf"
            _run_gnina_cli(
                engine_info=engine_info,
                receptor_pdb=staged_rec_pdb,
                ligand_sdf=lig_in_sdf,
                out_sdf=raw_gnina_sdf,
                box=box,
                exhaustiveness=int(dock_cfg["exhaustiveness"]),
                num_modes=int(dock_cfg["num_modes"]),
                cnn_scoring=str(dock_cfg.get("cnn_scoring", "rescore")),
                seed=run_seed,
            )
            recovered_mols = _recover_gnina_pose_mol(raw_gnina_sdf, canonical_smiles)
            for idx, m in enumerate(recovered_mols):
                aff = float(m.GetProp("minimizedAffinity")) if m.HasProp("minimizedAffinity") else 0.0
                cnn_s = float(m.GetProp("CNNscore")) if m.HasProp("CNNscore") else None
                cnn_a = float(m.GetProp("CNNaffinity")) if m.HasProp("CNNaffinity") else None
                min_n, min_h, hb = _evaluate_hinge_contact(
                    Chem.RemoveHs(Chem.Mol(m)), hinge_n, hinge_h, max_hinge_heavy
                )
                pose = DockingPose(
                    mode_rank=idx + 1,
                    vina_affinity_kcal=round(aff, 3),
                    cnn_score=round(cnn_s, 4) if cnn_s is not None else None,
                    cnn_affinity=round(cnn_a, 3) if cnn_a is not None else None,
                    min_hinge_n_dist_angstrom=min_n,
                    min_hinge_h_dist_angstrom=min_h,
                    hinge_hbond_formed=hb,
                )
                poses_meta.append(pose)
                pose_mols_to_write.append(m)
        else:
            out_pdbqt = work / f"{safe_id}_vina_out.pdbqt"
            _run_vina_cli(
                exe_path=engine_info.executable,
                receptor_pdbqt=staged_rec_pdbqt,
                ligand_pdbqt=lig_pdbqt,
                out_pdbqt=out_pdbqt,
                box=box,
                exhaustiveness=int(dock_cfg["exhaustiveness"]),
                num_modes=int(dock_cfg["num_modes"]),
                seed=run_seed,
            )
            pdbqt_text = out_pdbqt.read_text(encoding="ascii")
            affinities = _parse_vina_affinities(pdbqt_text)
            pmol = meeko.PDBQTMolecule(pdbqt_text, is_dlg=False, skip_typing=True)
            rd_mols = meeko.RDKitMolCreate.from_pdbqt_mol(pmol)
            if not rd_mols or rd_mols[0] is None:
                raise RuntimeError("Meeko failed to reconstruct RDKit conformers from docked PDBQT")
            multi_conf_mol = rd_mols[0]
            template = Chem.MolFromSmiles(canonical_smiles)

            for idx in range(multi_conf_mol.GetNumConformers()):
                single = Chem.Mol(multi_conf_mol, False, idx)
                single_no_h = Chem.RemoveHs(single)
                if template is not None and single_no_h.GetNumAtoms() == template.GetNumAtoms():
                    try:
                        single_no_h = AllChem.AssignBondOrdersFromTemplate(template, single_no_h)
                    except Exception:  # noqa: BLE001
                        pass
                aff = affinities[idx] if idx < len(affinities) else float("nan")
                min_n, min_h, hb = _evaluate_hinge_contact(
                    single_no_h, hinge_n, hinge_h, max_hinge_heavy
                )
                pose = DockingPose(
                    mode_rank=idx + 1,
                    vina_affinity_kcal=round(float(aff), 3),
                    cnn_score=None,
                    cnn_affinity=None,
                    min_hinge_n_dist_angstrom=min_n,
                    min_hinge_h_dist_angstrom=min_h,
                    hinge_hbond_formed=hb,
                )
                poses_meta.append(pose)
                pose_mols_to_write.append(single)

        writer = Chem.SDWriter(str(staged_final_sdf))
        try:
            for m_pose, meta in zip(pose_mols_to_write, poses_meta):
                m_pose.SetProp("_Name", f"{mol_id}_mode{meta.mode_rank}")
                m_pose.SetProp("mol_id", mol_id)
                m_pose.SetProp("canonical_smiles", canonical_smiles)
                m_pose.SetProp("engine_used", engine_info.engine)
                m_pose.SetProp("mode_rank", str(meta.mode_rank))
                m_pose.SetProp("vina_affinity_kcal", f"{meta.vina_affinity_kcal:.3f}")
                if meta.cnn_score is not None:
                    m_pose.SetProp("cnn_score", f"{meta.cnn_score:.4f}")
                if meta.cnn_affinity is not None:
                    m_pose.SetProp("cnn_affinity", f"{meta.cnn_affinity:.3f}")
                m_pose.SetProp("hinge_hbond_formed", str(meta.hinge_hbond_formed))
                m_pose.SetProp("min_hinge_n_dist_angstrom", f"{meta.min_hinge_n_dist_angstrom:.3f}")
                m_pose.SetProp("min_hinge_h_dist_angstrom", f"{meta.min_hinge_h_dist_angstrom:.3f}")
                writer.write(m_pose)
        finally:
            writer.close()

    except Exception as exc:  # noqa: BLE001
        return DockingResult(
            mol_id=mol_id,
            input_smiles=smiles,
            canonical_smiles=canonical_smiles,
            engine_used=engine_info.engine,
            engine_version=engine_info.version,
            seed=run_seed,
            success=False,
            error=f"docking_exec_error: {exc}",
            best_vina_affinity_kcal=None,
            best_hinge_affinity_kcal=None,
            best_cnn_score=None,
            best_cnn_affinity=None,
            any_hinge_hbond=False,
            n_poses=0,
            poses=[],
            output_sdf=None,
            runtime_sec=round(time.perf_counter() - t0, 3),
        )

    final_sdf_str: str | None = str(staged_final_sdf)
    if output_sdf is not None:
        synced = sync_from_ascii(staged_final_sdf, Path(output_sdf))
        final_sdf_str = str(synced)

    best_vina = min((p.vina_affinity_kcal for p in poses_meta), default=None)
    hinge_affs = [p.vina_affinity_kcal for p in poses_meta if p.hinge_hbond_formed]
    best_hinge_vina = min(hinge_affs) if hinge_affs else None
    cnn_scores = [p.cnn_score for p in poses_meta if p.cnn_score is not None]
    cnn_affs = [p.cnn_affinity for p in poses_meta if p.cnn_affinity is not None]

    return DockingResult(
        mol_id=mol_id,
        input_smiles=smiles,
        canonical_smiles=canonical_smiles,
        engine_used=engine_info.engine,
        engine_version=engine_info.version,
        seed=run_seed,
        success=len(poses_meta) > 0,
        error=None if poses_meta else "zero_poses_generated",
        best_vina_affinity_kcal=best_vina,
        best_hinge_affinity_kcal=best_hinge_vina,
        best_cnn_score=max(cnn_scores) if cnn_scores else None,
        best_cnn_affinity=max(cnn_affs) if cnn_affs else None,
        any_hinge_hbond=bool(hinge_affs),
        n_poses=len(poses_meta),
        poses=poses_meta,
        output_sdf=final_sdf_str,
        runtime_sec=round(time.perf_counter() - t0, 3),
    )


def dock_smiles_batch(
    items: list[tuple[str, str]],
    seed: int | None = None,
    config: dict[str, Any] | None = None,
    output_dir: Path | None = None,
    max_budget: int | None = None,
) -> list[DockingResult]:
    """Dock a batch of `(mol_id, smiles)` pairs while enforcing the oracle budget."""
    cfg = config if config is not None else load_config()
    budget_cap = int(max_budget if max_budget is not None else cfg["docking"]["total_oracle_budget"])
    if len(items) > budget_cap:
        raise ValueError(
            f"Requested {len(items)} 3D docking calls, exceeding configured oracle budget ({budget_cap})."
        )

    results: list[DockingResult] = []
    for mol_id, smi in items:
        out_sdf = (Path(output_dir) / f"{mol_id}_poses.sdf") if output_dir is not None else None
        results.append(dock_smiles(smiles=smi, mol_id=mol_id, seed=seed, config=cfg, output_sdf=out_sdf))
    return results


# ---------------------------------------------------------------------------
# Phase 0B Validation: 1M17 Erlotinib (`AQ4`) De Novo Redocking
# ---------------------------------------------------------------------------
def _score_crystal_local_opt(
    engine_info: EngineInfo,
    receptor_pdbqt: Path,
    crystal_sdf: Path,
    box: dict[str, Any],
) -> float | None:
    """Measure local-minimized Vina energy (`kcal/mol`) of the X-ray pose as reference."""
    if engine_info.engine != "vina":
        return None
    work = ensure_ascii_dir("redock_crystal_ref")
    staged_sdf = stage_to_ascii(crystal_sdf, subdir="redock_crystal_ref", filename="cryst.sdf")
    staged_rec = stage_to_ascii(receptor_pdbqt, subdir="redock_crystal_ref", filename="rec.pdbqt")
    cryst_mol = Chem.SDMolSupplier(str(staged_sdf), removeHs=False)[0]
    if cryst_mol is None:
        return None
    cryst_h = Chem.AddHs(cryst_mol, addCoords=True)
    prep = meeko.MoleculePreparation()
    pdbqt_str, ok, _ = meeko.PDBQTWriterLegacy.write_string(prep.prepare(cryst_h)[0])
    if not ok:
        return None
    cryst_pdbqt = work / "cryst_pose.pdbqt"
    cryst_pdbqt.write_text(clean_meeko_pdbqt_types(pdbqt_str), encoding="ascii")

    res = subprocess.run(
        [
            engine_info.executable,
            "--receptor",
            str(staged_rec),
            "--ligand",
            str(cryst_pdbqt),
            "--center_x",
            f"{float(box['center_x']):.3f}",
            "--center_y",
            f"{float(box['center_y']):.3f}",
            "--center_z",
            f"{float(box['center_z']):.3f}",
            "--size_x",
            f"{float(box['size_x']):.3f}",
            "--size_y",
            f"{float(box['size_y']):.3f}",
            "--size_z",
            f"{float(box['size_z']):.3f}",
            "--local_only",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res.returncode != 0:
        return None
    for line in res.stdout.splitlines():
        if "Estimated Free Energy of Binding" in line:
            match = re.search(r"(-?[0-9]+\.[0-9]+)", line)
            if match:
                return round(float(match.group(1)), 3)
    return None


def run_erlotinib_redocking(
    seeds: list[int] | None = None,
    config: dict[str, Any] | None = None,
    force_engine: str | None = None,
    output_json: Path | None = None,
    structures_dir: Path | None = None,
) -> RedockingReport:
    """Validate the 3D docking pipeline by redocking Erlotinib strictly from 1D SMILES."""
    cfg = config if config is not None else load_config()
    target_cfg = cfg["target"]
    dock_cfg = cfg["docking"]
    eval_seeds = list(seeds) if seeds is not None else list(cfg["reproducibility"]["seeds"])
    struct_dir = Path(structures_dir) if structures_dir is not None else STRUCTURES_DIR

    # Ensure box JSON matches current experiment.yaml (e.g., calibrated box_padding_angstrom)
    if structures_dir is None:
        prepare_target(config=cfg)
        rec_prep = prepare_receptor_structures(config=cfg)
    else:
        prepare_target(config=cfg, structures_dir=struct_dir)
        rec_prep = prepare_receptor_structures(config=cfg, structures_dir=struct_dir)
    box = load_docking_box(struct_dir / f"{str(target_cfg['pdb_id']).upper()}_box.json")
    engine_info = detect_docking_engine(cfg, force_engine=force_engine)

    pdb_id = str(target_cfg["pdb_id"]).upper()
    lig_code = str(target_cfg["reference_ligand_code"]).upper()
    drug_name = str(target_cfg["reference_drug_name"])
    ref_smiles = str(target_cfg["reference_drug_smiles"])
    rmsd_thresh = float(target_cfg["redocking_rmsd_threshold_angstrom"])

    cryst_sdf = struct_dir / f"{lig_code}_crystal_ref.sdf"
    staged_cryst = stage_to_ascii(cryst_sdf, subdir="redock_eval", filename=f"{lig_code}_cryst.sdf")
    cryst_mol = Chem.SDMolSupplier(str(staged_cryst), removeHs=True)[0]
    if cryst_mol is None:
        raise RuntimeError(f"Could not read crystal ligand reference SDF: {cryst_sdf}")

    cryst_local_aff = _score_crystal_local_opt(
        engine_info=engine_info,
        receptor_pdbqt=Path(rec_prep.receptor_pdbqt),
        crystal_sdf=cryst_sdf,
        box=box,
    )

    per_seed_metrics: list[SeedRedockMetrics] = []
    for s in eval_seeds:
        dest_sdf = struct_dir / f"{lig_code}_redocked_seed{s}.sdf"
        dock_res = dock_smiles(
            smiles=ref_smiles,
            mol_id=f"{lig_code}_{drug_name}_s{s}",
            seed=s,
            config=cfg,
            output_sdf=dest_sdf,
            force_engine=force_engine,
        )
        if not dock_res.success or dock_res.output_sdf is None:
            raise RuntimeError(f"Erlotinib redocking failed for seed {s}: {dock_res.error}")

        staged_out = stage_to_ascii(dest_sdf, subdir="redock_eval", filename=f"out_s{s}.sdf")
        docked_mols = [m for m in Chem.SDMolSupplier(str(staged_out), removeHs=True) if m is not None]
        rmsds = [compute_inplace_heavy_rmsd(m, cryst_mol, conf_id=0) for m in docked_mols]

        top1_rmsd = round(rmsds[0], 3)
        best_idx = int(np.argmin(rmsds))
        best_rmsd = round(rmsds[best_idx], 3)

        hinge_rmsds = [
            rmsds[i]
            for i, p in enumerate(dock_res.poses)
            if i < len(rmsds) and p.hinge_hbond_formed
        ]
        hinge_best_rmsd = round(min(hinge_rmsds), 3) if hinge_rmsds else None

        assert dock_res.best_vina_affinity_kcal is not None
        per_seed_metrics.append(
            SeedRedockMetrics(
                seed=int(s),
                engine_used=dock_res.engine_used,
                runtime_sec=dock_res.runtime_sec,
                best_vina_affinity_kcal=dock_res.best_vina_affinity_kcal,
                best_hinge_affinity_kcal=dock_res.best_hinge_affinity_kcal,
                top1_rmsd_angstrom=top1_rmsd,
                best_rmsd_angstrom=best_rmsd,
                best_rmsd_mode_rank=best_idx + 1,
                hinge_best_rmsd_angstrom=hinge_best_rmsd,
                crystal_local_opt_affinity_kcal=cryst_local_aff,
                passes_threshold=bool(best_rmsd < rmsd_thresh),
                output_sdf=str(dest_sdf),
            )
        )

    # Copy primary seed pose file to canonical AQ4_redocked_poses.sdf for downstream UI
    primary_seed = int(cfg["reproducibility"]["primary_seed"])
    primary_sdf = struct_dir / f"{lig_code}_redocked_seed{primary_seed}.sdf"
    if primary_sdf.exists():
        shutil.copy2(primary_sdf, struct_dir / f"{lig_code}_redocked_poses.sdf")

    report = RedockingReport(
        pdb_id=pdb_id,
        ligand_code=lig_code,
        drug_name=drug_name,
        canonical_smiles=Chem.MolToSmiles(Chem.MolFromSmiles(ref_smiles)),
        rmsd_threshold_angstrom=rmsd_thresh,
        box_center=(float(box["center_x"]), float(box["center_y"]), float(box["center_z"])),
        box_size=(float(box["size_x"]), float(box["size_y"]), float(box["size_z"])),
        box_padding_angstrom=float(dock_cfg["box_padding_angstrom"]),
        engine_used=engine_info.engine,
        engine_version=engine_info.version,
        all_seeds_passed=all(m.passes_threshold for m in per_seed_metrics),
        mean_best_rmsd_angstrom=round(float(np.mean([m.best_rmsd_angstrom for m in per_seed_metrics])), 3),
        mean_best_affinity_kcal=round(float(np.mean([m.best_vina_affinity_kcal for m in per_seed_metrics])), 3),
        per_seed=per_seed_metrics,
    )

    out_json = Path(output_json) if output_json is not None else (RESULTS_DIR / "step3_redocking_validation.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = run_erlotinib_redocking()
    print(f"=== Phase 0B Redocking Validation ({report.pdb_id} / {report.drug_name}) ===")
    print(f"Engine        : {report.engine_used} ({report.engine_version})")
    print(f"Box center    : {report.box_center}")
    print(f"Box size (A)  : {report.box_size} (padding={report.box_padding_angstrom} A)")
    for m in report.per_seed:
        status = "PASS" if m.passes_threshold else "FAIL"
        print(
            f"  [Seed {m.seed:4d}] [{status}] best_RMSD={m.best_rmsd_angstrom:.3f} A "
            f"(mode #{m.best_rmsd_mode_rank}, top1={m.top1_rmsd_angstrom:.3f} A, "
            f"hinge_RMSD={m.hinge_best_rmsd_angstrom} A) | "
            f"Vina={m.best_vina_affinity_kcal:.3f} kcal/mol "
            f"(hinge={m.best_hinge_affinity_kcal}) | {m.runtime_sec:.2f}s"
        )
    print(
        f"Summary       : mean_best_RMSD={report.mean_best_rmsd_angstrom:.3f} A "
        f"(threshold < {report.rmsd_threshold_angstrom:.1f} A), "
        f"mean_Vina={report.mean_best_affinity_kcal:.3f} kcal/mol"
    )
    return 0 if report.all_seeds_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
