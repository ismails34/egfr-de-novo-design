"""Step 3 (Phase 0B): pH-aware receptor protonation and PDBQT preparation.

Consumes `1M17_receptor_clean.pdb` produced in Step 2 (which has no hydrogens
because 1M17 was solved at 2.60 A X-ray resolution) and generates two
biophysically consistent receptor files under `data/structures/`:

1. `1M17_receptor_pH74.pdb` - All-atom receptor protonated at physiological pH
   (`target.ph = 7.4`: deprotonated ASP-/GLU-, protonated LYS+/ARG+, neutral
   HIE histidine) with residue-grouped atom ordering. Used directly by GNINA
   and by Step 9 (`ProLIF` / `PoseBusters`).
2. `1M17_receptor.pdbqt`    - Rigid AutoDock4/Vina receptor PDBQT with polar
   hydrogen-bond donors (`HD`) placed immediately inside their parent residue
   records so Vina's per-residue parser (`parse_pdbqt_rigid`) properly assigns
   hydrogen-bond donor capability (`XS_TYPE_N_D`) to the hinge amide `MET769 N`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem

from src.data.pdb_prep import parse_hinge_label
from src.utils.config import load_config
from src.utils.paths import (
    STRUCTURES_DIR,
    ensure_ascii_dir,
    stage_to_ascii,
    sync_from_ascii,
)

_AROMATIC_RESIDUE_ATOMS: dict[str, set[str]] = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "CD2", "CE1"},
    "HID": {"CG", "CD2", "CE1"},
    "HIE": {"CG", "CD2", "CE1"},
    "HIP": {"CG", "CD2", "CE1"},
}


@dataclass(frozen=True)
class ReceptorPrepResult:
    """Artifacts and verification metrics for the protonated docking receptor."""

    pdb_id: str
    ph: float
    clean_receptor_pdb: str
    protonated_receptor_pdb: str
    receptor_pdbqt: str
    n_heavy_atoms: int
    n_total_atoms_ph74: int
    n_polar_hydrogens_pdbqt: int
    hinge_residue_label: str
    hinge_backbone_n_coords: tuple[float, float, float]
    hinge_amide_h_coords: tuple[float, float, float]
    hinge_h_to_crystal_ligand_angstrom: float | None


def _apply_titratable_states_at_ph(rec_mol: Chem.Mol, ph: float) -> None:
    """Assign standard Henderson-Hasselbalch sidechain formal charges for target pH."""
    for atom in rec_mol.GetAtoms():
        ri = atom.GetPDBResidueInfo()
        if ri is None:
            continue
        rname = ri.GetResidueName().strip().upper()
        aname = ri.GetName().strip().upper()

        if rname == "ASP" and aname == "OD2":
            if ph >= 4.0:
                atom.SetFormalCharge(-1)
                atom.SetNumExplicitHs(0)
        elif rname == "GLU" and aname == "OE2":
            if ph >= 4.4:
                atom.SetFormalCharge(-1)
                atom.SetNumExplicitHs(0)
        elif rname == "LYS" and aname == "NZ":
            if ph <= 10.5:
                atom.SetFormalCharge(1)
                atom.SetNumExplicitHs(3)
        elif rname == "ARG" and aname == "NH2":
            if ph <= 12.0:
                atom.SetFormalCharge(1)
                atom.SetNumExplicitHs(2)
        elif rname == "HIS" and aname == "ND1" and ph < 6.2:
            atom.SetFormalCharge(1)
            atom.SetNumExplicitHs(1)


def _group_atoms_by_residue(
    rec_h: Chem.Mol,
) -> tuple[list[tuple[str, int, str, str]], dict[tuple[str, int, str, str], list[Chem.Atom]]]:
    """Group atoms by `(chain, resSeq, iCode, resName)` preserving sequence order."""
    res_order: list[tuple[str, int, str, str]] = []
    res_atoms: dict[tuple[str, int, str, str], list[Chem.Atom]] = defaultdict(list)
    for atom in rec_h.GetAtoms():
        ri = atom.GetPDBResidueInfo()
        if ri is None:
            key = ("A", 0, " ", "UNK")
        else:
            key = (
                ri.GetChainId() or "A",
                int(ri.GetResidueNumber()),
                ri.GetInsertionCode() or " ",
                ri.GetResidueName().strip().upper(),
            )
        if key not in res_atoms:
            res_order.append(key)
        res_atoms[key].append(atom)
    return res_order, res_atoms


def _format_atom_name_col(atom_name: str, elem: str) -> str:
    clean = atom_name.strip()
    if len(clean) >= 4:
        return clean[:4]
    if len(elem) == 2:
        return f"{clean:<4s}"
    return f" {clean:<3s}"


def _write_grouped_pdb_and_pdbqt(
    rec_h: Chem.Mol,
    pdb_out: Path,
    pdbqt_out: Path,
) -> int:
    """Write residue-grouped all-atom PDB and polar-H AutoDock4/Vina PDBQT."""
    conf = rec_h.GetConformer()
    res_order, res_atoms = _group_atoms_by_residue(rec_h)

    pdb_lines: list[str] = []
    pdbqt_lines: list[str] = []
    pdb_serial = 0
    pdbqt_serial = 0
    n_polar_h = 0

    for chain, rseq, icode, rname in res_order:
        icode_ch = (icode or " ")[0]
        h_counter = 0
        for atom in res_atoms[(chain, rseq, icode, rname)]:
            ri = atom.GetPDBResidueInfo()
            elem = atom.GetSymbol().upper()
            raw_name = ri.GetName().strip() if ri is not None else elem
            if elem == "H" and raw_name in ("H", ""):
                h_counter += 1
                raw_name = "H" if h_counter == 1 else f"H{h_counter}"

            name_col = _format_atom_name_col(raw_name, elem)
            pos = conf.GetAtomPosition(atom.GetIdx())
            pdb_serial += 1
            pdb_lines.append(
                f"ATOM  {pdb_serial:5d} {name_col} {rname:>3s} {chain:1s}{rseq:4d}{icode_ch:1s}   "
                f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00 20.00          {elem:>2s}\n"
            )

            # AutoDock4 / Vina united-atom receptor typing: keep polar H (bonded to N/O/S) as HD
            if elem == "H":
                nbrs = atom.GetNeighbors()
                if not nbrs or nbrs[0].GetSymbol().upper() not in ("N", "O", "S"):
                    continue
                ad_type = "HD"
                n_polar_h += 1
            elif elem == "C":
                ad_type = "A" if raw_name in _AROMATIC_RESIDUE_ATOMS.get(rname, set()) else "C"
            elif elem == "O":
                ad_type = "OA"
            elif elem == "N":
                has_h = any(n.GetSymbol().upper() == "H" for n in atom.GetNeighbors())
                ad_type = "NA" if (rname in ("HIS", "HID", "HIE") and not has_h and raw_name in ("ND1", "NE2")) else "N"
            elif elem == "S":
                ad_type = "SA"
            elif elem == "P":
                ad_type = "P"
            else:
                ad_type = elem.capitalize()

            pdbqt_serial += 1
            chg = float(atom.GetFormalCharge())
            pdbqt_lines.append(
                f"ATOM  {pdbqt_serial:5d} {name_col} {rname:>3s} {chain:1s}{rseq:4d}{icode_ch:1s}   "
                f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00    {chg:+6.3f} {ad_type:<2s}\n"
            )

    pdb_lines.append("TER\nEND\n")
    pdb_out.write_text("".join(pdb_lines), encoding="ascii")
    pdbqt_out.write_text("".join(pdbqt_lines), encoding="ascii")
    return n_polar_h


def get_hinge_donor_coordinates(
    receptor_pdbqt_or_pdb: Path,
    chain_id: str,
    hinge_label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(backbone_N_xyz, amide_H_xyz)` for the configured hinge residue."""
    expected_resname, expected_seq = parse_hinge_label(hinge_label)
    n_coord: np.ndarray | None = None
    h_candidates: list[np.ndarray] = []

    for line in Path(receptor_pdbqt_or_pdb).read_text(encoding="ascii", errors="replace").splitlines():
        if not line.startswith("ATOM  "):
            continue
        if line[21] != chain_id:
            continue
        try:
            seq = int(line[22:26])
        except ValueError:
            continue
        if seq != expected_seq:
            continue
        rname = line[17:20].strip().upper()
        if rname != expected_resname:
            raise ValueError(
                f"Hinge residue mismatch at {chain_id}:{expected_seq}: expected {expected_resname}, got {rname}"
            )
        aname = line[12:16].strip().upper()
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
        if aname == "N":
            n_coord = xyz
        elif aname.startswith("H"):
            h_candidates.append(xyz)

    if n_coord is None:
        raise ValueError(f"Backbone N atom not found for hinge residue {chain_id}:{hinge_label}")
    if not h_candidates:
        raise ValueError(
            f"No polar amide H atom found on hinge residue {chain_id}:{hinge_label} in {receptor_pdbqt_or_pdb}"
        )
    # Backbone amide H is covalently bonded to N (~1.01 A)
    amide_h = min(h_candidates, key=lambda h: float(np.linalg.norm(h - n_coord)))
    if float(np.linalg.norm(amide_h - n_coord)) > 1.30:
        raise ValueError(
            f"Closest H in {chain_id}:{hinge_label} is not bonded to backbone N "
            f"(d={float(np.linalg.norm(amide_h - n_coord)):.2f} A)"
        )
    return n_coord, amide_h


def prepare_receptor_structures(
    config: dict[str, Any] | None = None,
    structures_dir: Path | None = None,
    force: bool = False,
) -> ReceptorPrepResult:
    """Protonate `<PDB>_receptor_clean.pdb` at configured pH and export `.pdb` + `.pdbqt`."""
    cfg = config if config is not None else load_config()
    target_cfg = cfg["target"]
    pdb_id = str(target_cfg["pdb_id"]).upper()
    chain_id = str(target_cfg["chain_id"])
    ph = float(target_cfg["ph"])
    hinge_label = str(target_cfg["hinge_residue_pdb_1m17"])
    lig_code = str(target_cfg["reference_ligand_code"]).upper()

    out_dir = Path(structures_dir) if structures_dir is not None else STRUCTURES_DIR
    clean_pdb = out_dir / f"{pdb_id}_receptor_clean.pdb"
    if not clean_pdb.exists():
        raise FileNotFoundError(
            f"Clean receptor not found: {clean_pdb}. Run Step 2 (`python -m src.data.pdb_prep`) first."
        )

    ph_tag = f"pH{str(ph).replace('.', '')}"
    dest_ph_pdb = out_dir / f"{pdb_id}_receptor_{ph_tag}.pdb"
    dest_pdbqt = out_dir / f"{pdb_id}_receptor.pdbqt"

    work = ensure_ascii_dir("receptor_prep")
    staged_clean = stage_to_ascii(clean_pdb, subdir="receptor_prep", filename=f"{pdb_id}_clean.pdb")

    rec_mol = Chem.MolFromPDBFile(str(staged_clean), sanitize=True, removeHs=False)
    if rec_mol is None:
        raise ValueError(f"RDKit failed to parse clean receptor PDB: {clean_pdb}")
    n_heavy = rec_mol.GetNumAtoms()

    if force or not (dest_ph_pdb.exists() and dest_pdbqt.exists()):
        _apply_titratable_states_at_ph(rec_mol, ph=ph)
        Chem.SanitizeMol(rec_mol)
        rec_h = Chem.AddHs(rec_mol, addCoords=True, addResidueInfo=True)
        n_total = rec_h.GetNumAtoms()

        staged_ph_pdb = work / f"{pdb_id}_receptor_{ph_tag}.pdb"
        staged_pdbqt = work / f"{pdb_id}_receptor.pdbqt"
        n_polar_h = _write_grouped_pdb_and_pdbqt(rec_h, staged_ph_pdb, staged_pdbqt)

        sync_from_ascii(staged_ph_pdb, dest_ph_pdb)
        sync_from_ascii(staged_pdbqt, dest_pdbqt)
    else:
        n_total = sum(
            1 for ln in dest_ph_pdb.read_text(encoding="ascii").splitlines() if ln.startswith("ATOM  ")
        )
        n_polar_h = sum(
            1
            for ln in dest_pdbqt.read_text(encoding="ascii").splitlines()
            if ln.startswith("ATOM  ") and ln.rstrip().endswith("HD")
        )

    n_xyz, h_xyz = get_hinge_donor_coordinates(dest_pdbqt, chain_id=chain_id, hinge_label=hinge_label)

    # Measure amide H distance to crystal reference ligand if present
    cryst_sdf = out_dir / f"{lig_code}_crystal_ref.sdf"
    h_to_lig: float | None = None
    if cryst_sdf.exists():
        staged_sdf = stage_to_ascii(cryst_sdf, subdir="receptor_prep", filename=f"{lig_code}_ref.sdf")
        ref_mol = Chem.SDMolSupplier(str(staged_sdf), removeHs=True)[0]
        if ref_mol is not None:
            lig_xyz = ref_mol.GetConformer().GetPositions()
            h_to_lig = round(float(np.linalg.norm(lig_xyz - h_xyz[None, :], axis=1).min()), 3)

    return ReceptorPrepResult(
        pdb_id=pdb_id,
        ph=ph,
        clean_receptor_pdb=str(clean_pdb),
        protonated_receptor_pdb=str(dest_ph_pdb),
        receptor_pdbqt=str(dest_pdbqt),
        n_heavy_atoms=n_heavy,
        n_total_atoms_ph74=n_total,
        n_polar_hydrogens_pdbqt=n_polar_h,
        hinge_residue_label=hinge_label,
        hinge_backbone_n_coords=(round(float(n_xyz[0]), 3), round(float(n_xyz[1]), 3), round(float(n_xyz[2]), 3)),
        hinge_amide_h_coords=(round(float(h_xyz[0]), 3), round(float(h_xyz[1]), 3), round(float(h_xyz[2]), 3)),
        hinge_h_to_crystal_ligand_angstrom=h_to_lig,
    )
