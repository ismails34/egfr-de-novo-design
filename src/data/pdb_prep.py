"""Step 2 (Phase 0A): crystal-structure preparation for the docking target.

Takes PDB `1M17` (human EGFR tyrosine kinase domain co-crystallised with the
FDA-approved inhibitor erlotinib, HET code `AQ4`) and produces the three
artifacts every later phase depends on:

1. `1M17_receptor_clean.pdb`  - protein-only receptor (no waters, no ligand,
                                single altLoc) used as the docking receptor.
2. `AQ4_crystal_ref.sdf/.pdb` - the co-crystal erlotinib pose with correct bond
                                orders. This is the ground truth for the Step 3
                                redocking RMSD test (< 2.0 A) and the reference
                                molecule every generated candidate is compared
                                against.
3. `1M17_box.json`            - docking search box derived FROM the crystal
                                ligand, never hand-typed coordinates.

Scientific-integrity notes
--------------------------
* Nothing here is hardcoded: every constant comes from `configs/experiment.yaml`
  via `src.utils.config.load_config()` (CLAUDE.md section 2.1).
* Bond orders cannot be read from a PDB file, so the extracted ligand is
  reconciled against the reference SMILES with
  `AssignBondOrdersFromTemplate`. We then assert that the resulting canonical
  SMILES equals the configured erlotinib SMILES - this is what actually proves
  the extracted 3D pose *is* erlotinib and not a mis-parsed fragment.
* RDKit's writers are C++ and are given only pure-ASCII paths through
  `src.utils.paths` (CLAUDE.md section 2.2), because the repository lives under
  a Turkish-character Windows path.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

from src.utils.config import load_config
from src.utils.paths import (
    RAW_DATA_DIR,
    STRUCTURES_DIR,
    ensure_ascii_dir,
    sync_from_ascii,
)

RCSB_PDB_URL_TEMPLATE = "https://files.rcsb.org/download/{pdb_id}.pdb"

# Alternate-location convention: 1M17 carries altLoc A/B for a few side chains.
# Keeping both would hand the docking engine two overlapping copies of the same
# atoms, so we keep the blank and the first labelled location only.
ACCEPTED_ALTLOCS = (" ", "", "A")

_HINGE_PATTERN = re.compile(r"^([A-Za-z]{3})(\d+)$")

RDLogger.DisableLog("rdApp.warning")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HingeCheck:
    """Outcome of verifying the hinge methionine against the real structure."""

    chain_id: str
    residue_seq: int
    expected_resname: str
    observed_resname: str
    matches: bool
    min_distance_to_ligand_angstrom: float
    uniprot_equivalent: str


@dataclass(frozen=True)
class DockingBox:
    """Docking search box derived from the crystal ligand's own coordinates."""

    center_x: float
    center_y: float
    center_z: float
    size_x: float
    size_y: float
    size_z: float
    padding_angstrom: float
    min_size_angstrom: float
    derived_from: str
    ligand_extent_x: float
    ligand_extent_y: float
    ligand_extent_z: float
    n_ligand_atoms: int


@dataclass(frozen=True)
class TargetPrepResult:
    """Everything Step 3 (docking) needs to know about the prepared target."""

    pdb_id: str
    resolution_angstrom: float | None
    raw_pdb: str
    receptor_pdb: str
    ligand_sdf: str
    ligand_pdb: str
    box_json: str
    ligand_code: str
    ligand_smiles_from_crystal: str
    ligand_smiles_reference: str
    ligand_smiles_match: bool
    ligand_formula: str
    n_protein_atoms: int
    n_waters_removed: int
    n_altloc_atoms_removed: int
    hinge: HingeCheck
    box: DockingBox


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_pdb(pdb_id: str, dest_dir: Path | None = None, force: bool = False) -> Path:
    """Download a PDB entry from RCSB, caching it under `data/raw/`."""
    target_dir = Path(dest_dir) if dest_dir is not None else RAW_DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / f"{pdb_id.upper()}.pdb"

    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest

    url = RCSB_PDB_URL_TEMPLATE.format(pdb_id=pdb_id.upper())
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    if not response.content.lstrip().startswith(b"HEADER"):
        raise ValueError(f"{url} did not return a PDB file (got {len(response.content)} bytes)")
    dest.write_bytes(response.content)
    return dest


def parse_resolution(pdb_text: str) -> float | None:
    """Read the X-ray resolution out of the REMARK 2 record, if present."""
    for line in pdb_text.splitlines():
        if line.startswith("REMARK   2 RESOLUTION"):
            match = re.search(r"([0-9]+\.[0-9]+)\s*ANGSTROM", line)
            if match:
                return float(match.group(1))
    return None


# ---------------------------------------------------------------------------
# Splitting the crystal
# ---------------------------------------------------------------------------
def _is_atom_record(line: str) -> bool:
    return line.startswith(("ATOM  ", "HETATM"))


def split_crystal(
    pdb_text: str,
    chain_id: str,
    ligand_code: str,
) -> dict[str, Any]:
    """Separate a PDB file into receptor lines, ligand lines and removal counts.

    Operates on raw PDB records rather than a parsed object model so that the
    output receptor keeps byte-identical coordinate columns - docking engines are
    sensitive to column alignment, and a round-trip through a writer can quietly
    reformat occupancy or element fields.
    """
    receptor_lines: list[str] = []
    ligand_lines: list[str] = []
    n_waters = 0
    n_altloc_dropped = 0

    for line in pdb_text.splitlines():
        if not _is_atom_record(line):
            continue

        resname = line[17:20].strip().upper()
        line_chain = line[21]
        altloc = line[16]

        if resname == "HOH":
            n_waters += 1
            continue

        if resname == ligand_code.upper():
            if line_chain == chain_id:
                ligand_lines.append(line)
            continue

        if line_chain != chain_id:
            continue

        if altloc not in ACCEPTED_ALTLOCS:
            n_altloc_dropped += 1
            continue

        if line.startswith("ATOM  "):
            receptor_lines.append(line)

    return {
        "receptor_lines": receptor_lines,
        "ligand_lines": ligand_lines,
        "n_waters_removed": n_waters,
        "n_altloc_atoms_removed": n_altloc_dropped,
    }


def write_receptor_pdb(receptor_lines: list[str], dest: Path) -> Path:
    """Write the protein-only receptor as a standalone PDB file."""
    if not receptor_lines:
        raise ValueError("Receptor has zero atoms - chain id or ligand code is probably wrong")
    dest.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(receptor_lines)
    dest.write_text(f"{body}\nTER\nEND\n", encoding="ascii")
    return dest


def ligand_coordinates(ligand_lines: list[str]) -> np.ndarray:
    """Extract an (N, 3) coordinate array from HETATM records."""
    coords = [
        (float(line[30:38]), float(line[38:46]), float(line[46:54])) for line in ligand_lines
    ]
    return np.asarray(coords, dtype=float)


# ---------------------------------------------------------------------------
# Ligand bond-order recovery
# ---------------------------------------------------------------------------
def build_ligand_molecule(ligand_lines: list[str], reference_smiles: str) -> Chem.Mol:
    """Rebuild the crystal ligand as a chemically correct RDKit molecule.

    A PDB file stores coordinates but no bond orders, so a naive parse turns
    erlotinib's aromatic rings and terminal alkyne into single bonds. The
    reference SMILES supplies the missing bond orders while the crystal supplies
    the geometry.
    """
    if not ligand_lines:
        raise ValueError("No ligand atoms found - check the HET code and chain id")

    block = "\n".join(ligand_lines) + "\nEND\n"

    mol = Chem.MolFromPDBBlock(block, sanitize=True, removeHs=False, proximityBonding=True)
    if mol is None:
        mol = Chem.MolFromPDBBlock(block, sanitize=False, removeHs=False, proximityBonding=True)
        if mol is None:
            raise ValueError("RDKit could not parse the ligand PDB block at all")
        Chem.SanitizeMol(mol, catchErrors=True)

    template = Chem.MolFromSmiles(reference_smiles)
    if template is None:
        raise ValueError(f"Reference SMILES in experiment.yaml is not parseable: {reference_smiles}")

    template_heavy = template.GetNumHeavyAtoms()
    crystal_heavy = mol.GetNumHeavyAtoms()
    if crystal_heavy != template_heavy:
        raise ValueError(
            "Crystal ligand and reference SMILES disagree on heavy-atom count "
            f"({crystal_heavy} vs {template_heavy}). The HET code may be wrong, "
            "or the crystal ligand is only partially resolved."
        )

    try:
        mol = AllChem.AssignBondOrdersFromTemplate(template, mol)
    except Exception as exc:  # noqa: BLE001 - RDKit raises bare RuntimeError here
        raise ValueError(
            "Could not transfer bond orders from the reference SMILES onto the "
            f"crystal ligand: {exc}. Proximity bonding may have produced a "
            "connectivity graph that does not match erlotinib."
        ) from exc

    Chem.SanitizeMol(mol)
    mol.SetProp("_Name", "AQ4_erlotinib_crystal_reference")
    return mol


def write_ligand_files(mol: Chem.Mol, sdf_dest: Path, pdb_dest: Path) -> tuple[Path, Path]:
    """Write the ligand to SDF and PDB through an ASCII-safe staging directory.

    RDKit's writers are C++ and are unreliable with the Turkish characters and
    spaces in this project's Windows path, so they only ever see
    `ASCII_WORK_DIR` (see CLAUDE.md section 2.2).
    """
    staging = ensure_ascii_dir("pdb_prep")
    staged_sdf = staging / "AQ4_crystal_ref.sdf"
    staged_pdb = staging / "AQ4_crystal_ref.pdb"

    writer = Chem.SDWriter(str(staged_sdf))
    try:
        writer.write(mol)
    finally:
        writer.close()
    Chem.MolToPDBFile(mol, str(staged_pdb))

    return (
        sync_from_ascii(staged_sdf, sdf_dest),
        sync_from_ascii(staged_pdb, pdb_dest),
    )


# ---------------------------------------------------------------------------
# Hinge residue verification
# ---------------------------------------------------------------------------
def parse_hinge_label(label: str) -> tuple[str, int]:
    """Split a residue label such as `MET769` into (`MET`, 769)."""
    match = _HINGE_PATTERN.match(label.strip())
    if not match:
        raise ValueError(f"Hinge residue label must look like 'MET769', got: {label!r}")
    return match.group(1).upper(), int(match.group(2))


def verify_hinge_residue(
    receptor_lines: list[str],
    ligand_coords: np.ndarray,
    chain_id: str,
    hinge_label: str,
    uniprot_label: str,
) -> HingeCheck:
    """Confirm the hinge methionine exists and sits in the ligand's pocket.

    Every later claim about "hinge hydrogen-bond retention" rests on this
    residue number being right. The crystal numbering of 1M17 (MET769) differs
    from current UniProt numbering (MET793) by the 24-residue signal peptide, so
    the number is verified against the structure rather than trusted.
    """
    expected_resname, residue_seq = parse_hinge_label(hinge_label)

    residue_coords: list[tuple[float, float, float]] = []
    observed_resname = ""
    for line in receptor_lines:
        if line[21] != chain_id:
            continue
        try:
            seq = int(line[22:26])
        except ValueError:
            continue
        if seq != residue_seq:
            continue
        observed_resname = line[17:20].strip().upper()
        residue_coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))

    if not residue_coords:
        raise ValueError(
            f"Residue {residue_seq} not found in chain {chain_id}. "
            "configs/experiment.yaml target.hinge_residue_pdb_1m17 is wrong."
        )

    distances = np.linalg.norm(
        np.asarray(residue_coords)[:, None, :] - ligand_coords[None, :, :], axis=-1
    )

    return HingeCheck(
        chain_id=chain_id,
        residue_seq=residue_seq,
        expected_resname=expected_resname,
        observed_resname=observed_resname,
        matches=(observed_resname == expected_resname),
        min_distance_to_ligand_angstrom=float(distances.min()),
        uniprot_equivalent=uniprot_label,
    )


# ---------------------------------------------------------------------------
# Docking box
# ---------------------------------------------------------------------------
def compute_docking_box(
    ligand_coords: np.ndarray,
    padding_angstrom: float,
    min_size_angstrom: float,
    derived_from: str,
) -> DockingBox:
    """Derive the search box from the crystal ligand's extent.

    Box size per axis is the ligand's own span plus `padding` on each side,
    floored at `min_size`. Deriving it this way (rather than typing in
    coordinates) is what makes the pocket definition auditable.
    """
    if ligand_coords.ndim != 2 or ligand_coords.shape[1] != 3:
        raise ValueError(f"Expected an (N, 3) coordinate array, got {ligand_coords.shape}")

    lower = ligand_coords.min(axis=0)
    upper = ligand_coords.max(axis=0)
    center = (lower + upper) / 2.0
    extent = upper - lower
    size = np.maximum(extent + 2.0 * padding_angstrom, min_size_angstrom)

    return DockingBox(
        center_x=round(float(center[0]), 3),
        center_y=round(float(center[1]), 3),
        center_z=round(float(center[2]), 3),
        size_x=round(float(size[0]), 3),
        size_y=round(float(size[1]), 3),
        size_z=round(float(size[2]), 3),
        padding_angstrom=float(padding_angstrom),
        min_size_angstrom=float(min_size_angstrom),
        derived_from=derived_from,
        ligand_extent_x=round(float(extent[0]), 3),
        ligand_extent_y=round(float(extent[1]), 3),
        ligand_extent_z=round(float(extent[2]), 3),
        n_ligand_atoms=int(ligand_coords.shape[0]),
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def prepare_target(
    config: dict[str, Any] | None = None,
    structures_dir: Path | None = None,
    force_download: bool = False,
) -> TargetPrepResult:
    """Run the full Phase 0A target preparation and write every artifact."""
    cfg = config if config is not None else load_config()
    target_cfg = cfg["target"]
    docking_cfg = cfg["docking"]

    pdb_id = str(target_cfg["pdb_id"]).upper()
    chain_id = str(target_cfg["chain_id"])
    ligand_code = str(target_cfg["reference_ligand_code"]).upper()
    reference_smiles = str(target_cfg["reference_drug_smiles"])
    hinge_label = str(target_cfg["hinge_residue_pdb_1m17"])
    uniprot_label = str(target_cfg["hinge_residue_uniprot"])
    padding = float(docking_cfg["box_padding_angstrom"])
    min_size = float(docking_cfg["box_min_size_angstrom"])

    out_dir = Path(structures_dir) if structures_dir is not None else STRUCTURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_pdb = download_pdb(pdb_id, force=force_download)
    pdb_text = raw_pdb.read_text(encoding="utf-8", errors="replace")
    resolution = parse_resolution(pdb_text)

    parts = split_crystal(pdb_text, chain_id=chain_id, ligand_code=ligand_code)
    receptor_lines: list[str] = parts["receptor_lines"]
    ligand_lines: list[str] = parts["ligand_lines"]

    receptor_pdb = write_receptor_pdb(receptor_lines, out_dir / f"{pdb_id}_receptor_clean.pdb")

    mol = build_ligand_molecule(ligand_lines, reference_smiles)
    ligand_sdf, ligand_pdb = write_ligand_files(
        mol,
        out_dir / f"{ligand_code}_crystal_ref.sdf",
        out_dir / f"{ligand_code}_crystal_ref.pdb",
    )

    crystal_smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))
    reference_canonical = Chem.MolToSmiles(Chem.MolFromSmiles(reference_smiles))

    coords = ligand_coordinates(ligand_lines)
    hinge = verify_hinge_residue(
        receptor_lines,
        coords,
        chain_id=chain_id,
        hinge_label=hinge_label,
        uniprot_label=uniprot_label,
    )
    box = compute_docking_box(
        coords,
        padding_angstrom=padding,
        min_size_angstrom=min_size,
        derived_from=f"{pdb_id} chain {chain_id} ligand {ligand_code} (crystal coordinates)",
    )

    result = TargetPrepResult(
        pdb_id=pdb_id,
        resolution_angstrom=resolution,
        raw_pdb=str(raw_pdb),
        receptor_pdb=str(receptor_pdb),
        ligand_sdf=str(ligand_sdf),
        ligand_pdb=str(ligand_pdb),
        box_json=str(out_dir / f"{pdb_id}_box.json"),
        ligand_code=ligand_code,
        ligand_smiles_from_crystal=crystal_smiles,
        ligand_smiles_reference=reference_canonical,
        ligand_smiles_match=(crystal_smiles == reference_canonical),
        ligand_formula=rdMolDescriptors.CalcMolFormula(mol),
        n_protein_atoms=len(receptor_lines),
        n_waters_removed=int(parts["n_waters_removed"]),
        n_altloc_atoms_removed=int(parts["n_altloc_atoms_removed"]),
        hinge=hinge,
        box=box,
    )

    _write_box_json(Path(result.box_json), result)
    return result


def _write_box_json(dest: Path, result: TargetPrepResult) -> Path:
    """Persist the docking box plus the provenance needed to audit it."""
    payload = {
        "center_x": result.box.center_x,
        "center_y": result.box.center_y,
        "center_z": result.box.center_z,
        "size_x": result.box.size_x,
        "size_y": result.box.size_y,
        "size_z": result.box.size_z,
        "provenance": {
            "pdb_id": result.pdb_id,
            "resolution_angstrom": result.resolution_angstrom,
            "chain_id": result.box.derived_from,
            "ligand_code": result.ligand_code,
            "n_ligand_atoms": result.box.n_ligand_atoms,
            "ligand_extent_angstrom": [
                result.box.ligand_extent_x,
                result.box.ligand_extent_y,
                result.box.ligand_extent_z,
            ],
            "padding_angstrom": result.box.padding_angstrom,
            "min_size_angstrom": result.box.min_size_angstrom,
            "size_formula": "size_i = max(ligand_extent_i + 2 * padding, min_size)",
            "ligand_smiles_from_crystal": result.ligand_smiles_from_crystal,
            "ligand_formula": result.ligand_formula,
            "hinge_residue": asdict(result.hinge),
        },
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return dest


def load_docking_box(path: Path | None = None) -> dict[str, Any]:
    """Read back `<PDB>_box.json`. Step 3's docking runner should use this."""
    cfg = load_config()
    pdb_id = str(cfg["target"]["pdb_id"]).upper()
    target = Path(path) if path is not None else STRUCTURES_DIR / f"{pdb_id}_box.json"
    if not target.exists():
        raise FileNotFoundError(
            f"Docking box not found: {target}. Run `python -m src.data.pdb_prep` first."
        )
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _report(result: TargetPrepResult) -> str:
    h = result.hinge
    b = result.box
    ok = "OK" if result.ligand_smiles_match else "MISMATCH"
    hinge_ok = "OK" if h.matches else "MISMATCH"
    return "\n".join(
        [
            f"PDB {result.pdb_id} ({result.resolution_angstrom} A)",
            f"  receptor         : {result.n_protein_atoms} atoms -> {result.receptor_pdb}",
            f"  waters removed   : {result.n_waters_removed}",
            f"  altLoc dropped   : {result.n_altloc_atoms_removed}",
            f"  ligand           : {result.ligand_code} {result.ligand_formula} "
            f"({b.n_ligand_atoms} heavy atoms)",
            f"  ligand SMILES    : [{ok}] {result.ligand_smiles_from_crystal}",
            f"  hinge residue    : [{hinge_ok}] {h.observed_resname}{h.residue_seq} "
            f"chain {h.chain_id} (UniProt {h.uniprot_equivalent}), "
            f"min distance to ligand {h.min_distance_to_ligand_angstrom:.2f} A",
            f"  docking box      : center "
            f"({b.center_x}, {b.center_y}, {b.center_z}) "
            f"size ({b.size_x}, {b.size_y}, {b.size_z})",
            f"  box json         : {result.box_json}",
        ]
    )


def main() -> int:
    result = prepare_target()
    print(_report(result))
    if not result.ligand_smiles_match:
        print("\nFAIL: extracted crystal ligand is not the configured reference drug.")
        return 1
    if not result.hinge.matches:
        print("\nFAIL: hinge residue identity does not match the configuration.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
