"""Tests for Step 2 target preparation (`src/data/pdb_prep.py`).

Split deliberately into two groups:

* Pure unit tests run offline against a hand-written mini-PDB, so the suite
  stays fast and the parsing logic is pinned independently of the network.
* The `network` / `slow` test runs the real 1M17 pipeline end to end. It is the
  one that actually guards the scientific claims: that the extracted ligand IS
  erlotinib and that the hinge residue number in `experiment.yaml` is real.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data.pdb_prep import (
    build_ligand_molecule,
    compute_docking_box,
    ligand_coordinates,
    parse_hinge_label,
    parse_resolution,
    prepare_target,
    split_crystal,
    write_receptor_pdb,
)
from src.utils.config import load_config

# A minimal synthetic crystal: 2 protein residues in chain A, 1 residue in
# chain B, one water, two ligand atoms, and one altLoc B atom that must be
# dropped. Columns follow the PDB fixed-width specification exactly.
MINI_PDB = """\
REMARK   2 RESOLUTION.    1.85 ANGSTROMS.
ATOM      1  N   MET A 769       1.000   2.000   3.000  1.00 20.00           N
ATOM      2  CA  MET A 769       1.500   2.500   3.500  1.00 20.00           C
ATOM      3  SD  MET A 769       2.000   3.000   4.000  1.00 20.00           S
ATOM      4  N   LEU A 770       5.000   5.000   5.000  1.00 20.00           N
ATOM      5  CB ALEU A 770       5.500   5.500   5.500  0.50 20.00           C
ATOM      6  CB BLEU A 770       5.600   5.600   5.600  0.50 20.00           C
ATOM      7  N   GLY B 100       9.000   9.000   9.000  1.00 20.00           N
HETATM    8  O   HOH A 500       7.000   7.000   7.000  1.00 30.00           O
HETATM    9  C1  LIG A 999       2.000   3.000   5.000  1.00 40.00           C
HETATM   10  C2  LIG A 999       4.000   7.000  11.000  1.00 40.00           C
END
"""


# ---------------------------------------------------------------------------
# Offline unit tests
# ---------------------------------------------------------------------------
def test_parse_resolution() -> None:
    assert parse_resolution(MINI_PDB) == 1.85
    assert parse_resolution("HEADER    NOTHING\nEND\n") is None


def test_parse_hinge_label() -> None:
    assert parse_hinge_label("MET769") == ("MET", 769)
    assert parse_hinge_label("met793") == ("MET", 793)
    with pytest.raises(ValueError):
        parse_hinge_label("769")
    with pytest.raises(ValueError):
        parse_hinge_label("METHIONINE769")


def test_split_crystal_removes_water_other_chains_and_altlocs() -> None:
    parts = split_crystal(MINI_PDB, chain_id="A", ligand_code="LIG")

    assert parts["n_waters_removed"] == 1
    # The altLoc 'B' copy of LEU770 CB must be dropped, the 'A' copy kept.
    assert parts["n_altloc_atoms_removed"] == 1

    receptor = parts["receptor_lines"]
    assert len(receptor) == 5  # 3x MET769 + N/CB(altLoc A) of LEU770
    assert all(line[21] == "A" for line in receptor), "chain B leaked into receptor"
    assert not any("HOH" in line for line in receptor), "water leaked into receptor"
    assert not any("LIG" in line for line in receptor), "ligand leaked into receptor"

    assert len(parts["ligand_lines"]) == 2


def test_split_crystal_wrong_ligand_code_yields_no_ligand() -> None:
    parts = split_crystal(MINI_PDB, chain_id="A", ligand_code="XXX")
    assert parts["ligand_lines"] == []


def test_write_receptor_pdb_rejects_empty(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_receptor_pdb([], tmp_path / "empty.pdb")


def test_ligand_coordinates_parses_fixed_width_columns() -> None:
    parts = split_crystal(MINI_PDB, chain_id="A", ligand_code="LIG")
    coords = ligand_coordinates(parts["ligand_lines"])
    assert coords.shape == (2, 3)
    np.testing.assert_allclose(coords[0], [2.0, 3.0, 5.0])
    np.testing.assert_allclose(coords[1], [4.0, 7.0, 11.0])


def test_compute_docking_box_centers_on_ligand_and_applies_padding() -> None:
    coords = np.array([[0.0, 0.0, 0.0], [10.0, 4.0, 2.0]])
    box = compute_docking_box(
        coords, padding_angstrom=5.0, min_size_angstrom=20.0, derived_from="unit-test"
    )

    # Center is the midpoint of the ligand's bounding box.
    assert (box.center_x, box.center_y, box.center_z) == (5.0, 2.0, 1.0)
    # x: extent 10 + 2*5 = 20 -> exactly at the floor.
    assert box.size_x == 20.0
    # y: extent 4 + 2*5 = 14 -> clamped up to the 20 A floor.
    assert box.size_y == 20.0
    assert box.size_z == 20.0
    assert box.n_ligand_atoms == 2


def test_compute_docking_box_padding_dominates_for_large_ligands() -> None:
    coords = np.array([[0.0, 0.0, 0.0], [30.0, 30.0, 30.0]])
    box = compute_docking_box(
        coords, padding_angstrom=4.0, min_size_angstrom=20.0, derived_from="unit-test"
    )
    assert box.size_x == 38.0  # 30 + 2*4, well above the floor
    assert box.ligand_extent_x == 30.0


def test_compute_docking_box_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        compute_docking_box(
            np.zeros((5, 2)), padding_angstrom=4.0, min_size_angstrom=20.0, derived_from="x"
        )


def test_build_ligand_molecule_rejects_wrong_template() -> None:
    """A template with the wrong heavy-atom count must fail loudly, not silently."""
    parts = split_crystal(MINI_PDB, chain_id="A", ligand_code="LIG")
    with pytest.raises(ValueError, match="heavy-atom count"):
        build_ligand_molecule(parts["ligand_lines"], "CCCCCCCCCC")


def test_build_ligand_molecule_rejects_empty_ligand() -> None:
    with pytest.raises(ValueError, match="No ligand atoms"):
        build_ligand_molecule([], "CC")


# ---------------------------------------------------------------------------
# End-to-end test against the real crystal structure
# ---------------------------------------------------------------------------
@pytest.mark.network
@pytest.mark.slow
def test_prepare_target_1m17_end_to_end(tmp_path: Path) -> None:
    cfg = load_config()
    result = prepare_target(config=cfg, structures_dir=tmp_path)

    # --- Structure identity ---
    assert result.pdb_id == "1M17"
    assert result.resolution_angstrom == pytest.approx(2.60, abs=0.01), (
        "Resolution disagrees with configs/experiment.yaml"
    )

    # --- THE critical assertion: the extracted 3D ligand really is erlotinib. ---
    assert result.ligand_smiles_match, (
        "Crystal ligand SMILES does not match target.reference_drug_smiles:\n"
        f"  crystal   : {result.ligand_smiles_from_crystal}\n"
        f"  reference : {result.ligand_smiles_reference}"
    )
    assert result.ligand_formula == "C22H23N3O4", (
        "Formula must match the FORMUL record of 1M17 (erlotinib)"
    )
    assert result.box.n_ligand_atoms == 29

    # --- Hinge residue: guards every later "hinge H-bond retention" metric. ---
    assert result.hinge.matches, (
        f"Expected {result.hinge.expected_resname}{result.hinge.residue_seq} but the "
        f"crystal has {result.hinge.observed_resname}{result.hinge.residue_seq}"
    )
    assert result.hinge.observed_resname == "MET"
    assert result.hinge.residue_seq == 769
    assert result.hinge.uniprot_equivalent == "MET793"
    # 1M17 shows the hinge methionine in direct contact with erlotinib; if this
    # distance grew large, the residue number would be pointing somewhere else.
    assert result.hinge.min_distance_to_ligand_angstrom < 4.0, (
        "Hinge residue is not in contact with the ligand - wrong residue number?"
    )

    # --- Receptor cleanliness ---
    receptor_text = Path(result.receptor_pdb).read_text(encoding="ascii")
    assert "HOH" not in receptor_text, "waters survived cleaning"
    assert result.ligand_code not in receptor_text, "reference ligand survived cleaning"
    assert result.n_waters_removed == 20
    assert result.n_protein_atoms > 2000
    assert all(line[21] == "A" for line in receptor_text.splitlines() if line.startswith("ATOM"))

    # --- Artifacts exist and are non-empty ---
    for path_str in (result.receptor_pdb, result.ligand_sdf, result.ligand_pdb, result.box_json):
        path = Path(path_str)
        assert path.exists() and path.stat().st_size > 0, f"missing artifact: {path}"

    # --- Box JSON is consistent with the config and carries its provenance ---
    box = json.loads(Path(result.box_json).read_text(encoding="utf-8"))
    for key in ("center_x", "center_y", "center_z", "size_x", "size_y", "size_z"):
        assert key in box, f"{key} missing from box json"
    min_size = float(cfg["docking"]["box_min_size_angstrom"])
    assert min(box["size_x"], box["size_y"], box["size_z"]) >= min_size
    assert box["provenance"]["ligand_code"] == "AQ4"
    assert box["provenance"]["hinge_residue"]["observed_resname"] == "MET"

    # The box must actually contain the crystal ligand it was derived from.
    sdf_mol_block = Path(result.ligand_sdf).read_text(encoding="utf-8")
    assert "AQ4_erlotinib_crystal_reference" in sdf_mol_block
