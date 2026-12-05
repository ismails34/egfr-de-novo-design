"""Tests for Step 3 receptor preparation, 3D docking wrapper, and Erlotinib redocking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Geometry import Point3D

from src.docking.gnina_runner import (
    clean_meeko_pdbqt_types,
    compute_inplace_heavy_rmsd,
    detect_docking_engine,
    dock_smiles,
    dock_smiles_batch,
    prepare_ligand_from_smiles,
    run_erlotinib_redocking,
)
from src.docking.receptor_prep import (
    get_hinge_donor_coordinates,
    prepare_receptor_structures,
)
from src.utils.config import load_config
from src.utils.paths import RESULTS_DIR, STRUCTURES_DIR, stage_to_ascii


def test_clean_meeko_pdbqt_types_normalizes_glue_atoms() -> None:
    sample = (
        "ATOM      1  C1  UNL     1       1.000   2.000   3.000  1.00  0.00    +0.010 CG0\n"
        "ATOM      2  O1  UNL     1       1.500   2.500   3.500  1.00  0.00    -0.300 OG0\n"
    )
    cleaned = clean_meeko_pdbqt_types(sample)
    lines = cleaned.splitlines()
    assert lines[0].endswith("C  ")
    assert lines[1].endswith("OA ")


def test_inplace_heavy_rmsd_does_not_superimpose() -> None:
    staged = stage_to_ascii(
        STRUCTURES_DIR / "AQ4_crystal_ref.sdf", subdir="test_rmsd", filename="aq4.sdf"
    )
    ref = Chem.SDMolSupplier(str(staged), removeHs=True)[0]
    assert ref is not None
    assert compute_inplace_heavy_rmsd(ref, ref) == pytest.approx(0.0, abs=1e-6)

    # Translate every atom by +5.0 A along X: an honest docking RMSD must report 5.0 A,
    # whereas an aligning conformer RMSD would falsely report 0.0 A.
    shifted = Chem.Mol(ref)
    conf = shifted.GetConformer()
    for idx in range(shifted.GetNumAtoms()):
        p = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, Point3D(p.x + 5.0, p.y, p.z))

    assert compute_inplace_heavy_rmsd(shifted, ref) == pytest.approx(5.0, abs=1e-4)


def test_prepare_ligand_from_smiles_strips_salts_and_exports_pdbqt(tmp_path: Path) -> None:
    cfg = load_config()
    erlotinib_hcl = cfg["target"]["reference_drug_smiles"] + ".Cl"
    out_pdbqt = tmp_path / "erlotinib.pdbqt"
    mol_3d, canon = prepare_ligand_from_smiles(
        smiles=erlotinib_hcl,
        mol_id="AQ4_HCl",
        seed=42,
        out_pdbqt=out_pdbqt,
    )
    assert out_pdbqt.exists() and out_pdbqt.stat().st_size > 500
    assert Chem.RemoveHs(mol_3d).GetNumAtoms() == 29
    assert "Cl" not in canon


def test_receptor_prep_ph74_groups_hinge_polar_donor() -> None:
    cfg = load_config()
    res = prepare_receptor_structures(cfg)
    assert Path(res.protonated_receptor_pdb).exists()
    assert Path(res.receptor_pdbqt).exists()
    assert res.n_heavy_atoms == 2497
    assert res.n_total_atoms_ph74 > 4900
    assert res.n_polar_hydrogens_pdbqt > 400
    assert res.hinge_h_to_crystal_ligand_angstrom is not None
    assert res.hinge_h_to_crystal_ligand_angstrom < 2.0

    # Verify MET769 N and polar HD appear consecutively inside the single MET 769 block
    pdbqt_lines = [
        ln
        for ln in Path(res.receptor_pdbqt).read_text(encoding="ascii").splitlines()
        if ln.startswith("ATOM  ") and ln[21] == "A" and int(ln[22:26]) == 769
    ]
    assert any(ln[12:16].strip() == "N" for ln in pdbqt_lines)
    assert any(ln.rstrip().endswith("HD") for ln in pdbqt_lines)

    n_xyz, h_xyz = get_hinge_donor_coordinates(Path(res.receptor_pdbqt), "A", "MET769")
    assert n_xyz.shape == (3,)
    assert h_xyz.shape == (3,)


def test_dock_smiles_invalid_input_returns_clean_failure() -> None:
    res = dock_smiles("THIS_IS_NOT_VALID_SMILES", mol_id="bad_mol", seed=42)
    assert not res.success
    assert res.error is not None and "ligand_prep_error" in res.error
    assert res.n_poses == 0


def test_dock_smiles_batch_enforces_oracle_budget() -> None:
    items = [(f"m{i}", "CCO") for i in range(5)]
    with pytest.raises(ValueError, match="oracle budget"):
        dock_smiles_batch(items, max_budget=3)


def test_detect_docking_engine_resolves_operational_binary() -> None:
    info = detect_docking_engine()
    assert info.engine in ("gnina", "vina")
    assert info.version


@pytest.mark.docking
@pytest.mark.slow
def test_erlotinib_redocking_1m17_passes_2a_threshold(tmp_path: Path) -> None:
    cfg = load_config()
    out_json = tmp_path / "redock_test.json"
    report = run_erlotinib_redocking(
        seeds=[42],
        config=cfg,
        output_json=out_json,
        structures_dir=tmp_path / "structures",
    )
    assert report.pdb_id == "1M17"
    assert report.ligand_code == "AQ4"
    assert report.all_seeds_passed
    seed_metric = report.per_seed[0]
    assert seed_metric.best_rmsd_angstrom < report.rmsd_threshold_angstrom
    assert seed_metric.hinge_best_rmsd_angstrom is not None
    assert seed_metric.hinge_best_rmsd_angstrom < report.rmsd_threshold_angstrom
    assert seed_metric.best_vina_affinity_kcal < -6.5

    assert out_json.exists()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["all_seeds_passed"] is True
