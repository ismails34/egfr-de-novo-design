"""Unit and integration tests for Step 9 (Phase 5) 3D physical, biological, and novelty validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem, RDConfig
from rdkit.Geometry import Point3D

from src.docking.campaign import OracleLedger
from src.utils.config import load_config
from src.utils.paths import (
    PROJECT_ROOT,
    RESULTS_DIR,
    STRUCTURES_DIR,
    ensure_ascii_rdkit_datadir,
    is_pure_ascii_no_space,
)
from src.validation import (
    compute_internal_diversity,
    compute_novelty_and_chemotypes,
    evaluate_posebusters,
    evaluate_prolif_interactions,
    generic_murcko_scaffold,
    load_pose_record,
    read_poses_from_sdf,
    summarize_validated_subset,
)


def _translate_mol(mol: Chem.Mol, dx: float, dy: float, dz: float) -> Chem.Mol:
    moved = Chem.Mol(mol)
    conf = moved.GetConformer()
    for idx in range(moved.GetNumAtoms()):
        pt = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, Point3D(pt.x + dx, pt.y + dy, pt.z + dz))
    return moved


def _stretch_atom0_mol(mol: Chem.Mol, shift_x: float = 8.0) -> Chem.Mol:
    broken = Chem.Mol(mol)
    conf = broken.GetConformer()
    pt0 = conf.GetAtomPosition(0)
    conf.SetAtomPosition(0, Point3D(pt0.x + shift_x, pt0.y, pt0.z))
    return broken


def test_ensure_ascii_rdkit_datadir_is_ascii_and_has_fdef() -> None:
    ascii_dir = ensure_ascii_rdkit_datadir()
    assert ascii_dir.exists()
    assert is_pure_ascii_no_space(ascii_dir)
    assert (ascii_dir / "BaseFeatures.fdef").exists()
    assert is_pure_ascii_no_space(RDConfig.RDDataDir)


def test_crystal_erlotinib_passes_all_posebusters_and_prolif_hinge() -> None:
    cfg = load_config()
    rec = load_pose_record(
        STRUCTURES_DIR / "AQ4_crystal_ref.sdf",
        mol_id="AQ4_crystal_ref",
        campaign="reference_crystal",
        canonical_smiles=str(cfg["target"]["reference_drug_smiles"]),
    )
    assert rec.pose_mol is not None

    pb_df = evaluate_posebusters([rec.pose_mol], max_workers=1)
    assert len(pb_df) == 1
    assert bool(pb_df.at[0, "posebusters_pass_all"]) is True
    assert bool(pb_df.at[0, "posebusters_pass_core16"]) is True
    assert pb_df.at[0, "posebusters_failed_checks"] == ""
    assert int(pb_df.at[0, "posebusters_n_total"]) >= 18

    plf_df = evaluate_prolif_interactions([rec.pose_mol], config=cfg)
    assert len(plf_df) == 1
    assert bool(plf_df.at[0, "prolif_hinge_hbond"]) is True
    assert bool(plf_df.at[0, "prolif_hinge_acceptor"]) is True
    assert float(plf_df.at[0, "prolif_ifp_tanimoto_erlotinib"]) == pytest.approx(1.0, abs=1e-6)
    assert int(plf_df.at[0, "prolif_back_pocket_contacts"]) >= 2
    assert "MET769.A:HBAcceptor" in str(plf_df.at[0, "prolif_contact_summary"])


def test_posebusters_rejects_steric_clash_and_stretched_bonds() -> None:
    from src.docking.receptor_prep import get_hinge_donor_coordinates

    cfg = load_config()
    rec = load_pose_record(
        STRUCTURES_DIR / "AQ4_crystal_ref.sdf",
        mol_id="AQ4_crystal_ref",
        campaign="reference_crystal",
        canonical_smiles=str(cfg["target"]["reference_drug_smiles"]),
    )
    assert rec.pose_mol is not None

    stretched = _stretch_atom0_mol(rec.pose_mol, shift_x=8.0)

    # Translate ligand centroid directly onto the MET769.A backbone nitrogen
    # coordinate so heavy-atom overlap (< 0.5 A) with the protein is guaranteed.
    hinge_n, _ = get_hinge_donor_coordinates(
        STRUCTURES_DIR / "1M17_receptor.pdbqt",
        chain_id=str(cfg["target"]["chain_id"]),
        hinge_label=str(cfg["target"]["hinge_residue_pdb_1m17"]),
    )
    pt0 = rec.pose_mol.GetConformer().GetAtomPosition(0)
    clashed = _translate_mol(
        rec.pose_mol,
        dx=float(hinge_n[0]) - pt0.x,
        dy=float(hinge_n[1]) - pt0.y,
        dz=float(hinge_n[2]) - pt0.z,
    )

    pb_df = evaluate_posebusters([stretched, clashed], max_workers=1)
    assert bool(pb_df.at[0, "posebusters_pass_all"]) is False
    assert bool(pb_df.at[0, "pb_bond_lengths"]) is False

    assert bool(pb_df.at[1, "posebusters_pass_all"]) is False
    assert (
        bool(pb_df.at[1, "pb_minimum_distance_to_protein"]) is False
        or bool(pb_df.at[1, "pb_volume_overlap_with_protein"]) is False
    )


def test_prolif_rejects_out_of_pocket_translated_ligand() -> None:
    cfg = load_config()
    rec = load_pose_record(
        STRUCTURES_DIR / "AQ4_crystal_ref.sdf",
        mol_id="AQ4_crystal_ref",
        campaign="reference_crystal",
        canonical_smiles=str(cfg["target"]["reference_drug_smiles"]),
    )
    assert rec.pose_mol is not None
    outside = _translate_mol(rec.pose_mol, dx=45.0, dy=45.0, dz=45.0)

    plf_df = evaluate_prolif_interactions([outside], config=cfg)
    assert bool(plf_df.at[0, "prolif_hinge_hbond"]) is False
    assert int(plf_df.at[0, "prolif_total_interactions"]) == 0
    assert float(plf_df.at[0, "prolif_ifp_tanimoto_erlotinib"]) == 0.0

    pb_df = evaluate_posebusters([outside], max_workers=1)
    assert bool(pb_df.at[0, "posebusters_pass_all"]) is False
    assert bool(pb_df.at[0, "pb_protein-ligand_maximum_distance"]) is False


def test_novelty_generic_murcko_butina_and_nitrile_audit() -> None:
    cfg = load_config()
    erlotinib = str(cfg["target"]["reference_drug_smiles"])
    # Three closely related dicyanopyrazole/pyrrole analogues that have distinct
    # exact Murcko scaffolds due to ring/linker tweaks, yet share the same motif.
    analogues = [
        "CC1(Cn2c(C#N)c(N)c(NCCCn3cncn3)c2C#N)CC1",
        "CC1(Cn2c(C#N)c(N)c(NCCCCn3cncn3)c2C#N)CC1",
        "CC1(Cn2c(C#N)c(N)c(NCCCCCn3cncn3)c2C#N)CC1",
    ]
    df = compute_novelty_and_chemotypes(
        [erlotinib, *analogues],
        train_smiles=[erlotinib],
        config=cfg,
        butina_dist_cutoff=0.40,
    )

    assert float(df.at[0, "max_train_tanimoto"]) == pytest.approx(1.0, abs=1e-4)
    assert bool(df.at[0, "is_novel"]) is False

    sub = df.iloc[1:].reset_index(drop=True)
    assert sub["is_novel"].all()
    assert (sub["nitrile_count"] == 2).all()
    # Exact Murcko sees 3 distinct scaffolds, while Butina collapses the 3 close
    # homologues into 1 chemotype cluster.
    assert sub["scaffold"].nunique() == 3
    assert sub["butina_cluster_id"].nunique() == 1
    assert generic_murcko_scaffold(analogues[0]) != ""
    assert 0.0 < compute_internal_diversity([erlotinib, analogues[0]], config=cfg) <= 1.0


def test_reward_hacking_and_subset_summary_math() -> None:
    cfg = load_config()
    syn = pd.DataFrame(
        {
            "canonical_smiles": [
                "CC1(Cn2c(C#N)c(N)c(NCCCn3cncn3)c2C#N)CC1",
                "Nc1cnc(NCCCCCn2cncn2)c(Cl)c1Cl",
            ],
            "scaffold": ["c1ncn(CCCNc2ccn(CC3CC3)c2)n1", "c1ccc(NCCCCCn2cncn2)nc1"],
            "generic_scaffold": ["C1CCC(CCCC2CCC(CC3CC3)C2)C1", "C1CCC(CCCCCC2CCCC2)CC1"],
            "posebusters_pass_all": [True, True],
            "pb_bond_lengths": [True, True],
            "pb_minimum_distance_to_protein": [True, False],
            "prolif_hinge_hbond": [True, True],
            "prolif_hinge_acceptor": [True, True],
            "prolif_hinge_donor": [False, True],
            "prolif_hinge_bidentate": [False, True],
            "geometric_hinge_mode1": [True, True],
            "geometric_hinge_any": [True, True],
            "prolif_gatekeeper_contact": [False, True],
            "prolif_back_pocket_contacts": [0, 3],
            "prolif_ifp_tanimoto_erlotinib": [0.25, 0.55],
            "is_novel": [True, True],
            "max_train_tanimoto": [0.21, 0.23],
            "pains": [False, False],
            "nitrile_count": [2, 0],
            "heavy_atoms": [24, 20],
            "mode1_cnn_affinity": [8.1, 7.8],
            "best_cnn_affinity": [8.2, 7.9],
            "mode1_vina_kcal": [-5.7, -7.4],
            "best_vina_kcal": [-5.9, -7.6],
            "pic50_mean": [9.4, 8.9],
            "pic50_lcb": [9.1, 8.4],
            "qed": [0.74, 0.77],
            "sa_score": [3.4, 2.7],
            "admet_herg_safe": [0.32, 0.45],
            "admet_dili_safe": [0.57, 0.33],
        }
    )
    summary = summarize_validated_subset(syn, config=cfg)
    assert summary["n_poses"] == 2
    assert summary["high_potency_pred_gt8_rate"] == pytest.approx(1.0)
    # Row 0 has pred_pic50=9.4 > 8.0 and Vina=-5.7 > -6.5 -> reward-hacked!
    # Row 1 has pred_pic50=8.9 > 8.0 and Vina=-7.4 <= -6.5 -> physics-consistent!
    assert summary["reward_hacking_joint_rate_mode1"] == pytest.approx(0.5)
    assert summary["reward_hacking_conditional_on_gt8_mode1"] == pytest.approx(0.5)
    assert summary["fully_validated_novel_count"] == 2
    assert summary["fully_validated_novel_and_physics_consistent_count"] == 1


@pytest.mark.slow
def test_step9_artifacts_and_closed_oracle_budget() -> None:
    cfg = load_config()
    metrics_path = RESULTS_DIR / "step9_validation_metrics.json"
    all_csv = RESULTS_DIR / "step9_validation_all_poses.csv"
    top100_csv = RESULTS_DIR / "step9_validated_top100.csv"
    top10_csv = RESULTS_DIR / "step9_validated_top10.csv"
    fig_png = RESULTS_DIR / "figures" / "step9_physical_biological_validation.png"

    assert metrics_path.exists(), "Run `uv run python -m src.validation.pose_and_interactions` first."
    assert all_csv.exists()
    assert top100_csv.exists()
    assert top10_csv.exists()
    assert fig_png.exists() and fig_png.stat().st_size > 40_000

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["oracle_budget_audit"]["new_oracle_calls_made_in_step9"] == 0
    assert metrics["oracle_budget_audit"]["ledger_billed_total"] == int(
        cfg["docking"]["total_oracle_budget"]
    )
    assert metrics["oracle_budget_audit"]["ledger_remaining"] == 0
    assert OracleLedger.load().n_billed == int(cfg["docking"]["total_oracle_budget"])

    top10 = pd.read_csv(top10_csv)
    assert len(top10) == int(cfg["validation"]["top_k_ui"])
    assert top10["posebusters_pass_all"].all()
    assert top10["prolif_hinge_hbond"].all()
    assert top10["is_novel"].all()
    assert (~top10["pains"]).all()
    assert (top10["max_train_tanimoto"] < float(cfg["validation"]["novelty_max_tanimoto"])).all()

    for _, row in top10.iterrows():
        sdf_file = PROJECT_ROOT / str(row["exported_pose_sdf"])
        assert sdf_file.exists(), f"Missing exported Top-10 pose SDF: {sdf_file}"
        poses = read_poses_from_sdf(sdf_file, fallback_smiles=str(row["canonical_smiles"]))
        assert len(poses) == 1
        assert poses[0].GetNumHeavyAtoms() >= 15

    # Protected Step 3 Vina anchor must remain untouched
    step3_json = json.loads(
        (RESULTS_DIR / "step3_redocking_validation.json").read_text(encoding="utf-8")
    )
    assert step3_json["engine_used"] == "vina"
