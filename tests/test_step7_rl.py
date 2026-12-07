"""Tests for Step 7 (`src/rl/`): REINVENT4 RL driver, Murcko memory, resume, and GNINA readback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from src.docking.gnina_runner import _recover_gnina_pose_mol
from src.rl.reinvent_driver import (
    annotate_novelty_and_scaffolds,
    load_diversity_state,
    run_reinvent_rl,
    save_diversity_state,
)
from src.rl.reinvent_env import ensure_reinvent4_ready
from src.scoring.multi_objective import DesirabilityCurve, MultiObjectiveScorer
from src.utils.config import load_config
from src.utils.paths import RESULTS_DIR, ensure_ascii_dir


class _StubPotency:
    """Fast deterministic potency stub so unit tests never load 15 GPU checkpoints."""

    def predict(self, smiles: Sequence[str], beta: float = 1.0) -> Any:
        from src.models.potency_ensemble import PotencyPredictionBatch

        n = len(smiles)
        valid = np.array(
            [Chem.MolFromSmiles(s) is not None if isinstance(s, str) and s else False for s in smiles],
            dtype=bool,
        )
        mu = np.where(valid, 7.8, 0.0)
        std = np.where(valid, 0.25, 9.99)
        lcb = np.where(valid, mu - float(beta) * std, 0.0)
        return PotencyPredictionBatch(
            mean_pic50=mu,
            std_pic50=std,
            calibrated_std_pic50=std,
            lcb_pic50=lcb,
            member_predictions=np.tile(mu[:, None], (1, 5)),
            valid_mask=valid,
            beta_used=float(beta),
        )

    def predict_single_member(
        self, smiles: Sequence[str], member_index: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        batch = self.predict(smiles, beta=0.0)
        return batch.mean_pic50, batch.valid_mask


class _StubDocking:
    desirability_curve = DesirabilityCurve(at_10pct=7.2, at_90pct=8.4)

    def predict(self, smiles: Sequence[str]) -> Any:
        from src.models.docking_surrogate import DockingPredictionBatch

        valid = np.array(
            [Chem.MolFromSmiles(s) is not None if isinstance(s, str) and s else False for s in smiles],
            dtype=bool,
        )
        mean = np.where(valid, 7.9, 0.0)
        std = np.where(valid, 0.20, 9.99)
        return DockingPredictionBatch(
            mean_score=mean,
            std_score=std,
            member_predictions=np.tile(mean[:, None], (1, 3)),
            valid_mask=valid,
        )


def test_recover_gnina_pose_mol_rescues_hypervalent_sulfoxide() -> None:
    """Regression test for Step 6 Note 4(g) (`pool_0210` sulfoxide SDF valence failure)."""
    # Exact failure mode from Step 6 (`pool_0210`): OpenBabel writes a sulfoxide
    # with a double bond to a negatively charged oxygen `S=[O-]` ("Explicit valence
    # for atom O, 2, is greater than permitted"), causing strict SDMolSupplier to
    # return `None`.
    canon = "CS(=O)c1ccccc1"
    raw_mol = Chem.MolFromSmiles("CS(=[O-])c1ccccc1", sanitize=False)
    assert raw_mol is not None
    AllChem.Compute2DCoords(raw_mol)
    raw_mol.SetProp("minimizedAffinity", "-8.120")
    raw_mol.SetProp("CNNscore", "0.8123")
    raw_mol.SetProp("CNNaffinity", "7.890")

    work = ensure_ascii_dir("test_gnina_rescue")
    bad_sdf = work / "mangled_sulfoxide.sdf"
    writer = Chem.SDWriter(str(bad_sdf))
    writer.SetKekulize(False)
    writer.write(raw_mol)
    writer.close()

    # Confirm strict supplier rejects divalent `[O-]` (`Explicit valence for atom O, 2 > 1`)
    strict = Chem.SDMolSupplier(str(bad_sdf), sanitize=True, removeHs=False)
    assert strict[0] is None

    rescued = _recover_gnina_pose_mol(bad_sdf, canonical_smiles=canon)
    assert len(rescued) == 1
    assert rescued[0].GetProp("CNNaffinity") == "7.890"
    assert Chem.MolToSmiles(rescued[0]) == Chem.MolToSmiles(Chem.MolFromSmiles(canon))


def test_murcko_diversity_memory_roundtrip_and_bucket_saturation(tmp_path: Path) -> None:
    ensure_reinvent4_ready()
    from reinvent.runmodes.RL.memories.filters.identical_murcko_scaffold import (
        IdenticalMurckoScaffold,
    )
    from reinvent.runmodes.RL.memories.penalties.step_penalty import StepPenalty

    df1 = IdenticalMurckoScaffold(
        penalty_function=StepPenalty(bucket_size=2),
        intrinsic_reward=None,
        bucket_size=2,
        minscore=0.30,
        minsimilarity=0.40,
        penalty_multiplier=None,
        rdkit_smiles_flags={},
    )

    # Three distinct benzene derivatives sharing the exact same Murcko scaffold (`c1ccccc1`)
    smis = ["Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1"]
    batch = SimpleNamespace(smilies=smis)
    scores = np.array([0.80, 0.80, 0.80], dtype=np.float32)
    mask = np.array([True, True, True])
    df1.update_score(scores, batch, mask)

    # Bucket size is 2: 1st and 2nd molecules keep score 0.80, 3rd overflows bucket -> 0.0!
    assert scores[0] == pytest.approx(0.80)
    assert scores[1] == pytest.approx(0.80)
    assert scores[2] == pytest.approx(0.0)
    assert df1.count_full_buckets() == 1

    # Persist and reload into a brand-new filter (simulating Active Learning Round 1 -> Round 2)
    mem_json = save_diversity_state(df1, tmp_path / "div_mem.json")
    df2 = IdenticalMurckoScaffold(
        penalty_function=StepPenalty(bucket_size=2),
        intrinsic_reward=None,
        bucket_size=2,
        minscore=0.30,
        minsimilarity=0.40,
        penalty_multiplier=None,
        rdkit_smiles_flags={},
    )
    load_diversity_state(df2, mem_json)
    assert df2.count_full_buckets() == 1
    assert "Cc1ccccc1" in df2.smiles_memory

    # A 4th benzene derivative in Round 2 must immediately be penalized to 0.0!
    smis_r2 = ["CCCCc1ccccc1"]
    batch_r2 = SimpleNamespace(smilies=smis_r2)
    scores_r2 = np.array([0.90], dtype=np.float32)
    df2.update_score(scores_r2, batch_r2, np.array([True]))
    assert scores_r2[0] == pytest.approx(0.0)


def test_annotate_novelty_and_scaffolds() -> None:
    train = ["COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"]
    df = pd.DataFrame(
        {
            "smiles": [
                "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",  # identical to train -> not novel
                "CC1(C)C2CCC1(C)C(=O)C2",  # camphor -> Tanimoto < 0.40 -> novel
            ],
            "score": [0.7, 0.4],
        }
    )
    annotated = annotate_novelty_and_scaffolds(df, train_smiles=train, novelty_max_tanimoto=0.40)
    assert bool(annotated.loc[0, "is_novel"]) is False
    assert bool(annotated.loc[1, "is_novel"]) is True
    assert annotated.loc[0, "scaffold"] == "c1ccc(Nc2ncnc3ccccc23)cc1"


def test_reinvent_rl_two_round_resume_and_vram_contract(tmp_path: Path) -> None:
    """Verifies the exact stateful multi-round contract Step 8 (`B4`) relies on."""
    cfg = load_config()
    stub_scorer = MultiObjectiveScorer(
        config=cfg,
        mode="B4",
        potency=_StubPotency(),
        docking_surrogate=_StubDocking(),
        admet=None,
    )
    train_subset = ["COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"]

    r1_dir = tmp_path / "round1"
    res1 = run_reinvent_rl(
        mode="B4",
        seed=42,
        max_steps=2,
        batch_size=16,
        config=cfg,
        scorer=stub_scorer,
        output_dir=r1_dir,
        train_smiles_override=train_subset,
    )
    assert res1.steps_completed == 2
    assert res1.validity_rate > 0.75
    assert res1.peak_vram_gb <= float(cfg["hardware"]["vram_ceiling_gb"])
    assert Path(res1.agent_checkpoint_path).exists()
    assert Path(res1.diversity_memory_path).exists()

    # Round 2 resumes Agent weights + Murcko diversity memory from Round 1
    r2_dir = tmp_path / "round2"
    res2 = run_reinvent_rl(
        mode="B4",
        seed=43,
        max_steps=2,
        batch_size=16,
        config=cfg,
        scorer=stub_scorer,
        output_dir=r2_dir,
        resume_from_dir=r1_dir,
        train_smiles_override=train_subset,
    )
    assert res2.steps_completed == 2
    assert res2.murcko_buckets_total >= res1.murcko_buckets_total
    required_cols = {
        "smiles",
        "scaffold",
        "score",
        "pic50_mean",
        "pic50_std",
        "pic50_lcb",
        "docking_pred",
        "docking_std",
        "max_train_tanimoto",
        "is_novel",
    }
    assert required_cols.issubset(set(res2.candidates_df.columns))


@pytest.mark.slow
def test_step7_real_smoke_metrics_b1_vs_b2_vs_b3() -> None:
    metrics_path = RESULTS_DIR / "step7_rl_smoke_metrics.json"
    assert metrics_path.exists(), (
        "Run `uv run python -m src.rl.reinvent_driver` before running slow Step 7 tests"
    )
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert data["peak_vram_gb_across_arms"] <= data["vram_ceiling_gb"]

    for arm in ("B1", "B2", "B3"):
        arm_info = data["arms"][arm]
        assert arm_info["validity_rate"] > 0.85
        assert arm_info["n_unique_valid_molecules"] >= 500
        assert arm_info["n_unique_scaffolds"] >= 150

    audit_b1 = data["unified_top50_audit"]["B1"]
    audit_b2 = data["unified_top50_audit"]["B2"]
    audit_b3 = data["unified_top50_audit"]["B3"]

    # B3 (Multi-Objective + LCB) must achieve substantially higher unified multi-objective
    # score than naive single-model B1 and lower potency epistemic uncertainty sigma(x)!
    assert audit_b3["unified_b3_score_mean"] > audit_b1["unified_b3_score_mean"]
    assert audit_b2["unified_b3_score_mean"] > audit_b1["unified_b3_score_mean"]
    assert audit_b3["pic50_epistemic_std_avg"] < audit_b1["pic50_epistemic_std_avg"]
    assert audit_b3["pains_count"] == 0
