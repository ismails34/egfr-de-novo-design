"""Tests for Step 5 (`src/models/potency_ensemble.py`): D-MPNN ensemble, calibration, and LCB."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.potency_ensemble import (
    PotencyEnsemble,
    compute_inverse_variance_weights,
    compute_max_train_tanimoto,
    compute_sparsification_curve,
    fit_variance_scale_on_val,
    train_potency_ensemble_for_seed,
)
from src.utils.config import load_config
from src.utils.paths import RESULTS_DIR


def test_inverse_variance_weights_downweight_noisy_labels() -> None:
    stds = np.array([0.0, 0.0, 0.4, 0.8], dtype=float)
    weights = compute_inverse_variance_weights(stds, noise_floor=0.35)
    assert weights.shape == (4,)
    assert float(weights.mean()) == pytest.approx(1.0, abs=1e-5)
    assert weights[0] == pytest.approx(weights[1])
    assert weights[0] > weights[2] > weights[3]

    with pytest.raises(ValueError, match="positive"):
        compute_inverse_variance_weights(stds, noise_floor=0.0)


def test_fit_variance_scale_separates_epistemic_and_label_noise() -> None:
    rng = np.random.default_rng(42)
    n = 200
    sigma_ens = rng.uniform(0.10, 0.50, size=n)
    label_std = rng.choice([0.0, 0.3, 0.7], size=n)
    # True residuals drawn with epistemic multiplier alpha_true = 1.8
    true_var = (1.8 * sigma_ens) ** 2 + 0.35**2 + label_std**2
    mu = np.full(n, 7.0)
    y = mu + rng.normal(0.0, np.sqrt(true_var))

    alpha, nll_uncal, nll_cal = fit_variance_scale_on_val(
        y_val=y,
        mu_val=mu,
        sigma_ens_val=sigma_ens,
        pic50_std_val=label_std,
        noise_floor=0.35,
    )
    assert 1.1 < alpha < 2.8
    assert nll_cal <= nll_uncal + 1e-6


def test_sparsification_curve_drops_when_uncertainty_tracks_error() -> None:
    sigma = np.linspace(0.05, 1.0, 50)
    y_true = np.zeros(50)
    # Larger sigma -> larger deterministic error magnitude
    mu = sigma * 1.5
    curve = compute_sparsification_curve(y_true, mu, sigma)
    assert curve["20%"] < curve["60%"] < curve["100%"]


def test_compute_max_train_tanimoto_exact_and_distant() -> None:
    train = ["COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"]
    queries = [
        "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",  # identical -> 1.0
        "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",  # D-glucose -> < 0.25
    ]
    sims = compute_max_train_tanimoto(queries, train)
    assert sims[0] == pytest.approx(1.0, abs=1e-6)
    assert sims[1] < 0.25


def test_mini_ensemble_train_save_reload_and_lcb_contract(tmp_path: Path) -> None:
    cfg = copy.deepcopy(load_config())
    cfg["potency_surrogate"]["ensemble_size"] = 2
    cfg["potency_surrogate"]["ensemble_seeds"] = [101, 202]
    cfg["potency_surrogate"]["max_epochs"] = 2
    cfg["potency_surrogate"]["message_hidden_dim"] = 48
    cfg["potency_surrogate"]["ffn_hidden_dim"] = 48
    cfg["potency_surrogate"]["batch_size"] = 8

    smiles = [
        "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
        "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
        "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
        "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1",
        "C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C",
        "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1",
        "CN(C)C/C=C/C(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1O[C@H]1CCOC1",
        "CCOc1cc2ncc(C#N)c(Nc3ccc(OCc4ccccn4)c(Cl)c3)c2cc1NC(=O)/C=C/CN(C)C",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34",
        "CCN(CC)CC",
    ]
    pic50 = [7.3, 8.1, 6.2, 6.8, 8.9, 8.4, 8.7, 8.2, 4.3, 4.1, 4.5, 3.9]
    stds = [0.7, 0.2, 0.0, 0.1, 0.4, 0.2, 0.1, 0.2, 0.0, 0.0, 0.0, 0.0]
    df = pd.DataFrame({"smiles": smiles, "pic50": pic50, "pic50_std": stds})
    splits = {
        "train": df.iloc[:8].reset_index(drop=True),
        "val": df.iloc[8:10].reset_index(drop=True),
        "test": df.iloc[10:].reset_index(drop=True),
    }

    ens, rep = train_potency_ensemble_for_seed(
        split_seed=42,
        config=cfg,
        splits_override=splits,
        model_root=tmp_path,
    )
    assert rep.ensemble_size == 2
    assert rep.peak_vram_gb <= float(cfg["hardware"]["vram_ceiling_gb"])
    ens.release_gpu()

    reloaded = PotencyEnsemble.load(split_seed=42, config=cfg, model_root=tmp_path)
    batch_b0 = reloaded.predict([smiles[0], "NOT_A_SMILES", ""], beta=0.0)
    batch_b2 = reloaded.predict([smiles[0], "NOT_A_SMILES", ""], beta=2.0)

    assert batch_b0.valid_mask.tolist() == [True, False, False]
    assert batch_b0.lcb_pic50[0] == pytest.approx(batch_b0.mean_pic50[0], abs=1e-6)
    assert batch_b2.lcb_pic50[0] <= batch_b0.lcb_pic50[0]
    assert batch_b2.lcb_pic50[1] == 0.0
    assert batch_b2.lcb_pic50[2] == 0.0

    single_mu, single_mask = reloaded.predict_single_member([smiles[0], "BAD"], member_index=0)
    assert single_mask.tolist() == [True, False]
    assert single_mu[0] == pytest.approx(batch_b0.member_predictions[0, 0], abs=1e-5)
    reloaded.release_gpu()


@pytest.mark.slow
def test_real_step5_ensemble_metrics_and_ood_calibration() -> None:
    metrics_path = RESULTS_DIR / "step5_potency_ensemble_metrics.json"
    assert metrics_path.exists(), (
        "Run `uv run python -m src.models.potency_ensemble` before running slow Step 5 tests"
    )
    summary = json.loads(metrics_path.read_text(encoding="utf-8"))
    agg = summary["aggregate_across_seeds"]

    assert summary["split_seeds_evaluated"] == [42, 1337, 2026]
    assert summary["ensemble_size"] == 5
    # Ensemble variance reduction must improve over single-member D-MPNN
    assert agg["ensemble_rmse_gain_over_single"] > 0.0
    assert agg["ensemble_test_rmse_mean"] < 0.85
    assert agg["ensemble_test_r2_mean"] > 0.55
    assert agg["ensemble_test_spearman_mean"] > 0.75
    assert agg["peak_vram_gb_max"] <= 3.5

    # Core scientific claim #1: epistemic sigma expands on OOD chemical space
    assert agg["non_kinase_ood_sigma_mean"] > agg["in_domain_sigma_mean"]

    # Verify primary seed ensemble loads and scores Erlotinib + OOD glucose cleanly
    ens = PotencyEnsemble.load(split_seed=42)
    pred = ens.predict(
        [
            "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",  # Erlotinib
            "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",  # D-glucose (OOD)
        ],
        beta=1.0,
    )
    ens.release_gpu()
    assert pred.valid_mask.all()
    assert pred.mean_pic50[0] > 6.5
    assert pred.std_pic50[1] > pred.std_pic50[0]
