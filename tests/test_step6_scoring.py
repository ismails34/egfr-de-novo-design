"""Step 6 tests: desirability, aggregation, oracle budget, pool selection, folds.

The tests that matter most here are not the ones checking that a function runs.
They are the ones pinning down behaviour that would otherwise fail *silently*:

* `test_vina_scores_are_negated_but_gnina_scores_are_not` - a sign error in the
  docking score would invert the entire reward and still produce plausible
  numbers everywhere downstream.
* `test_geometric_mean_refuses_to_let_potency_mask_toxicity` - the reason the
  aggregation is a product and not a sum.
* `test_fold_assignment_survives_dataset_growth` - without this, Step 8's
  round-over-round "improvement" could be leakage.
* `test_prep_failures_are_not_billed_but_engine_failures_are` - the N=1000 claim.
* `test_surrogate_predicts_in_the_units_of_its_labels` - the double-unscale
  bug: rank metrics stay healthy while RMSE is garbage, so Spearman alone
  cannot be trusted to tell you the surrogate works.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from src.data.scaffold_split import load_split
from src.docking.campaign import (
    OracleLedger,
    docking_score_column,
    select_initial_pool,
)
from src.models.docking_surrogate import assign_fold
from src.scoring.multi_objective import (
    DesirabilityCurve,
    MultiObjectiveScorer,
    compute_molecular_properties,
    mode_from_ablation,
)
from src.utils.config import load_config
from src.utils.paths import PROCESSED_DATA_DIR, RESULTS_DIR

CFG = load_config()
DATASET_PATH = PROCESSED_DATA_DIR / "egfr_scaffold_splits.csv"
requires_dataset = pytest.mark.skipif(
    not DATASET_PATH.exists(),
    reason="Curated dataset missing; run Step 4 (src.data.chembl_egfr) first.",
)


# ---------------------------------------------------------------------------
# Desirability
# ---------------------------------------------------------------------------
def test_curve_hits_its_anchors_exactly():
    curve = DesirabilityCurve(at_10pct=0.30, at_90pct=0.60)
    assert float(curve(0.30)) == pytest.approx(0.10, abs=1e-9)
    assert float(curve(0.60)) == pytest.approx(0.90, abs=1e-9)
    assert float(curve(0.45)) == pytest.approx(0.50, abs=1e-9)


def test_curve_decreases_when_anchors_are_reversed():
    """SA-Score and Vina affinity are 'lower is better'; one curve handles both."""
    sa = DesirabilityCurve(at_10pct=6.0, at_90pct=3.5)
    assert float(sa(3.5)) == pytest.approx(0.90, abs=1e-9)
    assert float(sa(6.0)) == pytest.approx(0.10, abs=1e-9)
    values = sa(np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0]))
    assert np.all(np.diff(values) < 0), "Reversed-anchor curve must be monotonically decreasing"


def test_curve_is_bounded_and_finite_at_absurd_inputs():
    curve = DesirabilityCurve(at_10pct=6.0, at_90pct=9.5)
    out = curve(np.array([-1e9, -50.0, 0.0, 50.0, 1e9]))
    assert np.all(np.isfinite(out))
    assert np.all((out >= 0.0) & (out <= 1.0))


def test_degenerate_curve_is_rejected():
    with pytest.raises(ValueError, match="must differ"):
        DesirabilityCurve(at_10pct=0.5, at_90pct=0.5)


def test_reference_drug_is_admissible_under_the_configured_qed_curve():
    """The whole reason this project uses smooth desirability.

    Erlotinib's QED is 0.4179, below the configured `qed_min_target` of 0.60.
    Treated as a hard gate that would score the approved reference drug zero,
    making a generator that rediscovered it look like a total failure.
    """
    des = CFG["multi_objective_scoring"]["desirability"]
    curve = DesirabilityCurve.from_config(des["qed"])
    props = compute_molecular_properties([CFG["target"]["reference_drug_smiles"]])
    qed = float(props.at[0, "qed"])

    assert qed < float(CFG["multi_objective_scoring"]["qed_min_target"]), (
        "This test encodes the problem it guards against; if erlotinib now passes "
        "the raw threshold, the premise changed and the config note needs revisiting."
    )
    assert float(curve(qed)) > 0.25, "Reference drug must retain meaningful QED credit"
    assert float(curve(qed)) < 0.60, "...but must not be rewarded as if it were drug-like"


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
class _StubPotency:
    """Minimal stand-in for the Step 5 ensemble, so scoring is testable offline."""

    def __init__(self, pic50: float, std: float = 0.1):
        self.pic50 = pic50
        self.std = std

    def predict(self, smiles, beta=None, use_calibrated_std=False):
        from src.models.potency_ensemble import PotencyPredictionBatch

        n = len(smiles)
        beta_val = float(beta or 0.0)
        mean = np.full(n, self.pic50)
        std = np.full(n, self.std)
        return PotencyPredictionBatch(
            mean_pic50=mean,
            std_pic50=std,
            calibrated_std_pic50=std,
            lcb_pic50=mean - beta_val * std,
            member_predictions=np.tile(mean[:, None], (1, 5)),
            valid_mask=np.ones(n, dtype=bool),
            beta_used=beta_val,
        )

    def predict_single_member(self, smiles, member_index=0):
        n = len(smiles)
        return np.full(n, self.pic50), np.ones(n, dtype=bool)


class _StubADMET:
    def __init__(self, safety: float):
        self.safety = safety

    def predict_safety(self, smiles):
        n = len(smiles)
        return pd.DataFrame(
            {
                "smiles": list(smiles),
                "admet_valid": np.ones(n, dtype=bool),
                "admet_herg_safe": np.full(n, self.safety),
                "admet_dili_safe": np.full(n, 0.9),
                "admet_safety": np.full(n, self.safety),
            }
        )


def _scorer(aggregation: str, pic50: float, safety: float) -> MultiObjectiveScorer:
    cfg = json.loads(json.dumps(CFG))  # deep copy; never mutate the shared config
    cfg["multi_objective_scoring"]["desirability"]["aggregation"] = aggregation
    return MultiObjectiveScorer(
        config=cfg,
        mode="B3",
        potency=_StubPotency(pic50),
        admet=_StubADMET(safety),
        docking_surrogate=None,
    )


def test_geometric_mean_refuses_to_let_potency_mask_toxicity():
    """The compensation property that motivates a product over a sum.

    Two molecules, identical except that one is predicted extremely potent and
    severely hERG-liable, the other moderately potent and clean. Under a
    weighted sum the toxic one can win; under the geometric mean it must not.
    """
    smi = ["CCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCC"]

    geo_toxic = _scorer("weighted_geometric", pic50=11.0, safety=0.02).score(smi)
    geo_clean = _scorer("weighted_geometric", pic50=8.0, safety=0.95).score(smi)
    assert float(geo_clean.at[0, "score"]) > float(geo_toxic.at[0, "score"]), (
        "Geometric aggregation must not let an extreme potency prediction buy its "
        "way past a severe safety liability - that is the reward hack this "
        "project exists to measure."
    )

    ari_toxic = _scorer("weighted_arithmetic", pic50=11.0, safety=0.02).score(smi)
    ari_clean = _scorer("weighted_arithmetic", pic50=8.0, safety=0.95).score(smi)
    # Documents *why* the default is geometric: the sum really is compensatory.
    assert float(ari_toxic.at[0, "score"]) > float(ari_clean.at[0, "score"])


def test_weights_renormalise_to_one_when_components_are_absent():
    scorer = MultiObjectiveScorer(
        config=CFG, mode="B1", potency=_StubPotency(8.0), admet=None, docking_surrogate=None
    )
    weights = scorer.active_weights()
    assert set(weights) == {"potency"}
    assert sum(weights.values()) == pytest.approx(1.0)

    full = MultiObjectiveScorer(
        config=CFG, mode="B3", potency=_StubPotency(8.0), admet=_StubADMET(0.9)
    )
    assert sum(full.active_weights().values()) == pytest.approx(1.0)
    assert "docking" not in full.active_weights()  # no surrogate supplied


def test_pains_gate_zeroes_the_score():
    """`pains_penalty: 1.0` means a PAINS hit is disqualifying, not a discount."""
    # Catechol: a textbook PAINS alert.
    pains_smi = "Oc1ccccc1O"
    scorer = MultiObjectiveScorer(
        config=CFG, mode="B3", potency=_StubPotency(9.0), admet=_StubADMET(0.95)
    )
    row = scorer.score([pains_smi]).iloc[0]
    assert bool(row["pains"]) is True
    assert float(row["pains_factor"]) == pytest.approx(0.0)
    assert float(row["score"]) == pytest.approx(0.0)


def test_invalid_smiles_scores_zero_rather_than_crashing():
    scorer = MultiObjectiveScorer(
        config=CFG, mode="B3", potency=_StubPotency(9.0), admet=_StubADMET(0.95)
    )
    out = scorer.score(["not_a_molecule", "", "CCO"])
    assert float(out.at[0, "score"]) == 0.0
    assert float(out.at[1, "score"]) == 0.0
    assert float(out.at[2, "score"]) > 0.0


def test_beta_actually_lowers_the_score_of_an_uncertain_molecule():
    """LCB must bite: same mu, larger sigma => lower reward."""
    smi = ["CCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCC"]
    confident = MultiObjectiveScorer(
        config=CFG, mode="B3", potency=_StubPotency(9.0, std=0.05), admet=_StubADMET(0.9)
    ).score(smi)
    uncertain = MultiObjectiveScorer(
        config=CFG, mode="B3", potency=_StubPotency(9.0, std=1.50), admet=_StubADMET(0.9)
    ).score(smi)
    assert float(uncertain.at[0, "score"]) < float(confident.at[0, "score"])


# ---------------------------------------------------------------------------
# Ablation modes
# ---------------------------------------------------------------------------
def test_modes_match_the_ablation_table_in_the_config():
    assert mode_from_ablation("B1", CFG).single_member is True
    assert mode_from_ablation("B1", CFG).beta == 0.0
    assert mode_from_ablation("B2", CFG).use_multi_objective is True
    assert mode_from_ablation("B2", CFG).beta == 0.0, "B2 is the no-uncertainty arm"
    assert mode_from_ablation("B3", CFG).beta == float(CFG["potency_surrogate"]["lcb_default_beta"])
    assert mode_from_ablation("B4", CFG).use_active_learning is True
    for arm in ("B1", "B2", "B3", "B4"):
        assert mode_from_ablation(arm, CFG, beta=2.0).beta == 2.0


def test_unknown_ablation_is_rejected():
    with pytest.raises(KeyError):
        mode_from_ablation("B99", CFG)


# ---------------------------------------------------------------------------
# Docking score orientation  (the silent-inversion guard)
# ---------------------------------------------------------------------------
def test_vina_scores_are_negated_but_gnina_scores_are_not():
    """Higher must always mean better, whichever engine produced the number.

    Vina affinity is kcal/mol (more negative = better binding); GNINA
    CNNaffinity is a pK-like quantity (larger = better). If these were ever
    mixed, or the negation dropped, every reward in the project would be
    inverted and nothing downstream would complain.
    """
    vina = pd.DataFrame(
        {
            "best_vina_affinity_kcal": [-10.5, -6.0],
            "best_cnn_affinity": [None, None],
        }
    )
    scores, kind = docking_score_column(vina, CFG)
    assert kind == "neg_vina_affinity_kcal"
    assert scores.iloc[0] > scores.iloc[1], "-10.5 kcal/mol binds better than -6.0"
    assert scores.iloc[0] == pytest.approx(10.5)

    gnina = pd.DataFrame(
        {
            "best_vina_affinity_kcal": [-10.5, -6.0],
            "best_cnn_affinity": [7.8, 5.1],
        }
    )
    scores, kind = docking_score_column(gnina, CFG)
    assert kind == "gnina_cnn_affinity"
    assert scores.iloc[0] > scores.iloc[1]
    assert scores.iloc[0] == pytest.approx(7.8), "CNNaffinity must be used as-is, not negated"


def test_empty_frame_does_not_pretend_to_have_scores():
    scores, kind = docking_score_column(pd.DataFrame(), CFG)
    assert kind == "none"
    assert len(scores) == 0


def test_a_ledger_that_mixes_engines_is_refused():
    """Vina and GNINA scores must never be pooled into one training target.

    Averaged together they still look like perfectly reasonable numbers, which
    is exactly why this has to raise rather than warn.
    """
    mixed = pd.DataFrame(
        {
            "engine": ["vina", "gnina"],
            "best_vina_affinity_kcal": [-9.0, -8.2],
            "best_cnn_affinity": [None, 6.4],
        }
    )
    with pytest.raises(ValueError, match="mixes engines"):
        docking_score_column(mixed, CFG)


def test_partially_rescored_gnina_results_are_refused():
    partial = pd.DataFrame(
        {
            "engine": ["gnina", "gnina", "gnina"],
            "best_vina_affinity_kcal": [-9.0, -8.2, -7.5],
            "best_cnn_affinity": [6.9, None, 6.1],
        }
    )
    with pytest.raises(ValueError, match="CNNaffinity"):
        docking_score_column(partial, CFG)


# ---------------------------------------------------------------------------
# Oracle budget ledger
# ---------------------------------------------------------------------------
def _ledger_with(tmp_path: Path, records: list[dict]) -> OracleLedger:
    path = tmp_path / "ledger.jsonl"
    ledger = OracleLedger.load(path)
    for rec in records:
        ledger.append(rec)
    return OracleLedger.load(path)


def test_prep_failures_are_not_billed_but_engine_failures_are(tmp_path):
    """The N=1000 claim depends on counting exactly the right events."""
    ledger = _ledger_with(
        tmp_path,
        [
            {"campaign": "init", "mol_id": "a", "success": True, "counts_against_budget": True},
            {"campaign": "init", "mol_id": "b", "success": False, "counts_against_budget": True},
            # RDKit could not embed a conformer: no engine call, no charge.
            {"campaign": "init", "mol_id": "c", "success": False, "counts_against_budget": False},
        ],
    )
    assert ledger.n_billed == 2
    assert ledger.remaining_budget(CFG) == int(CFG["docking"]["total_oracle_budget"]) - 2
    assert ledger.done_keys() == {"a", "b", "c"}, (
        "A molecule that failed preparation must still be remembered, otherwise a "
        "resume retries it forever."
    )


def test_ledger_survives_reload_and_separates_campaigns(tmp_path):
    ledger = _ledger_with(
        tmp_path,
        [
            {"campaign": "initial_pool", "mol_id": "a", "success": True, "counts_against_budget": True},
            {"campaign": "al_round_1", "mol_id": "b", "success": True, "counts_against_budget": True},
        ],
    )
    summary = ledger.summary(CFG)
    assert summary["billed_by_campaign"] == {"al_round_1": 1, "initial_pool": 1}
    assert ledger.n_billed_for("initial_pool") == 1
    assert len(ledger.to_frame("al_round_1")) == 1


def test_budget_math_matches_the_declared_schedule():
    dock = CFG["docking"]
    assert (
        int(dock["initial_pool_size"])
        + int(dock["active_learning_rounds"]) * int(dock["candidates_per_round"])
        == int(dock["total_oracle_budget"])
    ), "400 + 3*200 must equal the declared 1000-call budget"


# ---------------------------------------------------------------------------
# Fold stability (Step 8 depends on this)
# ---------------------------------------------------------------------------
def test_fold_assignment_survives_dataset_growth():
    """A molecule must never change fold as active learning adds data.

    If it could, a molecule held out in round 1 might be trained on in round 3,
    and the reported improvement would be contaminated by leakage.
    """
    ids_round1 = [f"pool_{i:04d}" for i in range(400)]
    ids_round3 = ids_round1 + [f"al_{i:04d}" for i in range(600)]

    folds1 = {m: assign_fold(m, 42, 0.7, 0.15) for m in ids_round1}
    folds3 = {m: assign_fold(m, 42, 0.7, 0.15) for m in ids_round3}
    for mol_id in ids_round1:
        assert folds1[mol_id] == folds3[mol_id]


def test_fold_proportions_are_close_to_the_configured_ratios():
    ratios = CFG["docking_surrogate"]["split_ratios"]
    ids = [f"pool_{i:05d}" for i in range(4000)]
    folds = pd.Series([assign_fold(m, 42, float(ratios["train"]), float(ratios["val"])) for m in ids])
    counts = folds.value_counts(normalize=True)
    assert counts["train"] == pytest.approx(float(ratios["train"]), abs=0.03)
    assert counts["val"] == pytest.approx(float(ratios["val"]), abs=0.03)
    assert counts["test"] == pytest.approx(float(ratios["test"]), abs=0.03)


def test_different_split_seeds_give_different_folds():
    ids = [f"pool_{i:04d}" for i in range(500)]
    a = [assign_fold(m, 42, 0.7, 0.15) for m in ids]
    b = [assign_fold(m, 1337, 0.7, 0.15) for m in ids]
    assert a != b


# ---------------------------------------------------------------------------
# Initial pool selection
# ---------------------------------------------------------------------------
@requires_dataset
def test_initial_pool_is_the_configured_size_and_has_no_duplicates():
    pool = select_initial_pool(config=CFG)
    assert len(pool) == int(CFG["docking"]["initial_pool_size"])
    assert pool["mol_id"].nunique() == len(pool)
    assert pool["smiles"].nunique() == len(pool)


@requires_dataset
def test_initial_pool_is_far_more_scaffold_diverse_than_random_sampling():
    """The reason selection is round-robin rather than `df.sample`."""
    pool = select_initial_pool(config=CFG)
    n = len(pool)
    random_draw = load_split(42)["train"].sample(n=n, random_state=42)

    pool_scaffolds = pool["scaffold"].nunique()
    random_scaffolds = random_draw["scaffold"].nunique()
    assert pool_scaffolds > random_scaffolds
    assert pool["scaffold"].value_counts().max() <= int(
        CFG["multi_objective_scoring"]["initial_pool"]["max_per_scaffold"]
    )


@requires_dataset
def test_initial_pool_spans_a_usable_potency_range():
    """A surrogate trained on uniformly potent molecules cannot rank anything."""
    pool = select_initial_pool(config=CFG)
    assert pool["pic50"].std() > 0.8
    assert pool["pic50"].max() - pool["pic50"].min() > 3.0
    assert pool["pic50"].min() >= float(
        CFG["multi_objective_scoring"]["initial_pool"]["min_potency_pic50"]
    )


@requires_dataset
def test_initial_pool_is_not_biased_toward_weak_members_of_each_series():
    """Guards the rotation in `select_initial_pool`.

    Without it the round-robin's single pass always takes `positions[0]`, the
    weakest member of every multi-molecule scaffold, and the whole pool skews low.
    """
    pool = select_initial_pool(config=CFG)
    train = load_split(42)["train"]
    eligible = train[
        train["pic50"] >= float(CFG["multi_objective_scoring"]["initial_pool"]["min_potency_pic50"])
    ]
    assert pool["pic50"].median() >= eligible["pic50"].median() - 0.25


@requires_dataset
def test_initial_pool_is_deterministic():
    assert select_initial_pool(config=CFG)["mol_id"].tolist() == (
        select_initial_pool(config=CFG)["mol_id"].tolist()
    )


# ---------------------------------------------------------------------------
# ADMET calibration
# ---------------------------------------------------------------------------
ADMET_DIR = Path(CFG["multi_objective_scoring"]["admet"]["model_dir"])
requires_admet = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / ADMET_DIR / "manifest.json").exists(),
    reason="ADMET models not trained; run `uv run python -m src.scoring.admet` (Step 6).",
)


@requires_admet
def test_admet_safety_is_a_probability_and_takes_the_worst_endpoint():
    from src.scoring.admet import ADMETPredictor

    predictor = ADMETPredictor.load(config=CFG)
    out = predictor.predict_safety(
        [CFG["target"]["reference_drug_smiles"], "CC(=O)Oc1ccccc1C(=O)O"]
    )
    per_endpoint = [c for c in out.columns if c.endswith("_safe")]
    assert len(per_endpoint) == 2
    assert out[per_endpoint].to_numpy().min() >= 0.0
    assert out[per_endpoint].to_numpy().max() <= 1.0
    # Aggregate is the minimum: being clean on one endpoint must not mask the other.
    for i in range(len(out)):
        assert out.at[i, "admet_safety"] == pytest.approx(out.loc[i, per_endpoint].min())


@requires_admet
def test_invalid_smiles_gets_no_safety_credit():
    from src.scoring.admet import ADMETPredictor

    out = ADMETPredictor.load(config=CFG).predict_safety(["not_a_molecule"])
    assert float(out.at[0, "admet_safety"]) == 0.0


@requires_admet
@requires_dataset
def test_library_calibration_restores_the_safety_term_s_discriminative_range():
    """Why the ADMET anchors are percentiles of the library, not absolute values.

    The TDC hERG set is 68.8% blockers, so the classifier's absolute
    probabilities are shifted low across real EGFR chemistry. With absolute
    anchors the safety desirability collapsed into a narrow band near zero and
    the objective stopped ranking anything.
    """
    from src.scoring.admet import ADMETPredictor
    from src.data.chembl_egfr import load_curated_dataset

    predictor = ADMETPredictor.load(config=CFG)
    assert predictor.calibration, "Training must store library-calibrated anchors"

    sample = load_curated_dataset()["smiles"].astype(str).head(1500).tolist()
    safety = predictor.predict_safety(sample)["admet_safety"].to_numpy()

    section = CFG["multi_objective_scoring"]["desirability"]["admet_safety"]
    absolute = DesirabilityCurve(
        at_10pct=float(section["at_10pct"]), at_90pct=float(section["at_90pct"])
    )
    lo, hi = predictor.desirability_anchors(CFG)
    calibrated = DesirabilityCurve(at_10pct=lo, at_90pct=hi)

    span_absolute = float(np.percentile(absolute(safety), 95) - np.percentile(absolute(safety), 5))
    span_calibrated = float(
        np.percentile(calibrated(safety), 95) - np.percentile(calibrated(safety), 5)
    )
    assert span_calibrated > 3 * span_absolute, (
        f"Calibration must widen the usable range (absolute span {span_absolute:.3f}, "
        f"calibrated span {span_calibrated:.3f})"
    )


@requires_admet
def test_scorer_picks_up_the_calibrated_anchors_from_the_predictor():
    from src.scoring.admet import ADMETPredictor

    predictor = ADMETPredictor.load(config=CFG)
    scorer = MultiObjectiveScorer(
        config=CFG, mode="B3", potency=_StubPotency(8.0), admet=predictor
    )
    lo, hi = predictor.desirability_anchors(CFG)
    assert scorer.curves["admet"].at_10pct == pytest.approx(lo)
    assert scorer.curves["admet"].at_90pct == pytest.approx(hi)


@requires_dataset
def test_initial_pool_comes_only_from_the_training_split():
    """Docking a validation or test molecule would leak the held-out set."""
    pool = select_initial_pool(config=CFG)
    train_smiles = set(load_split(42)["train"]["smiles"])
    assert set(pool["smiles"]).issubset(train_smiles)


# ---------------------------------------------------------------------------
# Surrogate units
# ---------------------------------------------------------------------------
def _synthetic_campaign_frame(n: int = 72) -> pd.DataFrame:
    """A valid, diverse, deterministic docking ledger frame for a fast fit."""
    rng = np.random.default_rng(7)
    cores = ["c1ccccc1", "c1ccncc1", "c1ccsc1", "c1cc[nH]c1", "C1CCCCC1", "C1CCNCC1"]
    rows = []
    for i in range(n):
        core = cores[i % len(cores)]
        tail = "C" * (1 + i % 5) + ("O" if i % 2 else "N")
        smi = f"{tail}{core}" if core[0] == "C" else f"{tail}-{core}"
        mol = Chem.MolFromSmiles(smi)
        if mol is None:  # pragma: no cover - guards the fixture itself
            raise AssertionError(f"fixture SMILES invalid: {smi}")
        smi = Chem.MolToSmiles(mol)
        # Labels in GNINA CNNaffinity units: a real pK-like band around ~7.7.
        score = 7.7 + 0.25 * (mol.GetNumHeavyAtoms() - 10) + float(rng.normal(0, 0.15))
        rows.append(
            {
                "mol_id": f"synth_{i:04d}",
                "smiles": smi,
                "canonical_smiles": smi,
                "best_cnn_affinity": float(score),
                "best_vina_affinity_kcal": -float(score),
                "engine": "gnina",
                "success": True,
            }
        )
    return pd.DataFrame(rows)


def test_surrogate_predicts_in_the_units_of_its_labels(monkeypatch, tmp_path):
    """Guards against the embedded `UnscaleTransform` being applied twice.

    Chemprop members carry an `UnscaleTransform` that maps network output from
    standardized units back to raw ones. If the training targets are left
    unnormalized, the transform adds the label mean a second time and every
    prediction lands near `mean * (1 + std)` instead of `mean`. Because that
    transform is monotone, Spearman and Pearson stay perfectly healthy - the
    failure is visible only in RMSE/MAE and in the predicted values themselves.
    This test therefore asserts the *location* of the predictions, not their
    correlation.
    """
    import src.models.docking_surrogate as ds

    frame = _synthetic_campaign_frame()
    monkeypatch.setattr(ds, "load_campaign_frame", lambda **kw: frame)

    cfg = json.loads(json.dumps(CFG))
    cfg["docking_surrogate"].update(
        {
            "ensemble_size": 1,
            "ensemble_seeds": [11],
            # Enough epochs that the network actually reaches the scale of its
            # targets. Under the double-unscale bug an undertrained network
            # still outputs ~0, which the transform maps to the label mean -
            # i.e. a short fit hides the very defect this test exists to catch.
            "max_epochs": 60,
            "message_hidden_dim": 64,
            "ffn_hidden_dim": 64,
            "model_dir": str(tmp_path / "surrogate"),
        }
    )

    surrogate, report = ds.train_docking_surrogate(
        split_seed=42, config=cfg, force_retrain=True, verbose=False
    )

    label_mean = float(frame["best_cnn_affinity"].mean())
    label_std = float(frame["best_cnn_affinity"].std(ddof=0))

    pred = surrogate.predict(list(frame["canonical_smiles"]))
    mean_pred = float(np.mean(pred.mean_score[pred.valid_mask]))

    # Under the double-unscale bug the offset is label_mean * label_std, which
    # for any realistic docking band is many standard deviations wide.
    assert abs(mean_pred - label_mean) < 2.0 * label_std, (
        f"predictions centred at {mean_pred:.3f} but labels at {label_mean:.3f} "
        f"(std {label_std:.3f}); the output transform is being applied twice"
    )
    # Same invariant from the report side, independent of `predict()`.
    assert report.test_mae < 2.0 * label_std
    assert report.label_mean == pytest.approx(
        float(np.mean(frame["best_cnn_affinity"])), abs=0.5
    )


# ---------------------------------------------------------------------------
# Cross-step artifact protection
# ---------------------------------------------------------------------------
STEP3_JSON = RESULTS_DIR / "step3_redocking_validation.json"
requires_step3 = pytest.mark.skipif(
    not STEP3_JSON.exists(), reason="Step 3 redocking report not present"
)


@requires_step3
def test_step3_vina_reference_is_not_overwritten_by_a_later_engine():
    """Pins Antigravity's Step 3 Vina baseline against accidental clobbering.

    `run_erlotinib_redocking()` writes to `results/step3_redocking_validation.json`
    and `data/structures/AQ4_redocked_seed*.sdf` whenever `output_json` and
    `structures_dir` are left at their defaults - `output_json=None` means
    "write the canonical Step 3 file", not "write nothing". A GNINA validation
    run with default arguments therefore silently replaces the Vina reference
    the whole project compares against. This test makes that loud: any later
    engine's numbers landing in this file fails the suite instead of quietly
    rewriting the baseline. Step 6's own GNINA run lives in
    `results/step6_gnina_redocking_validation.json`.
    """
    report = json.loads(STEP3_JSON.read_text(encoding="utf-8"))

    assert report["engine_used"] == "vina", (
        f"Step 3's reference was produced by {report['engine_used']!r}. Restore it "
        "with `git checkout -- results/step3_redocking_validation.json` and pass "
        "`output_json=` AND `structures_dir=` when re-running redocking."
    )
    top1 = [float(s["top1_rmsd_angstrom"]) for s in report["per_seed"]]
    assert top1 == pytest.approx([1.345, 1.714, 5.880], abs=1e-3)
    assert report["mean_best_rmsd_angstrom"] == pytest.approx(1.491, abs=1e-3)
