"""Step 8 tests: acquisition, budget arithmetic, ledger deduplication, folds.

The tests that earn their place here are the ones guarding the N=1000 claim and
the ones pinning behaviour that would otherwise degrade silently:

* `test_the_same_molecule_is_never_billed_twice_across_rounds` - each round
  mints fresh `mol_id`s, so an id-based check would happily pay three times for
  one molecule and then train the surrogate on duplicated labels.
* `test_exploration_bonus_is_not_swallowed_by_the_saturating_curve` - the reason
  the bonus is additive instead of a UCB inside `d_docking`.
* `test_pains_cannot_be_rescued_by_an_exploration_bonus` - a zero-reward
  molecule must not buy its way into a batch of real oracle calls.
* `test_three_full_rounds_land_exactly_on_the_budget` - 400 + 3x200 = 1000.
* `test_fixed_round0_test_set_does_not_grow_between_rounds` - without this, a
  round-over-round RMSE comparison is meaningless.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.active_learning.al_loop import (
    _apply_candidate_gates,
    _fixed_round0_test_ids,
    _mol_id,
    _scaffold_round_robin,
    compute_candidate_descriptors,
    select_acquisition_batch,
)
from src.docking.campaign import OracleLedger
from src.models.docking_surrogate import assign_fold
from src.scoring.multi_objective import DesirabilityCurve
from src.utils.config import load_config
from src.utils.paths import PROCESSED_DATA_DIR, RESULTS_DIR

CFG = load_config()
LEDGER = PROCESSED_DATA_DIR / "docking_oracle_calls.jsonl"
requires_ledger = pytest.mark.skipif(
    not LEDGER.exists(), reason="oracle ledger not present"
)

# Real EGFR-like SMILES; enough scaffold variety for the round-robin tests.
_SMILES = [
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
    "CCOc1cc2ncnc(Nc3cccc(Br)c3)c2cc1OCC",
    "CN(C)CCCNc1ncnc2cc(OC)c(OC)cc12",
    "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
    "Cc1ccc(Nc2nccc(-c3cccnc3)n2)cc1",
    "O=C(Nc1ccccc1)c1ccc(S(N)(=O)=O)cc1",
    "c1ccc2[nH]c(-c3ccncc3)nc2c1",
    "CC(C)Nc1nc(Cl)nc2[nH]cnc12",
]


# ---------------------------------------------------------------------------
# Stubs: the acquisition logic must be testable without a GPU or an oracle
# ---------------------------------------------------------------------------
class _StubScorer:
    """A `MultiObjectiveScorer` stand-in with controllable sigma and reward."""

    def __init__(self, preds, sigmas, scores, pains=None, weights=None):
        self._preds = np.asarray(preds, dtype=float)
        self._sigmas = np.asarray(sigmas, dtype=float)
        self._scores = np.asarray(scores, dtype=float)
        self._pains = (
            np.zeros(len(self._preds), dtype=bool) if pains is None else np.asarray(pains, bool)
        )
        self._weights = weights or {"potency": 0.5, "docking": 0.5}
        # Same anchors the real Step 6 calibration produced.
        self.curves = {"docking": DesirabilityCurve(at_10pct=7.443, at_90pct=8.4525)}
        self._order: list[str] = []

    def active_weights(self):
        return dict(self._weights)

    def score(self, smiles):
        smiles = list(smiles)
        self._order = smiles
        n = len(smiles)
        return pd.DataFrame(
            {
                "smiles": smiles,
                "valid": np.ones(n, dtype=bool),
                "qed": np.full(n, 0.6),
                "sa_score": np.full(n, 3.0),
                "pains": self._pains[:n],
                "heavy_atoms": np.full(n, 30),
                "docking_pred": self._preds[:n],
                "docking_std": self._sigmas[:n],
                "d_potency": np.full(n, 0.5),
                "d_docking": self.curves["docking"](self._preds[:n]),
                "pains_factor": np.where(self._pains[:n], 0.0, 1.0),
                "score": np.where(self._pains[:n], 0.0, self._scores[:n]),
            }
        )

    def aggregate_desirabilities(self, desirabilities, pains_factor=None):
        w = self.active_weights()
        total = np.zeros(len(next(iter(desirabilities.values()))), dtype=float)
        for comp, weight in w.items():
            total += weight * desirabilities[comp]
        if pains_factor is not None:
            total = total * np.asarray(pains_factor, dtype=float)
        return total


class _StubLedger:
    def __init__(self, seen=()):
        self._seen = {str(s) for s in seen}

    def canonical_smiles_seen(self, campaign=None):
        return set(self._seen)


def _cfg(**al_overrides):
    cfg = json.loads(json.dumps(CFG))
    cfg["active_learning"].update(al_overrides)
    return cfg


# ---------------------------------------------------------------------------
# Descriptors and gates
# ---------------------------------------------------------------------------
def test_descriptors_mark_invalid_smiles_instead_of_raising():
    desc = compute_candidate_descriptors(["CCO", "not_a_molecule", "c1ccccc1"])
    assert desc["valid_descriptor"].tolist() == [True, False, True]
    assert desc.loc[1, "canonical_smiles"] == ""


def test_acyclic_molecules_do_not_collapse_into_one_scaffold_bucket():
    """Murcko returns "" for an acyclic molecule; that must not merge them all.

    Without the fallback every acyclic candidate shares the key "", so the
    diversity round-robin would treat a hundred unrelated chains as one series
    and admit only `max_per_scaffold` of them.
    """
    desc = compute_candidate_descriptors(["CCO", "CCCCO", "CCN(CC)CC"])
    assert desc["scaffold"].nunique() == 3
    assert (desc["scaffold"].str.len() > 0).all()


def test_gates_reject_the_right_molecules_and_say_which():
    frame = compute_candidate_descriptors(
        ["CCO", "c1ccccc1" , "not_a_molecule", "C" * 70, _SMILES[0]]
    )
    frame["pains"] = [False, False, False, False, False]
    frame["sa_score"] = [1.0, 1.0, 1.0, 1.0, 3.0]
    kept, rejections = _apply_candidate_gates(frame, _cfg())
    assert rejections["invalid_smiles"] == 1
    assert rejections["too_small"] == 2  # ethanol and benzene
    assert rejections["too_large"] >= 1  # C70 chain
    assert set(kept["smiles"]) == {_SMILES[0]}


def test_gates_are_not_tuned_to_predict_timeouts():
    """The three Step 6 timeouts must survive the gates, by design.

    Measured on the initial pool, the molecules that timed out had heavy atoms
    45/41/39 (median 36) and SA 4.35/2.84/3.20 (median 2.96): two of three sit
    at or below the median. Any gate tight enough to exclude them would discard
    a large share of molecules that docked without trouble, so the gates
    deliberately let them through and the engine's 300 s timeout caps the cost.
    This test fails if someone later "fixes" the gates to chase timeouts.
    """
    timed_out = [
        "COc1cc2c(Nc3ccc(Cl)cc3F)ncnc2cc1OCCCN1CCN(C)CC1",  # heavy 41-ish
        _SMILES[0],
    ]
    frame = compute_candidate_descriptors(timed_out)
    frame["pains"] = False
    frame["sa_score"] = [2.84, 4.35]
    kept, _ = _apply_candidate_gates(frame, _cfg())
    assert len(kept) == len(timed_out), (
        "a molecule with below-median SA was gated out; the gates have been "
        "retuned into timeout predictors, which the Step 6 data does not support"
    )


# ---------------------------------------------------------------------------
# Acquisition
# ---------------------------------------------------------------------------
def test_in_curve_ucb_collapses_at_the_kappa_exploration_would_need():
    """Why the bonus is additive rather than a UCB inside `d_docking`.

    The failure mode is not that the logistic saturates everywhere - at
    mid-range predictions a P90 sigma does move `d_docking` by ~0.11. It is that
    there is no kappa which works:

    * small kappa - the bump is too small to reorder the batch (measured: the
      selected batch stayed >=92% identical to pure exploitation at kappa<=2);
    * large kappa - `mu + kappa*sigma` clears the 90% anchor for EVERY molecule
      carrying any uncertainty at all, so `d_docking` pins at 1.0 across the
      whole pool, the docking term stops discriminating, and ranking falls back
      to the terms uncorrelated with sigma. Measured end to end: sweeping kappa
      from 0 to 50 moved the selected batch's mean sigma only 0.082 -> 0.099
      against a pool mean of 0.092.

    This test pins the second half, which is the unambiguous one.
    """
    curve = DesirabilityCurve(at_10pct=7.443, at_90pct=8.4525)
    # A realistic spread of predictions and the pool's real sigma band.
    preds = np.array([7.60, 7.90, 8.20, 8.45, 8.80])
    sigmas = np.array([0.03, 0.09, 0.12, 0.16, 0.43])

    spreads = {
        kappa: float(
            curve(preds + kappa * sigmas).max() - curve(preds + kappa * sigmas).min()
        )
        for kappa in (0.0, 5.0, 10.0, 20.0, 50.0)
    }
    # At kappa=0 the term discriminates strongly; raising kappa monotonically
    # destroys that, and by kappa=50 every molecule in the realistic sigma band
    # is pinned at the top of the logistic.
    assert spreads[0.0] > 0.70
    ordered = [spreads[k] for k in (5.0, 10.0, 20.0, 50.0)]
    assert ordered == sorted(ordered, reverse=True), (
        f"the in-curve spread should fall monotonically with kappa: {spreads}"
    )
    assert spreads[50.0] < 0.02, (
        f"at kappa=50 the in-curve desirabilities still span {spreads[50.0]:.4f}; "
        "the collapse this design works around is gone"
    )
    assert curve(preds + 50.0 * sigmas).min() > 0.98


def test_additive_bonus_can_reorder_what_the_curve_cannot():
    """The uncertain molecule must be able to overtake the confident one."""
    smiles = [_SMILES[0], _SMILES[1]]
    # A is slightly better on reward; B is far more uncertain.
    scorer = _StubScorer(
        preds=[8.60, 8.20],
        sigmas=[0.01, 0.1649],  # pool P90 for B
        scores=[0.60, 0.55],
    )
    ranked = select_acquisition_batch(
        smiles, scorer, n_target=2, config=_cfg(kappa=0.30), ledger=_StubLedger()
    ).selected.sort_values("acq_score", ascending=False)
    assert ranked.iloc[0]["smiles"] == smiles[1], (
        "under the additive bonus a markedly more uncertain molecule with a "
        "slightly lower reward should win the oracle call"
    )


def test_exploration_bonus_is_zero_when_kappa_is_zero():
    scorer = _StubScorer(preds=[8.0, 8.0], sigmas=[0.01, 0.40], scores=[0.60, 0.55])
    acq = select_acquisition_batch(
        [_SMILES[0], _SMILES[1]], scorer, n_target=2, config=_cfg(kappa=0.0),
        ledger=_StubLedger(),
    )
    assert acq.selected["explore_bonus"].abs().max() == pytest.approx(0.0)
    ranked = acq.selected.sort_values("acq_score", ascending=False)
    assert ranked.iloc[0]["smiles"] == _SMILES[0]  # pure exploitation


def test_pains_cannot_be_rescued_by_an_exploration_bonus():
    """A zero-reward molecule must not buy a real oracle call with sigma alone."""
    scorer = _StubScorer(
        preds=[8.0, 8.0],
        sigmas=[0.01, 5.00],  # the PAINS molecule is wildly uncertain
        scores=[0.40, 0.00],
        pains=[False, True],
    )
    acq = select_acquisition_batch(
        [_SMILES[0], _SMILES[1]],
        scorer,
        n_target=1,
        config=_cfg(kappa=1.0),
        ledger=_StubLedger(),
    )
    assert len(acq.selected) == 1
    assert acq.selected.iloc[0]["smiles"] == _SMILES[0]
    assert acq.gate_rejections["pains"] == 1


def test_acquisition_refuses_to_run_without_surrogate_uncertainty():
    class _NoDocking(_StubScorer):
        def score(self, smiles):
            return super().score(smiles).drop(columns=["docking_pred", "docking_std"])

    scorer = _NoDocking(preds=[8.0], sigmas=[0.1], scores=[0.5])
    with pytest.raises(RuntimeError, match="docking surrogate columns"):
        select_acquisition_batch(
            [_SMILES[0]], scorer, n_target=1, config=_cfg(), ledger=_StubLedger()
        )


def test_sigma_reference_is_robust_to_a_single_wild_outlier():
    """`sigma_ref` is P90, not max: one broken prediction must not flatten the term."""
    n = 12
    sigmas = [0.10] * (n - 1) + [50.0]
    scorer = _StubScorer(
        preds=[8.0] * n, sigmas=sigmas, scores=list(np.linspace(0.5, 0.4, n))
    )
    acq = select_acquisition_batch(
        _SMILES[:n] if len(_SMILES) >= n else (_SMILES * 3)[:n],
        scorer,
        n_target=n,
        config=_cfg(kappa=0.30),
        ledger=_StubLedger(),
    )
    bonuses = acq.selected["explore_bonus"].to_numpy()
    # The ordinary molecules keep a non-trivial bonus instead of being crushed
    # to ~0 by a max-based normaliser.
    assert np.median(bonuses) > 0.15
    assert bonuses.max() <= 0.30 * 2.0 + 1e-9  # clipped


# ---------------------------------------------------------------------------
# Scaffold diversity
# ---------------------------------------------------------------------------
def test_round_robin_spreads_across_scaffolds_before_deepening():
    frame = pd.DataFrame(
        {
            "scaffold": ["A"] * 5 + ["B"] * 5 + ["C"] * 5,
            "acq_score": (
                [0.99, 0.98, 0.97, 0.96, 0.95]  # A dominates on raw score
                + [0.50, 0.49, 0.48, 0.47, 0.46]
                + [0.40, 0.39, 0.38, 0.37, 0.36]
            ),
        }
    )
    picked = _scaffold_round_robin(frame, n_target=6, max_per_scaffold=2)
    counts = frame.loc[picked, "scaffold"].value_counts().to_dict()
    assert counts == {"A": 2, "B": 2, "C": 2}, (
        "a high-scoring series must not consume the whole batch"
    )


def test_round_robin_widens_the_quota_rather_than_under_spending():
    """The oracle budget is fixed; a short batch would waste it."""
    frame = pd.DataFrame(
        {"scaffold": ["A"] * 6 + ["B"] * 6, "acq_score": np.linspace(1.0, 0.0, 12)}
    )
    picked = _scaffold_round_robin(frame, n_target=10, max_per_scaffold=2)
    assert len(picked) == 10


def test_round_robin_cannot_exceed_the_candidates_available():
    frame = pd.DataFrame({"scaffold": ["A", "B"], "acq_score": [0.9, 0.8]})
    picked = _scaffold_round_robin(frame, n_target=50, max_per_scaffold=2)
    assert len(picked) == 2
    assert len(set(picked)) == 2


# ---------------------------------------------------------------------------
# Budget and deduplication - the N=1000 claim
# ---------------------------------------------------------------------------
def test_the_same_molecule_is_never_billed_twice_across_rounds():
    """Round 2 must not pay again for a molecule round 1 already docked."""
    from rdkit import Chem

    round1 = Chem.MolToSmiles(Chem.MolFromSmiles(_SMILES[0]))
    scorer = _StubScorer(preds=[8.0, 8.0], sigmas=[0.1, 0.1], scores=[0.9, 0.5])
    acq = select_acquisition_batch(
        [_SMILES[0], _SMILES[1]],
        scorer,
        n_target=2,
        config=_cfg(),
        ledger=_StubLedger(seen=[round1]),
    )
    assert acq.n_already_docked == 1
    assert round1 not in set(acq.selected["canonical_smiles"])


def test_deduplication_is_structural_not_by_mol_id():
    """The same molecule written two ways must still be caught."""
    from rdkit import Chem

    # Same molecule, different but valid SMILES spellings.
    a = "C1=CC=CC=C1C(=O)NC2=CC=CC=C2"
    b = "O=C(Nc1ccccc1)c1ccccc1"
    assert Chem.MolToSmiles(Chem.MolFromSmiles(a)) == Chem.MolToSmiles(Chem.MolFromSmiles(b))

    scorer = _StubScorer(preds=[8.0, 8.0], sigmas=[0.1, 0.1], scores=[0.9, 0.9])
    acq = select_acquisition_batch(
        [a, b], scorer, n_target=2, config=_cfg(), ledger=_StubLedger()
    )
    # `select_acquisition_batch` de-duplicates its own input too.
    assert acq.selected["canonical_smiles"].nunique() == len(acq.selected)


def test_mol_ids_are_unique_per_round_and_carry_the_round_number():
    ids = [_mol_id(2, i, s) for i, s in enumerate(["CCO", "CCN", "CCC"])]
    assert len(set(ids)) == 3
    assert all(i.startswith("al2_") for i in ids)


def test_mol_id_is_stable_for_the_same_molecule():
    assert _mol_id(1, 7, "CCO") == _mol_id(1, 7, "CCO")
    assert _mol_id(1, 7, "CCO") != _mol_id(1, 7, "CCN")


def test_three_full_rounds_land_exactly_on_the_budget():
    """400 + 3x200 = 1000, the number the paper's central claim rests on."""
    dock = CFG["docking"]
    assert dock["initial_pool_size"] == 400
    assert dock["active_learning_rounds"] == 3
    assert dock["candidates_per_round"] == 200
    assert (
        dock["initial_pool_size"]
        + dock["active_learning_rounds"] * dock["candidates_per_round"]
        == dock["total_oracle_budget"]
    )


@requires_ledger
def test_initial_pool_left_exactly_the_active_learning_share():
    ledger = OracleLedger.load()
    spent_on_pool = ledger.n_billed_for("initial_pool")
    rounds = CFG["docking"]["active_learning_rounds"]
    per_round = CFG["docking"]["candidates_per_round"]
    assert spent_on_pool == CFG["docking"]["initial_pool_size"]
    assert ledger.remaining_budget(CFG) >= 0
    # Before Step 8 runs this is exactly 600; afterwards it falls to 0. Either
    # way it must never exceed the active-learning share.
    assert ledger.remaining_budget(CFG) <= rounds * per_round


@requires_ledger
def test_ledger_canonical_smiles_cover_every_billed_call():
    """A failed call was still paid for; it must block a re-purchase."""
    ledger = OracleLedger.load()
    seen = ledger.canonical_smiles_seen()
    failures = [r for r in ledger.records if not r.get("success")]
    assert len(seen) >= len(ledger.records) - len(failures)
    for rec in failures:
        if rec.get("counts_against_budget"):
            from rdkit import Chem

            mol = Chem.MolFromSmiles(str(rec.get("smiles") or ""))
            if mol is not None:
                assert Chem.MolToSmiles(mol) in seen, (
                    f"{rec['mol_id']} was billed but is not blocked from being "
                    "docked again"
                )


# ---------------------------------------------------------------------------
# Round-over-round comparability
# ---------------------------------------------------------------------------
@requires_ledger
def test_fixed_round0_test_set_does_not_grow_between_rounds():
    """The only comparison that means anything across rounds.

    Hash folds keep each molecule in its fold forever, but the test FOLD still
    grows as rounds 1-3 add molecules, so `test_rmse` is computed on a different
    set each round. The fixed set is drawn from the Step 6 campaign alone, so it
    is identical in every round.
    """
    a = _fixed_round0_test_ids(CFG, 42)
    b = _fixed_round0_test_ids(CFG, 42)
    assert a == b and len(a) > 10
    assert all(mid.startswith("pool_") for mid in a), (
        "the fixed evaluation set must contain only Step 6 initial-pool "
        "molecules, never molecules an active-learning round added"
    )


def test_active_learning_molecules_would_land_in_their_own_folds():
    """A new round's molecules must not silently join the fixed test set."""
    ratios = CFG["docking_surrogate"]["split_ratios"]
    folds = [
        assign_fold(_mol_id(1, i, f"C{'C' * (i % 7)}O"), 42, ratios["train"], ratios["val"])
        for i in range(300)
    ]
    assert set(folds) == {"train", "val", "test"}
    train_frac = folds.count("train") / len(folds)
    assert 0.6 < train_frac < 0.8


# ---------------------------------------------------------------------------
# Config contract
# ---------------------------------------------------------------------------
def test_kappa_sits_in_the_range_the_sweep_justified():
    kappa = float(CFG["active_learning"]["kappa"])
    assert 0.15 <= kappa <= 0.50, (
        "the measured sweep puts useful kappa between 0.15 (below which the "
        "batch is >=88% identical to pure exploitation) and 0.50 (above which "
        "reward falls with no sigma gain)"
    )


def test_potency_is_pessimistic_while_docking_is_optimistic():
    """The asymmetry is the design, so it is pinned.

    Potency sigma penalises (no ground truth is ever obtained); docking sigma
    rewards (GNINA provides ground truth, so uncertainty marks a worthwhile
    purchase). If both ever pointed the same way, one of the two would be wrong.
    """
    betas = CFG["ablations"].get("beta_sweep") or CFG["multi_objective_scoring"].get(
        "beta_sweep", [1.0]
    )
    assert float(CFG["active_learning"]["kappa"]) > 0.0
    assert max(float(b) for b in betas) > 0.0


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def test_figure_is_rendered_from_the_metrics_file_not_from_transcribed_numbers(
    tmp_path,
):
    """A publication figure that hardcodes its numbers can outlive the run.

    The check is behavioural rather than a source scan: render once from the
    real metrics, once from a copy whose headline number has been moved, and
    require the two PNGs to differ. A figure with the values typed in would
    produce identical bytes and fail here.
    """
    pytest.importorskip("matplotlib")
    metrics_path = RESULTS_DIR / "step8_active_learning_metrics.json"
    if not metrics_path.exists():
        pytest.skip("step 8 has not been run in this checkout")

    from src.active_learning.plot_step8 import save_step8_figure

    real_png = save_step8_figure(metrics_path=metrics_path, dest_png=tmp_path / "a.png")

    tampered = json.loads(metrics_path.read_text(encoding="utf-8"))
    for rnd in tampered["rounds"]:
        rnd["real_docking"]["mean"] = float(rnd["rl"]["top50_docking_pred_mean"])
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    fake_png = save_step8_figure(metrics_path=tampered_path, dest_png=tmp_path / "b.png")

    assert Path(real_png).read_bytes() != Path(fake_png).read_bytes(), (
        "closing the optimism gap in the metrics did not change the figure, so "
        "panel A is not actually reading from the metrics file"
    )
