"""Step 10 - the ablation matrix, its budget isolation, and its aggregation.

Every test here guards a decision that would produce a plausible-looking but
wrong table if it silently changed: which arms exist, which ledger an arm
spends from, what "Top-K" means, and what a cell with one seed is allowed to
look like next to a cell with three.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ablation import arms as arms_mod
from src.ablation import report as report_mod
from src.ablation import runner as runner_mod
from src.ablation.arms import Arm, beta_sweep_arms, enumerate_arms, matrix_arms
from src.docking.campaign import OracleLedger
from src.utils.config import load_config

CFG = load_config()
SEEDS = [int(s) for s in CFG["reproducibility"]["seeds"]]
SWEEP = [float(b) for b in CFG["potency_surrogate"]["lcb_beta_sweep"]]
DEFAULT_BETA = float(CFG["potency_surrogate"]["lcb_default_beta"])


# ---------------------------------------------------------------------------
# Arm enumeration
# ---------------------------------------------------------------------------
def test_matrix_covers_every_ablation_at_every_seed():
    matrix = matrix_arms(CFG)
    seen = {(a.ablation, a.seed) for a in matrix}
    expected = {(ab, s) for ab in CFG["ablations"] for s in SEEDS}
    assert seen == expected, "the B0-B4 x 3-seed matrix has a hole in it"


def test_arm_ids_are_unique():
    ids = [a.arm_id for a in enumerate_arms(CFG)]
    assert len(ids) == len(set(ids)), "two conditions would share a ledger and a directory"


def test_default_beta_point_is_not_run_twice():
    """B3 at its default beta IS the sweep's default point - one run, two headings.

    Enumerating it twice would spend a second Top-K docking budget to re-measure
    a number the matrix already has.
    """
    sweep = beta_sweep_arms(CFG)
    at_default = [a for a in sweep if a.beta == DEFAULT_BETA]
    assert len(at_default) == len(SEEDS)
    all_ids = [a.arm_id for a in enumerate_arms(CFG)]
    for a in at_default:
        assert all_ids.count(a.arm_id) == 1


def test_beta_is_attached_only_to_arms_whose_reward_reads_it():
    for arm in enumerate_arms(CFG):
        uses_lcb = bool(CFG["ablations"][arm.ablation].get("use_lcb", False))
        if uses_lcb:
            assert arm.beta is not None, f"{arm.arm_id} uses LCB but carries no beta"
        else:
            assert arm.beta is None, (
                f"{arm.arm_id} does not use LCB, so a beta on it would imply "
                "the reward reads a parameter it ignores"
            )


def test_beta_sweep_spans_exactly_the_configured_values():
    got = sorted({a.beta for a in beta_sweep_arms(CFG)})
    assert got == sorted(SWEEP)


def test_b4_is_not_swept_over_beta():
    """A B4 beta sweep would be one full 1000-call campaign per beta per seed."""
    b4_betas = {a.beta for a in enumerate_arms(CFG) if a.ablation == "B4"}
    assert b4_betas == {DEFAULT_BETA}


# ---------------------------------------------------------------------------
# Budget isolation
# ---------------------------------------------------------------------------
def test_every_arm_has_its_own_ledger_and_none_is_the_canonical_one():
    canonical = OracleLedger().path.resolve()
    paths = {runner_mod.arm_paths(a)["ledger"].resolve() for a in enumerate_arms(CFG)}
    assert canonical not in paths, (
        "an arm pointed at the sealed Step 8 ledger would spend from a closed budget"
    )
    assert len(paths) == len(enumerate_arms(CFG))


def test_reused_results_are_recorded_as_unbilled(tmp_path, monkeypatch):
    """Reuse must not consume budget: the oracle call already happened once."""
    monkeypatch.setattr(runner_mod, "LEDGER_DIR", tmp_path / "ledgers")
    monkeypatch.setattr(runner_mod, "ARM_DIR", tmp_path / "arms")
    arm = Arm(ablation="B1", seed=42)

    index = {
        "CCO": {
            "mol_id": "someone_else_0001",
            "campaign": "initial_pool",
            "canonical_smiles": "CCO",
            "smiles": "CCO",
            "success": True,
            "counts_against_budget": True,
            "best_cnn_affinity": 7.0,
        }
    }
    wanted = pd.DataFrame({"mol_id": ["B1_s42_top000"], "canonical_smiles": ["CCO"]})
    n = runner_mod.seed_arm_ledger_with_reuse(arm, wanted, index, verbose=False)
    assert n == 1

    ledger = OracleLedger.load(runner_mod.arm_paths(arm)["ledger"])
    assert ledger.n_billed == 0, "a reused result must not count against this arm's budget"
    rec = ledger.records[0]
    assert rec["counts_against_budget"] is False
    assert rec["mol_id"] == "B1_s42_top000", "the arm must address the molecule by its own id"
    assert rec["campaign"] == arm.arm_id
    assert "reused_from" in rec, "reuse without provenance is unauditable"


def test_reuse_does_not_duplicate_a_molecule_already_in_the_arm_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod, "LEDGER_DIR", tmp_path / "ledgers")
    monkeypatch.setattr(runner_mod, "ARM_DIR", tmp_path / "arms")
    arm = Arm(ablation="B2", seed=1337)
    index = {
        "CCO": {
            "mol_id": "x", "campaign": "c", "canonical_smiles": "CCO",
            "smiles": "CCO", "success": True, "counts_against_budget": True,
        }
    }
    wanted = pd.DataFrame({"mol_id": ["a1"], "canonical_smiles": ["CCO"]})
    assert runner_mod.seed_arm_ledger_with_reuse(arm, wanted, index, verbose=False) == 1
    assert runner_mod.seed_arm_ledger_with_reuse(arm, wanted, index, verbose=False) == 0
    assert len(OracleLedger.load(runner_mod.arm_paths(arm)["ledger"]).records) == 1


def test_docking_seed_is_the_same_for_every_arm(tmp_path, monkeypatch):
    """The oracle is a measuring instrument, not a variable under study.

    If the docking seed tracked the arm seed, GNINA's own search noise would be
    confounded with the generator change the ablation is trying to measure.
    """
    monkeypatch.setattr(runner_mod, "LEDGER_DIR", tmp_path / "ledgers")
    monkeypatch.setattr(runner_mod, "ARM_DIR", tmp_path / "arms")
    monkeypatch.setattr(runner_mod, "POSE_DIR", tmp_path / "poses")

    seen_seeds: list[int] = []

    class _Res:
        campaign = "x"
        n_requested = n_reused = n_newly_docked = n_billed = n_failed = 0
        runtime_sec = 0.0

    def _fake_campaign(*_a, seed=None, **_kw):
        seen_seeds.append(int(seed))
        return _Res()

    monkeypatch.setattr(runner_mod, "run_docking_campaign", _fake_campaign)
    monkeypatch.setattr(runner_mod, "build_reuse_index", lambda *a, **k: {})

    topk = pd.DataFrame({"mol_id": ["m0"], "canonical_smiles": ["CCO"]})
    for arm in (Arm("B1", 42), Arm("B1", 1337), Arm("B1", 2026)):
        runner_mod.stage_dock(arm, topk, CFG, verbose=False)

    primary = int(CFG["reproducibility"]["primary_seed"])
    assert seen_seeds == [primary] * 3, f"docking seed varied across arms: {seen_seeds}"


# ---------------------------------------------------------------------------
# Top-K selection
# ---------------------------------------------------------------------------
def _candidate_frame() -> pd.DataFrame:
    # Three molecules sharing one scaffold outrank one molecule of another.
    return pd.DataFrame(
        {
            "smiles": [
                "c1ccccc1Nc1ncnc2ccccc12",
                "c1ccc(C)cc1Nc1ncnc2ccccc12",
                "c1ccc(CC)cc1Nc1ncnc2ccccc12",
                "C1CCNCC1",
            ],
            "score": [0.90, 0.88, 0.86, 0.10],
        }
    )


def test_topk_imposes_no_scaffold_quota(tmp_path, monkeypatch):
    """Capping chemotypes here would hide the mode collapse Step 10 must expose."""
    monkeypatch.setattr(runner_mod, "ARM_DIR", tmp_path / "arms")
    arm = Arm("B1", 42)
    runner_mod.arm_paths(arm)["dir"].mkdir(parents=True, exist_ok=True)
    top = runner_mod.stage_select(arm, _candidate_frame(), CFG, top_k=3, verbose=False)
    assert list(top["score"]) == [0.90, 0.88, 0.86], (
        "Top-K must be pure score order; a diversity quota would transplant B4's "
        "machinery onto the arms that are supposed to lack it"
    )


def test_topk_deduplicates_structurally(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod, "ARM_DIR", tmp_path / "arms")
    arm = Arm("B2", 42)
    runner_mod.arm_paths(arm)["dir"].mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            # The same molecule written three ways: RL samples with
            # randomize_smiles, so this is the normal case, not a corner one.
            "smiles": ["C1=CC=CC=C1O", "Oc1ccccc1", "c1ccccc1O", "CCCCN"],
            "score": [0.9, 0.89, 0.88, 0.5],
        }
    )
    top = runner_mod.stage_select(arm, frame, CFG, top_k=4, verbose=False)
    assert len(top) == 2, "one molecule in three spellings must occupy one Top-K slot"
    assert top["canonical_smiles"].nunique() == 2


def test_topk_mol_ids_are_namespaced_by_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod, "ARM_DIR", tmp_path / "arms")
    arm = Arm("B3", 2026, beta=0.5)
    runner_mod.arm_paths(arm)["dir"].mkdir(parents=True, exist_ok=True)
    top = runner_mod.stage_select(arm, _candidate_frame(), CFG, top_k=2, verbose=False)
    assert all(mid.startswith(arm.arm_id) for mid in top["mol_id"]), (
        "un-namespaced ids would collide between arms sharing a pose directory"
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _payload(entries: list[dict]) -> dict:
    return {
        "step": 10,
        "top_k": 100,
        "arms": {
            e["arm_id"]: {
                "arm": {
                    "arm_id": e["arm_id"],
                    "ablation": e["ablation"],
                    "seed": e["seed"],
                    "beta": e.get("beta"),
                    "in_beta_sweep": e.get("in_beta_sweep", False),
                },
                "validation": e["validation"],
                "docking": {},
                "wall_time_sec": 1.0,
            }
            for e in entries
        },
    }


def test_three_seeds_report_mean_and_sample_std():
    payload = _payload(
        [
            {"arm_id": f"B3_s{s}_b1", "ablation": "B3", "seed": s, "beta": 1.0,
             "in_beta_sweep": True, "validation": {"n_poses": 10, "qed_mean": q}}
            for s, q in zip(SEEDS, (0.60, 0.70, 0.80))
        ]
    )
    table = report_mod.ablation_table(payload, CFG)
    row = table[table["ablation"] == "B3"].iloc[0]
    assert row["n_seeds"] == 3
    assert row["qed_mean__mean"] == pytest.approx(0.70, abs=1e-9)
    assert row["qed_mean__std"] == pytest.approx(np.std([0.6, 0.7, 0.8], ddof=1), abs=1e-9)
    assert "±" in row["QED"]


def test_a_single_seed_cell_never_shows_a_plus_minus():
    """A lone run must not be dressed up as a replicated measurement."""
    payload = _payload(
        [{"arm_id": "B4_s42_b1", "ablation": "B4", "seed": 42, "beta": 1.0,
          "validation": {"n_poses": 10, "qed_mean": 0.66}}]
    )
    row = report_mod.ablation_table(payload, CFG).iloc[0]
    assert row["n_seeds"] == 1
    assert "±" not in row["QED"]
    assert np.isnan(row["qed_mean__std"])


def test_ablation_table_excludes_non_default_beta_arms():
    """Averaging four different rewards into one B3 row would be meaningless."""
    payload = _payload(
        [
            {"arm_id": "B3_s42_b1", "ablation": "B3", "seed": 42, "beta": DEFAULT_BETA,
             "in_beta_sweep": True, "validation": {"n_poses": 10, "qed_mean": 0.80}},
            {"arm_id": "B3_s42_b0", "ablation": "B3", "seed": 42, "beta": 0.0,
             "in_beta_sweep": True, "validation": {"n_poses": 10, "qed_mean": 0.20}},
        ]
    )
    row = report_mod.ablation_table(payload, CFG).iloc[0]
    assert row["qed_mean__mean"] == pytest.approx(0.80)
    assert row["n_seeds"] == 1


def test_beta_table_keeps_each_beta_separate():
    payload = _payload(
        [
            {"arm_id": f"B3_s42_b{b:g}", "ablation": "B3", "seed": 42, "beta": b,
             "in_beta_sweep": True, "validation": {"n_poses": 10, "qed_mean": 0.1 * i}}
            for i, b in enumerate(SWEEP, start=1)
        ]
    )
    table = report_mod.beta_table(payload)
    assert len(table) == len(SWEEP)
    assert sorted(table["beta"]) == sorted(SWEEP)


def test_markdown_table_is_emitted_even_with_no_arms():
    assert "no completed arms" in report_mod.to_markdown(pd.DataFrame(), "ablation")


# ---------------------------------------------------------------------------
# B4 replicate economics
# ---------------------------------------------------------------------------
def test_b4_primary_seed_reuses_step8_instead_of_respending_the_budget(
    tmp_path, monkeypatch
):
    """Re-running Step 8 would spend a second 1000-call budget for a known answer.

    It would also be the one path in Step 10 that could write to the sealed
    canonical ledger, so the copy is load-bearing twice over.
    """
    canonical = tmp_path / "canonical.jsonl"
    canonical.write_text(
        json.dumps(
            {
                "mol_id": "pool_0000", "campaign": "initial_pool",
                "canonical_smiles": "CCO", "smiles": "CCO", "success": True,
                "counts_against_budget": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    metrics = tmp_path / "step8.json"
    metrics.write_text(
        json.dumps({"rounds": [{"round_idx": 1}], "wall_time_sec": 7405.6}),
        encoding="utf-8",
    )
    round_dir = tmp_path / "processed" / "step8_active_learning" / "seed_42" / "round_1"
    round_dir.mkdir(parents=True)
    pd.DataFrame({"smiles": ["CCO"], "canonical_smiles": ["CCO"], "score": [0.5]}).to_csv(
        round_dir / "acquisition_selected.csv", index=False
    )

    monkeypatch.setattr(runner_mod, "LEDGER_DIR", tmp_path / "ledgers")
    monkeypatch.setattr(runner_mod, "ARM_DIR", tmp_path / "arms")
    monkeypatch.setattr(runner_mod, "STEP8_METRICS", metrics)
    monkeypatch.setattr(runner_mod, "PROCESSED_DATA_DIR", tmp_path / "processed")

    class _Led:
        path = canonical

    monkeypatch.setattr(runner_mod, "OracleLedger", _Led)

    def _explode(*_a, **_kw):  # pragma: no cover - must never be reached
        raise AssertionError("B4 seed 42 re-ran active learning instead of reusing Step 8")

    monkeypatch.setitem(
        __import__("sys").modules,
        "src.active_learning.al_loop",
        type("M", (), {"run_active_learning": staticmethod(_explode)}),
    )

    arm = Arm("B4", int(CFG["reproducibility"]["primary_seed"]), beta=DEFAULT_BETA)
    pool, summary = runner_mod._b4_candidates(arm, CFG, verbose=False)
    assert summary["source"] == "step8"
    assert len(pool) == 1
    assert runner_mod.arm_paths(arm)["ledger"].exists(), "the arm must read a COPY"
    assert (
        runner_mod.arm_paths(arm)["ledger"].resolve() != canonical.resolve()
    ), "the arm must never point at the canonical ledger itself"


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def test_figure_is_rendered_from_the_metrics_file_not_transcribed_numbers(tmp_path):
    pytest.importorskip("matplotlib")
    from src.ablation.plot_step10 import render_step10_figure

    # The varied metric must be one the figure actually plots. QED is carried in
    # the tables but has no panel, so varying it would make this test vacuous.
    def _payload_with(cnn: float) -> dict:
        return _payload(
            [
                {"arm_id": f"{ab}_s{s}" + ("_b1" if ab in ("B3", "B4") else ""),
                 "ablation": ab, "seed": s,
                 "beta": DEFAULT_BETA if ab in ("B3", "B4") else None,
                 "in_beta_sweep": ab == "B3",
                 "validation": {
                     "n_poses": 100, "qed_mean": 0.66,
                     "mode1_cnn_affinity_mean": cnn, "mode1_vina_kcal_mean": -6.5,
                     "posebusters_all_pass_rate": 0.9, "prolif_met769_hbond_rate": 0.8,
                     "novelty_rate": 1.0, "reward_hacking_joint_rate_mode1": 0.5,
                     "fully_validated_novel_rate": 0.4, "sa_score_mean": 3.4,
                     "int_div_1": 0.8, "n_butina_clusters_0p4": 50,
                     "poly_nitrile_ge2_rate": 0.2,
                 }}
                for ab in ("B0", "B1", "B2", "B3", "B4")
                for s in SEEDS
            ]
        )

    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps(_payload_with(7.60)), encoding="utf-8")
    b.write_text(json.dumps(_payload_with(4.20)), encoding="utf-8")
    png_a = render_step10_figure(metrics_path=a, dest_png=tmp_path / "a.png", config=CFG)
    png_b = render_step10_figure(metrics_path=b, dest_png=tmp_path / "b.png", config=CFG)
    assert Path(png_a).read_bytes() != Path(png_b).read_bytes(), (
        "changing a metric did not change the figure, so it is not reading the file"
    )


def test_a_single_seed_bar_draws_no_error_cap():
    """A cap at zero height is a claim; one seed supports no such claim.

    `_bar` used to turn an unknown spread (NaN, because sample std needs n>1)
    into 0.0, which matplotlib renders as a flat cap sitting on the bar top.
    A reader cannot tell that apart from three seeds that agreed exactly, so
    the figure would overstate what one replicate measured. NaN makes the cap
    vanish instead, which is the honest rendering of "not yet known".
    """
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from src.ablation.plot_step10 import _bar

    fig, ax = plt.subplots()
    try:
        _bar(
            ax,
            ["three seeds", "one seed"],
            np.array([5.0, 7.0]),
            np.array([0.4, np.nan]),  # NaN == the single-seed cell
            ["#257de0", "#257de0"],
        )
        caps = [
            line
            for container in ax.containers
            if getattr(container, "errorbar", None) is not None
            for line in container.errorbar[1]
        ]
        assert caps, "the three-seed bar must still get a cap"
        for line in caps:
            ydata = np.asarray(line.get_ydata(), dtype=float)
            assert np.isfinite(ydata[0]), "the three-seed cap went missing"
            assert np.isnan(ydata[1]), "the single-seed bar was given a cap it cannot support"
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# PoseBusters validation timeout (Step 10 hardening of the Step 9 checker)
# ---------------------------------------------------------------------------
def test_posebusters_timeout_is_opt_in_so_step9_results_stay_reproducible():
    """Unset -> the untimed Step 9 code path, byte for byte.

    Step 9's sealed metrics were produced with no time cap. If arming a cap
    changed the default, those numbers would stop being reproducible from the
    same module, and a sealed result that cannot be reproduced is not sealed.
    """
    import inspect

    from src.validation.pose_and_interactions import evaluate_posebusters

    sig = inspect.signature(evaluate_posebusters)
    assert "per_chunk_timeout_sec" in sig.parameters, "the cap must be a parameter"
    assert sig.parameters["per_chunk_timeout_sec"].default is None, (
        "the cap must default to off, or Step 9 silently changes behaviour"
    )
    src = inspect.getsource(evaluate_posebusters)
    assert "if per_chunk_timeout_sec is None:" in src, (
        "the untimed path must remain a distinct branch, not a special case of the timed one"
    )


def test_an_overrunning_pose_is_sacrificed_not_passed(monkeypatch, tmp_path):
    """A pose the checker never examined must not count as physically valid.

    The cheapest way to make a stalling matrix finish is to let the timeout
    return a pass. That would inflate every PoseBusters rate in the paper with
    molecules nobody checked, so the sacrifice has to land on the failing side
    and stay visible as its own column.
    """
    import multiprocessing as mp

    from src.validation import pose_and_interactions as pai

    flushed: list[tuple] = []

    class _Hangs:
        def get(self, timeout=None):
            raise mp.TimeoutError

    class _Pool:
        def __init__(self, *a, **kw):
            pass

        def apply_async(self, *a, **kw):
            return _Hangs()

        def terminate(self):
            pass

        def join(self):
            pass

    monkeypatch.setattr(mp, "get_context", lambda _m: type("C", (), {"Pool": _Pool})())

    row_dicts: list[dict | None] = [None]
    n = pai._posebusters_chunks_with_timeout(
        [[b"x"]],
        [[0]],
        [["k0"]],
        workers=2,
        staged_rec=tmp_path / "rec.pdb",
        timeout_sec=0.01,
        row_dicts=row_dicts,
        flush=lambda k, d: flushed.append((k, d)),
    )
    assert n == 1
    assert row_dicts[0] == {"_valid_input": False, "_pb_timeout": True}
    assert flushed == [], (
        "a timeout was written to the pose cache; the cache holds measurements of a "
        "molecule, and a timeout is a statement about this machine's time budget"
    )


def test_a_timed_out_pose_is_distinguishable_from_one_that_was_examined():
    """`posebusters_pass_all` False is not enough: the reason has to survive.

    Without a dedicated column a sacrificed pose looks exactly like a pose
    PoseBusters inspected and rejected, and the two support completely
    different claims about the arm.
    """
    import pandas as pd

    from src.validation.pose_and_interactions import evaluate_posebusters

    frame = evaluate_posebusters([None])  # unparseable input, no timeout
    assert "posebusters_timeout" in frame.columns
    assert not bool(frame.loc[0, "posebusters_timeout"])
    assert not bool(frame.loc[0, "posebusters_pass_all"])
    assert isinstance(frame, pd.DataFrame)


def test_a_kill_does_not_throw_away_work_that_had_already_finished(monkeypatch, tmp_path):
    """Killing the pool must cost only the pose that hung, not its neighbours.

    All poses are submitted at once, so when one overruns the others are already
    in flight and some have finished. Carrying every later job into a fresh pool
    would re-run completed PoseBusters checks, and with several bad ligands per
    arm that re-work compounds into hours.
    """
    import multiprocessing as mp

    from src.validation import pose_and_interactions as pai

    class _Job:
        def __init__(self, value):
            self._value = value  # None == still running

        def ready(self):
            return self._value is not None

        def get(self, timeout=None):
            if self._value is None:
                raise mp.TimeoutError
            return self._value

    # pose 0 hangs, pose 1 already finished, pose 2 is still running.
    queued = [_Job(None), _Job([{"_valid_input": True, "bond_lengths": True}]), _Job(None)]
    handed_out = iter(queued)
    second_round: list = []

    class _Pool:
        def __init__(self, *a, **kw):
            pass

        def apply_async(self, _fn, args):
            try:
                return next(handed_out)
            except StopIteration:  # fresh pool for the carried pose
                job = _Job([{"_valid_input": True, "bond_lengths": True}])
                second_round.append(args)
                return job

        def terminate(self):
            pass

        def join(self):
            pass

    monkeypatch.setattr(mp, "get_context", lambda _m: type("C", (), {"Pool": _Pool})())

    row_dicts: list[dict | None] = [None, None, None]
    n = pai._posebusters_chunks_with_timeout(
        [[b"a"], [b"b"], [b"c"]],
        [[0], [1], [2]],
        [["k0"], ["k1"], ["k2"]],
        workers=2,
        staged_rec=tmp_path / "rec.pdb",
        timeout_sec=0.01,
        row_dicts=row_dicts,
        flush=lambda k, d: None,
    )
    assert n == 1, "only the hanging pose may be sacrificed"
    assert row_dicts[0] == {"_valid_input": False, "_pb_timeout": True}
    assert row_dicts[1] == {"_valid_input": True, "bond_lengths": True}
    assert row_dicts[2] == {"_valid_input": True, "bond_lengths": True}
    assert second_round == [([b"c"],)], (
        "only the unfinished pose should be resubmitted; the finished one was re-run"
    )


# ---------------------------------------------------------------------------
# Denominator honesty
# ---------------------------------------------------------------------------
def test_a_molecule_that_cannot_be_embedded_counts_against_its_arm():
    """Undockable proposals must not leave the denominator.

    Naive RL proposes strained cages RDKit cannot embed in 3D. Those never
    reach PoseBusters, so a pose-only denominator deletes an arm's worst
    proposals from its own score: one real arm read 74% physically valid when
    only 27 of its 100 proposals existed in 3D at all, a true rate of 20%.
    """
    from src.ablation.report import arms_frame

    payload = _payload(
        [
            {
                "arm_id": "B1_s42", "ablation": "B1", "seed": 42,
                "validation": {
                    "n_poses": 27, "n_topk": 100,
                    "posebusters_all_pass_rate": 0.7407,
                    "prolif_met769_hbond_rate": 0.5,
                    "fully_validated_novel_rate": 0.4,
                    "qed_mean": 0.6, "mode1_cnn_affinity_mean": 5.0,
                },
            }
        ]
    )
    row = arms_frame(payload).iloc[0]
    assert row["dockable_rate"] == 0.27
    assert row["topk_posebusters_all_pass_rate"] == pytest.approx(0.20, abs=0.005)
    assert row["topk_prolif_met769_hbond_rate"] == pytest.approx(0.135, abs=0.005)
    # The pose-only view survives too: "how good were the poses we did get"
    # is still a real question, it is just not the headline one.
    assert row["posebusters_all_pass_rate"] == pytest.approx(0.7407)


def test_topk_denominator_is_recovered_for_arms_validated_before_it_was_recorded(
    tmp_path, monkeypatch
):
    """Arms already on disk must not need re-running to be scored honestly.

    The fix landed mid-matrix. Re-docking finished arms to add one integer
    would cost real GNINA budget, so the Top-K size is read back off the arm's
    own `topk.csv` when its payload predates the field.
    """
    import src.ablation.runner as runner_mod
    from src.ablation.report import arms_frame

    arm_dir = tmp_path / "B1_s42"
    arm_dir.mkdir(parents=True)
    pd.DataFrame({"mol_id": [f"m{i}" for i in range(50)]}).to_csv(
        arm_dir / "topk.csv", index=False
    )
    monkeypatch.setattr(runner_mod, "ARM_DIR", tmp_path)

    payload = _payload(
        [
            {
                "arm_id": "B1_s42", "ablation": "B1", "seed": 42,
                "validation": {  # no n_topk: an arm from before the fix
                    "n_poses": 25,
                    "posebusters_all_pass_rate": 0.8,
                    "qed_mean": 0.6,
                },
            }
        ]
    )
    row = arms_frame(payload).iloc[0]
    assert row["n_topk"] == 50
    assert row["dockable_rate"] == 0.5
    assert row["topk_posebusters_all_pass_rate"] == pytest.approx(0.4)


def test_the_figure_reports_validity_over_proposals_not_over_survivors():
    """Panel B must read the Top-K-denominated series, not the pose-only one."""
    import inspect

    from src.ablation.plot_step10 import render_step10_figure

    src = inspect.getsource(render_step10_figure)
    panel_b = src.split("-- B:")[1].split("-- C:")[0]
    assert '"topk_posebusters_all_pass_rate"' in panel_b
    assert '"topk_prolif_met769_hbond_rate"' in panel_b
    assert '"dockable_rate"' in panel_b
    assert '"posebusters_all_pass_rate"' not in panel_b.replace(
        '"topk_posebusters_all_pass_rate"', ""
    ), "panel B fell back to the denominator that hides undockable proposals"


def test_b4_keeps_the_ids_its_ledger_is_keyed_on(tmp_path, monkeypatch):
    """Re-minting mol_ids for an already-docked pool orphans every pose.

    B0-B3 propose molecules that have never been docked, so Top-K selection
    mints their ids. B4 arrives from active learning with its poses already in
    a ledger keyed on the ids it brought. Overwriting them does not raise - it
    produces an arm with zero poses, which reads as a scientific result.
    """
    import src.ablation.runner as runner_mod

    monkeypatch.setattr(runner_mod, "ARM_DIR", tmp_path)
    arm = Arm("B4", 42, beta=DEFAULT_BETA)

    already_docked = pd.DataFrame(
        {
            "mol_id": ["step8_round2_017", "step8_round0_004"],
            "smiles": ["CCO", "CCN"],
            "canonical_smiles": ["CCO", "CCN"],
            "score": [0.9, 0.8],
        }
    )
    picked = runner_mod.stage_select(arm, already_docked, CFG, top_k=2, verbose=False)
    assert list(picked["mol_id"]) == ["step8_round2_017", "step8_round0_004"]
    assert list(picked["arm_id"]) == [arm.arm_id, arm.arm_id]
    assert list(picked.columns)[:2] == ["mol_id", "arm_id"]


def test_an_arm_without_ids_still_gets_arm_scoped_ones(tmp_path, monkeypatch):
    """The B0-B3 path must be unchanged by the B4 fix."""
    import src.ablation.runner as runner_mod

    monkeypatch.setattr(runner_mod, "ARM_DIR", tmp_path)
    arm = Arm("B1", 1337)
    fresh = pd.DataFrame(
        {"smiles": ["CCO", "CCN"], "canonical_smiles": ["CCO", "CCN"], "score": [0.9, 0.8]}
    )
    picked = runner_mod.stage_select(arm, fresh, CFG, top_k=2, verbose=False)
    assert list(picked["mol_id"]) == [f"{arm.arm_id}_top000", f"{arm.arm_id}_top001"]
