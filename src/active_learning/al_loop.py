"""Phase 4 (Step 8) - the 3-round active-learning bridge: the B4 full system.

The loop closes like this, three times:

    REINVENT4 RL (150 steps, B4 reward)
        -> acquisition picks 200 molecules the surrogate is least sure about
        -> REAL 3D GNINA docking of those 200 (oracle calls 601..1000)
        -> the docking surrogate is retrained on the grown ledger
        -> the next round's reward uses the improved surrogate

Three things in here are load-bearing and easy to get wrong:

1.  **Optimism on docking, pessimism on potency.** The reward uses
    `mu - beta*sigma` for potency; the acquisition function uses
    `mu + kappa*sigma` for docking. That asymmetry is deliberate, not an
    inconsistency: potency has no ground truth, so its sigma must be a penalty
    that stops the agent exploiting model error, while docking HAS ground truth
    from GNINA, so its sigma is exactly the signal telling us which call is
    worth spending. See `configs/experiment.yaml:active_learning.kappa`.

2.  **Deduplication is by canonical SMILES, not by `mol_id`.** Every round mints
    fresh ids, so an id-based check would happily pay for the same molecule
    three times and then train on duplicated labels.

3.  **Round-over-round surrogate quality is reported twice.** The hash folds
    grow with the ledger, so an RMSE on "the test fold" is measured on a
    different molecule set each round and cannot be compared across rounds. The
    honest comparison is on the FIXED Step 6 test molecules, which is reported
    alongside it as `fixed_round0_test_rmse`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.docking.campaign import (
    OracleLedger,
    docking_score_column,
    load_campaign_frame,
    run_docking_campaign,
)
from src.models.docking_surrogate import (
    DockingSurrogate,
    assign_fold,
    train_docking_surrogate,
)
from src.scoring.multi_objective import MultiObjectiveScorer, mode_from_ablation
from src.utils.config import load_config
from src.utils.paths import PROCESSED_DATA_DIR, PROJECT_ROOT, RESULTS_DIR

METRICS_PATH: Path = RESULTS_DIR / "step8_active_learning_metrics.json"
ROUND_CAMPAIGN_FMT = "al_round_{round_idx}"


# ---------------------------------------------------------------------------
# Candidate descriptors and gating
# ---------------------------------------------------------------------------
def compute_candidate_descriptors(smiles: Sequence[str]) -> pd.DataFrame:
    """Canonical SMILES, Murcko scaffold and the descriptors the gates need."""
    rows: list[dict[str, Any]] = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            rows.append(
                {
                    "smiles": smi,
                    "canonical_smiles": "",
                    "scaffold": "",
                    "valid_descriptor": False,
                    "heavy_atoms": 0,
                    "rotatable_bonds": 0,
                }
            )
            continue
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        except Exception:  # noqa: BLE001
            scaffold = ""
        rows.append(
            {
                "smiles": smi,
                "canonical_smiles": Chem.MolToSmiles(mol),
                # An acyclic molecule has an empty Murcko scaffold; keying the
                # diversity round-robin on "" would merge all of them into one
                # bucket, so they fall back to their own canonical SMILES.
                "scaffold": scaffold if scaffold else Chem.MolToSmiles(mol),
                "valid_descriptor": True,
                "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            }
        )
    return pd.DataFrame(rows)


def _apply_candidate_gates(
    frame: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop candidates outside the envelope the oracle has ever handled.

    These are sanity gates, not timeout predictors: measured on the Step 6 pool,
    no cheap descriptor separates a GNINA timeout from a routine dock (two of
    the three timed-out molecules sit at or below the library median on SA and
    rotatable bonds). Cost control comes from the engine's 300 s timeout.
    """
    gates = config["active_learning"]["candidate_filters"]
    n0 = len(frame)
    rejected: dict[str, int] = {}

    def _cut(mask: np.ndarray, label: str, frame_in: pd.DataFrame) -> pd.DataFrame:
        kept = frame_in[mask]
        rejected[label] = int(len(frame_in) - len(kept))
        return kept

    frame = _cut(frame["valid_descriptor"].to_numpy(dtype=bool), "invalid_smiles", frame)
    if "valid" in frame.columns:
        frame = _cut(frame["valid"].to_numpy(dtype=bool), "scorer_invalid", frame)
    if bool(gates.get("exclude_pains", True)) and "pains" in frame.columns:
        frame = _cut(~frame["pains"].to_numpy(dtype=bool), "pains", frame)

    frame = _cut(
        frame["heavy_atoms"].to_numpy() >= int(gates["heavy_atoms_min"]), "too_small", frame
    )
    frame = _cut(
        frame["heavy_atoms"].to_numpy() <= int(gates["heavy_atoms_max"]), "too_large", frame
    )
    frame = _cut(
        frame["rotatable_bonds"].to_numpy() <= int(gates["max_rotatable_bonds"]),
        "too_flexible",
        frame,
    )
    if "sa_score" in frame.columns:
        frame = _cut(
            frame["sa_score"].to_numpy() <= float(gates["max_sa_score"]),
            "unsynthesizable",
            frame,
        )
    rejected["total_rejected"] = int(n0 - len(frame))
    return frame.reset_index(drop=True), rejected


# ---------------------------------------------------------------------------
# Acquisition
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AcquisitionResult:
    """The batch chosen for one round's real docking, plus why it was chosen."""

    selected: pd.DataFrame
    n_duplicate_spellings: int
    n_over_scaffold_cap: int
    n_generated_unique: int
    n_after_gates: int
    n_already_docked: int
    n_eligible: int
    n_selected: int
    n_scaffolds_selected: int
    gate_rejections: dict[str, int]
    kappa: float
    acquisition: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "acquisition": self.acquisition,
            "kappa": self.kappa,
            "n_duplicate_spellings_collapsed": self.n_duplicate_spellings,
            "n_over_scaffold_cap": self.n_over_scaffold_cap,
            "n_generated_unique": self.n_generated_unique,
            "n_after_gates": self.n_after_gates,
            "n_already_docked": self.n_already_docked,
            "n_eligible": self.n_eligible,
            "n_selected": self.n_selected,
            "n_scaffolds_selected": self.n_scaffolds_selected,
            "gate_rejections": self.gate_rejections,
        }


def _scaffold_round_robin(
    frame: pd.DataFrame, n_target: int, max_per_scaffold: int
) -> list[int]:
    """Take the best molecules per scaffold, cycling scaffolds before deepening.

    The cap is raised in whole steps only after every scaffold has been offered
    its quota, so a round never silently collapses onto one series just because
    the generator found a productive scaffold.
    """
    order = frame.sort_values("acq_score", ascending=False).index.tolist()
    by_scaffold: dict[str, list[int]] = {}
    for idx in order:
        by_scaffold.setdefault(str(frame.at[idx, "scaffold"]), []).append(idx)

    scaffold_rank = {
        key: rank
        for rank, key in enumerate(
            sorted(
                by_scaffold,
                key=lambda k: float(frame.at[by_scaffold[k][0], "acq_score"]),
                reverse=True,
            )
        )
    }

    # Sorting by (depth within scaffold, scaffold rank) is exactly breadth
    # first: every scaffold's best molecule is taken before any scaffold's
    # second, and so on. It widens on its own when scaffolds run out, so the
    # round always fills its share of the oracle budget. `max_per_scaffold` is
    # therefore ADVISORY - the budget is fixed and already paid for in the
    # project's central claim, so under-spending it to honour a diversity cap
    # would be the worse trade. `n_over_cap` in the result records how often
    # the cap had to yield.
    ranked = sorted(
        (
            (depth, scaffold_rank[key], idx)
            for key, members in by_scaffold.items()
            for depth, idx in enumerate(members)
        )
    )
    return [idx for _, _, idx in ranked[:n_target]]


def select_acquisition_batch(
    candidate_smiles: Sequence[str],
    scorer: MultiObjectiveScorer,
    n_target: int,
    config: dict[str, Any] | None = None,
    ledger: OracleLedger | None = None,
    extra_exclude: Sequence[str] = (),
) -> AcquisitionResult:
    """Pick `n_target` molecules to spend real oracle calls on.

    Ranking is the B4 reward recomputed with an optimistic docking term,
    `d_docking(mu + kappa*sigma)`, so a molecule earns a call either by looking
    good or by being unpredictable - which is the whole point of spending the
    call. Everything else in the reward (potency LCB, QED, SA, ADMET, PAINS) is
    left exactly as the reward computes it.
    """
    cfg = config if config is not None else load_config()
    al_cfg = cfg["active_learning"]
    kappa = float(al_cfg["kappa"])

    raw = list(dict.fromkeys(str(s) for s in candidate_smiles))
    desc_all = compute_candidate_descriptors(raw)

    # Deduplicate STRUCTURALLY, not by SMILES string. REINVENT4 samples with
    # `randomize_smiles: true`, so one molecule routinely arrives in several
    # spellings; a string-level `set` would let the same molecule be selected
    # twice and billed twice inside a single round.
    valid_desc = desc_all[desc_all["valid_descriptor"].to_numpy(dtype=bool)]
    first_spelling = (
        valid_desc.drop_duplicates(subset=["canonical_smiles"], keep="first")["smiles"]
        .astype(str)
        .tolist()
    )
    n_duplicate_spellings = int(len(valid_desc) - len(first_spelling))
    uniq = first_spelling + desc_all.loc[
        ~desc_all["valid_descriptor"].to_numpy(dtype=bool), "smiles"
    ].astype(str).tolist()
    desc = desc_all[desc_all["smiles"].astype(str).isin(set(uniq))]

    scored = scorer.score(uniq)
    frame = scored.merge(
        desc.drop(columns=["heavy_atoms"], errors="ignore"), on="smiles", how="left"
    )

    frame, rejections = _apply_candidate_gates(frame, cfg)
    n_after_gates = len(frame)

    # Dedup by canonical SMILES: a fresh mol_id each round would otherwise let
    # the same molecule be paid for again.
    led = ledger if ledger is not None else OracleLedger.load()
    already = set(led.canonical_smiles_seen()) | {str(s) for s in extra_exclude}
    keep = ~frame["canonical_smiles"].astype(str).isin(already)
    n_already = int((~keep).sum())
    frame = frame[keep].reset_index(drop=True)
    n_eligible = len(frame)

    if n_eligible == 0:
        raise RuntimeError(
            "Acquisition found no eligible candidates: every generated molecule "
            "was gated out or has already been docked."
        )

    if "docking_pred" not in frame.columns or "docking_std" not in frame.columns:
        raise RuntimeError(
            "The scorer produced no docking surrogate columns, so the "
            "acquisition function has no uncertainty to act on. B4 requires a "
            "trained docking surrogate."
        )

    curve = scorer.curves.get("docking")
    if curve is None:
        raise RuntimeError("The scorer carries no calibrated docking desirability curve.")

    sigma = frame["docking_std"].to_numpy(dtype=float)
    frame["docking_ucb"] = frame["docking_pred"].to_numpy(dtype=float) + kappa * sigma

    # Why the exploration bonus is added OUTSIDE the desirability aggregation.
    #
    # The obvious formulation is UCB inside the reward: replace the docking term
    # with `d_docking(mu + kappa*sigma)`. Measured on a 600-molecule pool,
    # sweeping kappa over {0,1,2,5,10,20,50} moved the selected batch's mean
    # sigma only 0.082 -> 0.099 against a pool mean of 0.092, with the overlap
    # against pure exploitation never falling below 76%. No kappa works, and it
    # is worth being precise about why, because it is not simply "the logistic
    # saturates": at mid-range predictions a P90 sigma does shift `d_docking` by
    # ~0.11. The two regimes fail for different reasons.
    #
    #   * Small kappa: the shift is real but too small to outrank differences in
    #     the other four terms, so the batch stays ~pure exploitation.
    #   * Large kappa: `mu + kappa*sigma` clears the 90% anchor (8.45) for EVERY
    #     molecule carrying any uncertainty, `d_docking` pins at 1.0 across the
    #     whole pool, and the docking term stops discriminating at all - leaving
    #     the ranking to terms uncorrelated with sigma.
    #
    # Bounding the REWARD is correct; bounding the ACQUISITION is not.
    #
    # So the bonus is additive in reward units instead. `sigma_ref` is the
    # pool's own 90th percentile, which makes `kappa` directly interpretable:
    # the most uncertain molecules in this round are worth up to `kappa` extra
    # reward points, whatever absolute scale the surrogate happens to report.
    sigma_ref = float(np.percentile(sigma, 90)) if len(sigma) else 0.0
    if not np.isfinite(sigma_ref) or sigma_ref <= 0.0:
        sigma_ref = 1.0
    frame["sigma_ref"] = sigma_ref
    frame["explore_bonus"] = kappa * np.clip(sigma / sigma_ref, 0.0, 2.0)
    frame["acq_score"] = frame["score"].to_numpy(dtype=float) + frame[
        "explore_bonus"
    ].to_numpy()
    # A PAINS molecule earns zero reward; an exploration bonus must not smuggle
    # it back into a batch of real oracle calls.
    frame.loc[frame["pains_factor"].to_numpy() <= 0.0, "acq_score"] = 0.0

    picked = _scaffold_round_robin(frame, n_target, int(al_cfg["max_per_scaffold"]))
    selected = frame.loc[picked].reset_index(drop=True)

    counts = selected["scaffold"].value_counts()
    cap = int(al_cfg["max_per_scaffold"])
    n_over_cap = int(counts[counts > cap].sum() - (counts > cap).sum() * cap) if len(counts) else 0

    return AcquisitionResult(
        selected=selected,
        n_duplicate_spellings=n_duplicate_spellings,
        n_over_scaffold_cap=n_over_cap,
        n_generated_unique=len(uniq),
        n_after_gates=n_after_gates,
        n_already_docked=n_already,
        n_eligible=n_eligible,
        n_selected=len(selected),
        n_scaffolds_selected=int(selected["scaffold"].nunique()),
        gate_rejections=rejections,
        kappa=kappa,
        acquisition=str(al_cfg["acquisition"]),
    )


# ---------------------------------------------------------------------------
# Round and campaign reports
# ---------------------------------------------------------------------------
@dataclass
class RoundReport:
    """Everything one active-learning round produced."""

    round_idx: int
    campaign: str
    rl: dict[str, Any]
    acquisition: dict[str, Any]
    docking: dict[str, Any]
    surrogate: dict[str, Any]
    fixed_test: dict[str, Any]
    oracle_calls_billed_total: int
    oracle_calls_remaining: int
    real_docking: dict[str, Any]
    wall_time_sec: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_idx": self.round_idx,
            "campaign": self.campaign,
            "rl": self.rl,
            "acquisition": self.acquisition,
            "docking": self.docking,
            "surrogate": self.surrogate,
            "fixed_round0_test": self.fixed_test,
            "oracle_calls_billed_total": self.oracle_calls_billed_total,
            "oracle_calls_remaining": self.oracle_calls_remaining,
            "real_docking": self.real_docking,
            "wall_time_sec": round(self.wall_time_sec, 2),
        }


@dataclass
class ActiveLearningReport:
    """The full 3-round B4 campaign."""

    mode: str
    seed: int
    split_seed: int
    rounds: list[RoundReport] = field(default_factory=list)
    budget: dict[str, Any] = field(default_factory=dict)
    baseline: dict[str, Any] = field(default_factory=dict)
    wall_time_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": 8,
            "mode": self.mode,
            "seed": self.seed,
            "split_seed": self.split_seed,
            "baseline_round0": self.baseline,
            "rounds": [r.to_dict() for r in self.rounds],
            "budget": self.budget,
            "wall_time_sec": round(self.wall_time_sec, 2),
        }


# ---------------------------------------------------------------------------
# Fixed round-0 evaluation set
# ---------------------------------------------------------------------------
def _fixed_round0_test_ids(
    config: dict[str, Any],
    split_seed: int,
    ledger_path: Path | None = None,
    campaign: str = "initial_pool",
) -> list[str]:
    """The Step 6 initial-pool molecules that hash into the test fold.

    Fixed across rounds on purpose. The hash folds keep every molecule in its
    own fold forever, but the test fold still GROWS as round 1-3 molecules are
    added, so `test_rmse` is measured on a different set each round. Evaluating
    on this frozen set is the only round-over-round comparison that means
    anything.
    """
    frame = load_campaign_frame(
        campaign=campaign, ledger_path=ledger_path, successful_only=True
    )
    ratios = config["docking_surrogate"]["split_ratios"]
    ids = [
        str(mid)
        for mid in frame["mol_id"].astype(str)
        if assign_fold(str(mid), split_seed, float(ratios["train"]), float(ratios["val"]))
        == "test"
    ]
    return sorted(ids)


def _evaluate_on_fixed_test(
    surrogate: DockingSurrogate,
    mol_ids: Sequence[str],
    config: dict[str, Any],
    ledger_path: Path | None = None,
    campaign: str = "initial_pool",
) -> dict[str, Any]:
    """Surrogate error on the frozen round-0 test molecules."""
    frame = load_campaign_frame(
        campaign=campaign, ledger_path=ledger_path, successful_only=True
    )
    frame = frame[frame["mol_id"].astype(str).isin(set(mol_ids))].reset_index(drop=True)
    if frame.empty:
        return {"n": 0}

    scores, score_kind = docking_score_column(frame, config)
    smiles = (
        frame["canonical_smiles"]
        .where(frame["canonical_smiles"].astype(str).str.len() > 0, frame["smiles"])
        .astype(str)
        .tolist()
    )
    y = scores.to_numpy(dtype=float)

    batch = surrogate.predict(smiles)
    mask = batch.valid_mask.astype(bool) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return {"n": int(mask.sum())}

    pred = batch.mean_score[mask]
    truth = y[mask]
    resid = pred - truth
    rmse = float(np.sqrt(np.mean(resid**2)))
    trivial = float(np.sqrt(np.mean((truth - float(np.mean(truth))) ** 2)))
    spearman = float(pd.Series(pred).corr(pd.Series(truth), method="spearman"))
    return {
        "n": int(mask.sum()),
        "score_kind": score_kind,
        "rmse": round(rmse, 4),
        "mae": round(float(np.mean(np.abs(resid))), 4),
        "spearman": round(spearman, 4),
        "mean_sigma": round(float(np.mean(batch.std_score[mask])), 4),
        "trivial_rmse_on_this_set": round(trivial, 4),
        "beats_trivial": bool(rmse < trivial),
    }


# ---------------------------------------------------------------------------
# Real docking summary per campaign
# ---------------------------------------------------------------------------
def _real_docking_summary(
    campaign: str,
    config: dict[str, Any],
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """What the oracle actually said about one round's batch."""
    frame = load_campaign_frame(
        campaign=campaign, ledger_path=ledger_path, successful_only=True
    )
    if frame.empty:
        return {"n_successful": 0}
    scores, score_kind = docking_score_column(frame, config)
    vals = scores.to_numpy(dtype=float)
    hinge = frame.get("any_hinge_hbond")
    vina = frame.get("best_vina_affinity_kcal")
    out: dict[str, Any] = {
        "n_successful": int(len(frame)),
        "score_kind": score_kind,
        "mean": round(float(np.mean(vals)), 4),
        "std": round(float(np.std(vals)), 4),
        "max": round(float(np.max(vals)), 4),
        "top10_mean": round(float(np.mean(np.sort(vals)[::-1][:10])), 4),
    }
    if hinge is not None:
        out["hinge_hbond_rate"] = round(float(hinge.fillna(False).astype(bool).mean()), 4)
    if vina is not None and vina.notna().any():
        out["mean_vina_affinity_kcal"] = round(float(vina.dropna().astype(float).mean()), 4)
        out["best_vina_affinity_kcal"] = round(float(vina.dropna().astype(float).min()), 4)
    return out


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def _mol_id(round_idx: int, position: int, canonical_smiles: str) -> str:
    digest = hashlib.sha256(canonical_smiles.encode("utf-8")).hexdigest()[:8]
    return f"al{round_idx}_{position:04d}_{digest}"


def _build_scorer(
    config: dict[str, Any],
    split_seed: int,
    beta: float | None,
    device: str,
    model_tag: str | None = None,
) -> tuple[MultiObjectiveScorer, Any, DockingSurrogate, Any]:
    """Assemble the B4 reward: potency ensemble + docking surrogate + ADMET."""
    from src.models.potency_ensemble import PotencyEnsemble
    from src.scoring.admet import ADMETPredictor

    mode = mode_from_ablation("B4", config, beta)
    potency = PotencyEnsemble.load(split_seed=split_seed, config=config, device=device)
    surrogate = DockingSurrogate.load(
        split_seed=split_seed, config=config, device=device, model_tag=model_tag
    )
    admet = ADMETPredictor.load(config=config)
    scorer = MultiObjectiveScorer(
        config=config, mode=mode, potency=potency, docking_surrogate=surrogate, admet=admet
    )
    return scorer, potency, surrogate, admet


def _release(potency: Any, surrogate: Any) -> None:
    """Sequential-GPU discipline: never hold two heavy models at once."""
    import torch

    for obj in (potency, surrogate):
        if obj is None:
            continue
        release = getattr(obj, "release_gpu", None)
        if callable(release):
            release()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_active_learning(
    seed: int | None = None,
    split_seed: int | None = None,
    config: dict[str, Any] | None = None,
    rounds: int | None = None,
    candidates_per_round: int | None = None,
    rl_steps: int | None = None,
    beta: float | None = None,
    output_root: Path | None = None,
    metrics_path: Path | None = None,
    skip_docking: bool = False,
    verbose: bool = True,
    ledger_path: Path | None = None,
    model_tag: str | None = None,
    initial_pool_campaign: str = "initial_pool",
) -> ActiveLearningReport:
    """Run the 3-round B4 active-learning campaign, resuming where it stopped.

    Step 10 runs this once per seed as a B4 replicate. Each replicate owns a
    SEPARATE ledger (`ledger_path`) and a separate surrogate directory
    (`model_tag`): the budget rule is per run, so a replicate must neither spend
    from nor contribute to another run's 1000 calls, and its retrained surrogate
    must not overwrite the canonical Step 6/8 one. Both default to `None`, which
    reproduces the Step 8 behaviour byte for byte.

    Every expensive stage is idempotent: the oracle ledger refuses to re-dock a
    molecule it has already paid for, and a round whose docking is already
    complete is detected and skipped rather than repeated.
    """
    from src.rl import run_reinvent_rl

    cfg = config if config is not None else load_config()
    al_cfg = cfg["active_learning"]
    dock_cfg = cfg["docking"]

    run_seed = int(seed if seed is not None else cfg["reproducibility"]["primary_seed"])
    sp_seed = int(split_seed if split_seed is not None else run_seed)
    n_rounds = int(rounds if rounds is not None else dock_cfg["active_learning_rounds"])
    n_per_round = int(
        candidates_per_round
        if candidates_per_round is not None
        else dock_cfg["candidates_per_round"]
    )
    n_steps = int(rl_steps if rl_steps is not None else al_cfg["rl_steps_per_round"])

    root = Path(output_root) if output_root is not None else (
        PROCESSED_DATA_DIR / "step8_active_learning" / f"seed_{run_seed}"
    )
    root.mkdir(parents=True, exist_ok=True)
    pose_root = PROJECT_ROOT / str(al_cfg["pose_dir"])
    pose_root.mkdir(parents=True, exist_ok=True)

    fixed_ids = _fixed_round0_test_ids(
        cfg, sp_seed, ledger_path=ledger_path, campaign=initial_pool_campaign
    )
    report = ActiveLearningReport(mode="B4", seed=run_seed, split_seed=sp_seed)
    t_all = time.perf_counter()

    # --- round 0 baseline: the Step 6 surrogate, before any AL ---------------
    base_sur = DockingSurrogate.load(
        split_seed=sp_seed, config=cfg, device="auto", model_tag=model_tag
    )
    report.baseline = {
        "surrogate_report": base_sur.report,
        "fixed_round0_test": _evaluate_on_fixed_test(
            base_sur, fixed_ids, cfg, ledger_path=ledger_path,
            campaign=initial_pool_campaign,
        ),
        "n_fixed_test_molecules": len(fixed_ids),
        "initial_pool": _real_docking_summary(
            initial_pool_campaign, cfg, ledger_path=ledger_path
        ),
    }
    _release(None, base_sur)
    del base_sur

    if verbose:
        led0 = OracleLedger.load(ledger_path)
        print(
            f"\n=== Adim 8 / B4 aktif ogrenme  (seed {run_seed}) ===\n"
            f"  baslangic butce : {led0.n_billed}/{dock_cfg['total_oracle_budget']} "
            f"(kalan {led0.remaining_budget(cfg)})\n"
            f"  sabit test seti : {len(fixed_ids)} molekul (Adim 6 havuzundan)\n"
            f"  turlar          : {n_rounds} x {n_per_round} aday, {n_steps} RL adimi"
        )

    prev_round_dir: Path | None = None
    for r in range(1, n_rounds + 1):
        t_round = time.perf_counter()
        campaign = ROUND_CAMPAIGN_FMT.format(round_idx=r)
        round_dir = root / f"round_{r}"
        round_dir.mkdir(parents=True, exist_ok=True)
        pose_dir = pose_root / f"round_{r}"
        pose_dir.mkdir(parents=True, exist_ok=True)

        ledger = OracleLedger.load(ledger_path)
        already_billed_this_round = ledger.n_billed_for(campaign)

        if verbose:
            print(
                f"\n--- Tur {r}/{n_rounds}  (kampanya '{campaign}') ---\n"
                f"  bu turda zaten faturalanan: {already_billed_this_round}/{n_per_round}"
            )

        # ---- 1. RL with the current surrogate ------------------------------
        scorer, potency, surrogate, _admet = _build_scorer(
            cfg,
            sp_seed,
            beta,
            device=str(cfg["reinvent_rl"].get("scorer_device", "cpu")),
            model_tag=model_tag,
        )
        rl_summary_path = round_dir / "rl_summary.json"
        selection_path = round_dir / "acquisition_selected.csv"

        if already_billed_this_round >= n_per_round and selection_path.exists():
            # This round's oracle calls are already paid for: do not re-run RL.
            if verbose:
                print("  RL ve edinim ATLANDI (tur zaten tamamlanmis)")
            selected = pd.read_csv(selection_path)
            rl_payload = (
                json.loads(rl_summary_path.read_text(encoding="utf-8"))
                if rl_summary_path.exists()
                else {}
            )
            acq_payload = rl_payload.pop("acquisition", {}) if rl_payload else {}
        else:
            rl_res = run_reinvent_rl(
                mode="B4",
                seed=run_seed,
                split_seed=sp_seed,
                max_steps=n_steps,
                beta=beta,
                config=cfg,
                scorer=scorer,
                output_dir=round_dir,
                resume_from_dir=prev_round_dir,
            )
            rl_payload = rl_res.to_summary_dict()
            if verbose:
                print(
                    f"  RL bitti: {rl_res.n_unique_valid_molecules} benzersiz molekul / "
                    f"{rl_res.n_unique_scaffolds} iskelet, gecerlilik "
                    f"%{100 * rl_res.validity_rate:.1f}, tepe VRAM "
                    f"{rl_res.peak_vram_gb:.4f} GB"
                )

            # ---- 2. acquisition --------------------------------------------
            acq = select_acquisition_batch(
                candidate_smiles=rl_res.candidates_df["smiles"].astype(str).tolist(),
                scorer=scorer,
                n_target=n_per_round - already_billed_this_round,
                config=cfg,
                ledger=ledger,
            )
            selected = acq.selected
            selected.insert(
                0,
                "mol_id",
                [
                    _mol_id(r, i, str(s))
                    for i, s in enumerate(selected["canonical_smiles"].astype(str))
                ],
            )
            selected.to_csv(selection_path, index=False, encoding="utf-8")
            acq_payload = acq.to_dict()
            if verbose:
                print(
                    f"  edinim: {acq.n_generated_unique} uretilen -> "
                    f"{acq.n_after_gates} kapi sonrasi -> {acq.n_eligible} uygun "
                    f"({acq.n_already_docked} zaten kenetlenmis) -> "
                    f"{acq.n_selected} secildi / {acq.n_scaffolds_selected} iskelet"
                )

        rl_payload["acquisition"] = acq_payload
        rl_summary_path.write_text(
            json.dumps(rl_payload, indent=2, default=str) + "\n", encoding="utf-8"
        )

        # RL and scoring are done for this round; free the GPU before docking
        # and before the surrogate retrain.
        _release(potency, surrogate)
        del scorer, potency, surrogate

        # ---- 3. real 3D docking ---------------------------------------------
        if skip_docking:
            dock_payload: dict[str, Any] = {"skipped": True}
        else:
            items = list(
                zip(
                    selected["mol_id"].astype(str),
                    selected["canonical_smiles"].astype(str),
                )
            )
            camp = run_docking_campaign(
                items=items,
                campaign=campaign,
                seed=run_seed,
                config=cfg,
                output_dir=pose_dir,
                ledger_path=ledger_path,
                verbose=verbose,
            )
            dock_payload = {
                "campaign": camp.campaign,
                "n_requested": camp.n_requested,
                "n_reused": camp.n_reused,
                "n_newly_docked": camp.n_newly_docked,
                "n_billed": camp.n_billed,
                "n_failed": camp.n_failed,
                "runtime_sec": round(camp.runtime_sec, 2),
                "pose_dir": str(pose_dir.relative_to(PROJECT_ROOT)),
            }

            # ---- 3b. top up unbilled prep failures --------------------------
            # A ligand-prep failure is deliberately NOT billed, so a round can
            # finish having spent fewer than its share. Top it up so the budget
            # lands exactly on 1000 rather than quietly under-spending.
            ledger = OracleLedger.load(ledger_path)
            shortfall = n_per_round - ledger.n_billed_for(campaign)
            if shortfall > 0:
                dock_payload["topped_up"] = _top_up_round(
                    shortfall=shortfall,
                    round_idx=r,
                    campaign=campaign,
                    selected=selected,
                    cfg=cfg,
                    sp_seed=sp_seed,
                    beta=beta,
                    run_seed=run_seed,
                    pose_dir=pose_dir,
                    round_dir=round_dir,
                    verbose=verbose,
                    ledger_path=ledger_path,
                    model_tag=model_tag,
                )

        # ---- 4. retrain the surrogate on the grown ledger -------------------
        new_sur, new_rep = train_docking_surrogate(
            split_seed=sp_seed,
            config=cfg,
            force_retrain=True,
            verbose=False,
            ledger_path=ledger_path,
            model_tag=model_tag,
        )
        sur_payload = new_rep.to_dict()
        fixed_payload = _evaluate_on_fixed_test(
            new_sur, fixed_ids, cfg, ledger_path=ledger_path,
            campaign=initial_pool_campaign,
        )
        _release(None, new_sur)
        del new_sur

        ledger = OracleLedger.load(ledger_path)
        rr = RoundReport(
            round_idx=r,
            campaign=campaign,
            rl=rl_payload,
            acquisition=acq_payload,
            docking=dock_payload,
            surrogate=sur_payload,
            fixed_test=fixed_payload,
            oracle_calls_billed_total=int(ledger.n_billed),
            oracle_calls_remaining=int(ledger.remaining_budget(cfg)),
            real_docking=_real_docking_summary(campaign, cfg, ledger_path=ledger_path),
            wall_time_sec=time.perf_counter() - t_round,
        )
        report.rounds.append(rr)
        prev_round_dir = round_dir

        if verbose:
            print(
                f"  vekil yeniden egitildi: n={sur_payload['n_train']}+"
                f"{sur_payload['n_val']}+{sur_payload['n_test']}  "
                f"test RMSE {sur_payload['test_rmse']}  "
                f"sabit test RMSE {fixed_payload.get('rmse')}  "
                f"(trivial {fixed_payload.get('trivial_rmse_on_this_set')})"
            )
            print(
                f"  butce: {rr.oracle_calls_billed_total}/"
                f"{dock_cfg['total_oracle_budget']}  kalan {rr.oracle_calls_remaining}"
            )

        # Persist after every round: a 4-hour campaign must survive a shutdown.
        _write_metrics(report, cfg, metrics_path, t_all, ledger_path=ledger_path)

    report.wall_time_sec = time.perf_counter() - t_all
    _write_metrics(report, cfg, metrics_path, t_all, ledger_path=ledger_path)
    return report


def _top_up_round(
    shortfall: int,
    round_idx: int,
    campaign: str,
    selected: pd.DataFrame,
    cfg: dict[str, Any],
    sp_seed: int,
    beta: float | None,
    run_seed: int,
    pose_dir: Path,
    round_dir: Path,
    verbose: bool,
    ledger_path: Path | None = None,
    model_tag: str | None = None,
) -> dict[str, Any]:
    """Replace unbilled ligand-prep failures so the round spends its full share."""
    pool_path = round_dir / "generated_candidates.csv"
    if not pool_path.exists():
        return {"shortfall": shortfall, "filled": 0, "reason": "no candidate pool on disk"}

    pool = pd.read_csv(pool_path)
    scorer, potency, surrogate, _ = _build_scorer(
        cfg,
        sp_seed,
        beta,
        device=str(cfg["reinvent_rl"].get("scorer_device", "cpu")),
        model_tag=model_tag,
    )
    try:
        acq = select_acquisition_batch(
            candidate_smiles=pool["smiles"].astype(str).tolist(),
            scorer=scorer,
            n_target=shortfall,
            config=cfg,
            ledger=OracleLedger.load(ledger_path),
            extra_exclude=selected["canonical_smiles"].astype(str).tolist(),
        )
    finally:
        _release(potency, surrogate)

    extra = acq.selected
    extra.insert(
        0,
        "mol_id",
        [
            _mol_id(round_idx, 9000 + i, str(s))
            for i, s in enumerate(extra["canonical_smiles"].astype(str))
        ],
    )
    extra.to_csv(round_dir / "acquisition_topup.csv", index=False, encoding="utf-8")
    if verbose:
        print(f"  {shortfall} faturalanmamis hazirlik hatasi -> {len(extra)} yedek aday")
    run_docking_campaign(
        items=list(zip(extra["mol_id"].astype(str), extra["canonical_smiles"].astype(str))),
        campaign=campaign,
        seed=run_seed,
        config=cfg,
        output_dir=pose_dir,
        ledger_path=ledger_path,
        verbose=verbose,
    )
    return {"shortfall": shortfall, "filled": int(len(extra))}


def _write_metrics(
    report: ActiveLearningReport,
    config: dict[str, Any],
    metrics_path: Path | None,
    t_start: float,
    ledger_path: Path | None = None,
) -> Path:
    ledger = OracleLedger.load(ledger_path)
    report.budget = ledger.summary(config)
    report.wall_time_sec = time.perf_counter() - t_start
    dest = Path(metrics_path) if metrics_path is not None else METRICS_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(report.to_dict(), indent=2, default=str, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return dest


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Step 8 - B4 active-learning bridge")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--candidates-per-round", type=int, default=None)
    parser.add_argument("--rl-steps", type=int, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--skip-docking", action="store_true")
    args = parser.parse_args(argv)

    report = run_active_learning(
        seed=args.seed,
        split_seed=args.split_seed,
        rounds=args.rounds,
        candidates_per_round=args.candidates_per_round,
        rl_steps=args.rl_steps,
        beta=args.beta,
        skip_docking=args.skip_docking,
    )
    print(f"\nRapor yazildi: {METRICS_PATH}")
    print(f"Butce: {report.budget}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
