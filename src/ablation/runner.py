"""Phase 6A - the interruption-resilient ablation runner for B0-B4 x 3 seeds.

Four decisions shape this module, and each one is a place where a reasonable
alternative would have produced misleading numbers.

**The oracle is a constant, not a variable.** Every arm docks with the same
docking seed (`reproducibility.primary_seed`), no matter which seed drives its
RL and its scaffold split. GNINA's search is stochastic, so letting the docking
seed track the arm seed would fold oracle noise into the very quantity the
ablation measures. The arm seed varies what is being ablated - the generator and
the split - and nothing else.

**One ledger per arm.** `CLAUDE.md` fixes the budget at N = 1000 *per run*, so
each arm owns `data/processed/ablation/ledgers/<arm_id>.jsonl` and its own
budget counter. The canonical Step 8 ledger is never opened for writing here;
the B4 seed-42 replicate reads a COPY of it.

**Reuse is not spending.** A docking result is a property of a molecule, not of
the run that paid for it. When an arm selects a molecule that any previous arm
already docked at the same docking seed, the record is copied in as
`counts_against_budget: false` with a `reused_from` provenance field. The arm's
reported `n_billed` therefore counts real new GNINA invocations only, and
`n_reused` is reported beside it so the two are never confused.

**Top-K is each arm's own proposal, uncapped.** The K molecules an arm is judged
on are simply its K highest-scoring, with no scaffold quota imposed. Capping
would transplant B4's diversity machinery onto B1 and hide the very mode
collapse the ablation exists to expose: chemotype diversity is reported as a
measured outcome, never engineered into the selection.

One asymmetry is deliberate and is stated in the output: B4's Top-K is drawn
from molecules it actually had docked during active learning, while every other
arm's Top-K is its surrogate's best guess, verified afterwards. That asymmetry
*is* the treatment - B4 is the arm that gets to check its own homework.
"""

from __future__ import annotations

import copy
import gc
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.ablation.arms import Arm, enumerate_arms
from src.docking.campaign import (
    OracleLedger,
    load_campaign_frame,
    run_docking_campaign,
    select_initial_pool,
)
from src.scoring.multi_objective import MultiObjectiveScorer, mode_from_ablation
from src.utils.config import load_config
from src.utils.paths import PROCESSED_DATA_DIR, PROJECT_ROOT, RESULTS_DIR

def _rel(path: Path) -> str:
    """Project-relative when possible, absolute otherwise.

    `Path.relative_to` raises for anything outside the project root, which is
    exactly what a temp directory in a test - or a relocated data root - is.
    A reporting convenience must never be able to abort a docking stage.
    """
    try:
        return str(Path(path).relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


ABLATION_ROOT: Path = PROCESSED_DATA_DIR / "ablation"
LEDGER_DIR: Path = ABLATION_ROOT / "ledgers"
POSE_DIR: Path = ABLATION_ROOT / "poses"
ARM_DIR: Path = ABLATION_ROOT / "arms"
METRICS_PATH: Path = RESULTS_DIR / "step10_ablation_metrics.json"
STEP8_METRICS: Path = RESULTS_DIR / "step8_active_learning_metrics.json"

# Stages, in order. An arm resumes at the first stage whose artifact is missing.
STAGES = ("generate", "select", "dock", "validate")


# ---------------------------------------------------------------------------
# Per-arm paths
# ---------------------------------------------------------------------------
def arm_paths(arm: Arm) -> dict[str, Path]:
    d = ARM_DIR / arm.arm_id
    return {
        "dir": d,
        "rl": d / "rl",
        "candidates": d / "candidates.csv",
        "generation": d / "generation.json",
        "topk": d / "topk.csv",
        "docking": d / "docking.json",
        "validation": d / "validation.json",
        "pose_table": d / "pose_table.csv",
        "ledger": LEDGER_DIR / f"{arm.arm_id}.jsonl",
        "poses": POSE_DIR / arm.arm_id,
    }


# ---------------------------------------------------------------------------
# Cross-arm reuse index
# ---------------------------------------------------------------------------
def build_reuse_index(
    extra_ledgers: Sequence[Path] | None = None,
) -> dict[str, dict[str, Any]]:
    """Every successful docking result known to the project, by canonical SMILES.

    The canonical Step 6/8 ledger is included read-only: its 1000 results are
    paid for and a second arm asking the same question of the same molecule
    deserves the same answer rather than another 25 seconds of GPU time.
    """
    index: dict[str, dict[str, Any]] = {}
    sources: list[Path] = [OracleLedger().path]
    sources.extend(sorted(LEDGER_DIR.glob("*.jsonl")))
    if extra_ledgers:
        sources.extend(Path(p) for p in extra_ledgers)

    for src in sources:
        if not src.exists():
            continue
        for rec in OracleLedger.load(src).records:
            if not rec.get("success"):
                continue
            key = str(rec.get("canonical_smiles") or "")
            if not key or key in index:
                continue
            copied = dict(rec)
            copied["reused_from"] = str(src)
            index[key] = copied
    return index


def seed_arm_ledger_with_reuse(
    arm: Arm,
    wanted: pd.DataFrame,
    reuse_index: dict[str, dict[str, Any]],
    verbose: bool = True,
) -> int:
    """Copy already-known results for `wanted` into this arm's ledger, unbilled.

    Returns how many molecules the arm therefore does not have to pay for.
    """
    paths = arm_paths(arm)
    paths["ledger"].parent.mkdir(parents=True, exist_ok=True)
    ledger = OracleLedger.load(paths["ledger"])
    have = {str(r.get("canonical_smiles") or "") for r in ledger.records}
    have_ids = {str(r.get("mol_id")) for r in ledger.records}

    n = 0
    for mol_id, smi in zip(
        wanted["mol_id"].astype(str), wanted["canonical_smiles"].astype(str)
    ):
        if smi in have or mol_id in have_ids:
            continue
        src = reuse_index.get(smi)
        if src is None:
            continue
        rec = dict(src)
        # Provenance is stamped HERE rather than trusted from the index: a
        # reused record without it cannot be audited back to the call that was
        # actually paid for, and an unauditable budget is not a budget.
        rec.setdefault("reused_from", str(src.get("campaign") or "unknown"))
        rec["reused_origin_mol_id"] = str(src.get("mol_id") or "")
        rec["mol_id"] = mol_id
        rec["campaign"] = arm.arm_id
        # The oracle call was made once, by whoever made it first. Counting it
        # again here would let an arm look expensive for work it never did.
        rec["counts_against_budget"] = False
        ledger.append(rec)
        have.add(smi)
        have_ids.add(mol_id)
        n += 1

    if verbose and n:
        print(f"    {n} molekul onceki kosulardan yeniden kullanildi (faturasiz)")
    return n


# ---------------------------------------------------------------------------
# Stage 1 - generation
# ---------------------------------------------------------------------------
def _b0_candidates(
    arm: Arm, cfg: dict[str, Any], verbose: bool
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """B0: virtual screening of the ChEMBL training split - no generation at all.

    B0 is the arm that answers "could you have just searched a catalogue?".  It
    is scored by the SAME multi-objective reward as B2/B3 so the comparison is
    of molecules, not of objectives; what it lacks is a generator.
    """
    from src.data.scaffold_split import load_split

    t0 = time.perf_counter()
    pool_cfg = cfg["multi_objective_scoring"]["initial_pool"]
    split = load_split(arm.seed)[str(pool_cfg["source_split"])].copy()
    smiles = split["smiles"].astype(str).tolist()

    scorer = MultiObjectiveScorer.build(
        mode=mode_from_ablation("B3", cfg, arm.beta),
        split_seed=arm.seed,
        config=cfg,
        device="cpu",
    )
    scored = scorer.score(smiles)
    del scorer
    gc.collect()

    frame = scored.copy()
    if "smiles" not in frame.columns:
        frame.insert(0, "smiles", smiles)
    frame["scaffold"] = split["scaffold"].astype(str).to_numpy()
    # Every ChEMBL molecule is by definition in the training library: B0 cannot
    # be novel, and recording that honestly is the point of including it.
    frame["max_train_tanimoto"] = 1.0
    frame["is_novel"] = False
    summary = {
        "kind": "virtual_screening",
        "n_library": int(len(frame)),
        "n_valid": int(frame["valid"].sum()) if "valid" in frame else int(len(frame)),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
    }
    return frame, summary


def _rl_candidates(
    arm: Arm, cfg: dict[str, Any], verbose: bool
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """B1/B2/B3: one RL run against a STATIC docking surrogate."""
    from src.rl import run_reinvent_rl

    paths = arm_paths(arm)
    res = run_reinvent_rl(
        mode=arm.ablation,
        seed=arm.seed,
        split_seed=arm.seed,
        beta=arm.beta,
        config=cfg,
        output_dir=paths["rl"],
    )
    summary = res.to_summary_dict()
    summary["kind"] = "reinvent_rl"
    return res.candidates_df.copy(), summary


def _b4_candidates(
    arm: Arm, cfg: dict[str, Any], verbose: bool
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """B4: a full 3-round active-learning campaign on this arm's own ledger.

    The seed-42 replicate is Step 8's completed run. Re-running it would spend a
    second 1000-call budget to reproduce a result already on disk, so its ledger
    is COPIED (never opened for writing) and its metrics are read back.
    """
    from src.active_learning.al_loop import run_active_learning

    paths = arm_paths(arm)
    primary = int(cfg["reproducibility"]["primary_seed"])
    canonical = OracleLedger().path

    if arm.seed == primary and STEP8_METRICS.exists():
        if not paths["ledger"].exists():
            paths["ledger"].parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(canonical, paths["ledger"])
        metrics = json.loads(STEP8_METRICS.read_text(encoding="utf-8"))
        rounds = metrics["rounds"]
        pool = pd.concat(
            [
                pd.read_csv(
                    PROCESSED_DATA_DIR
                    / "step8_active_learning"
                    / f"seed_{arm.seed}"
                    / f"round_{r['round_idx']}"
                    / "acquisition_selected.csv"
                )
                for r in rounds
            ],
            ignore_index=True,
        )
        summary = {
            "kind": "active_learning",
            "source": "step8",
            "rounds": len(rounds),
            "metrics_path": _rel(STEP8_METRICS),
            "wall_time_sec": float(metrics.get("wall_time_sec", 0.0)),
        }
        return pool, summary

    # A fresh replicate: its own initial pool, its own ledger, its own budget.
    t0 = time.perf_counter()
    arm_cfg = copy.deepcopy(cfg)
    arm_cfg["multi_objective_scoring"]["initial_pool"]["source_split_seed"] = arm.seed

    _run_initial_pool(arm, arm_cfg, verbose=verbose)
    _train_arm_surrogate(arm, arm_cfg, verbose=verbose)

    report = run_active_learning(
        seed=arm.seed,
        split_seed=arm.seed,
        config=arm_cfg,
        beta=arm.beta,
        output_root=paths["dir"] / "al",
        metrics_path=paths["dir"] / "al_metrics.json",
        ledger_path=paths["ledger"],
        model_tag=arm.arm_id,
        initial_pool_campaign=f"{arm.arm_id}__initial_pool",
        verbose=verbose,
    )
    pool = pd.concat(
        [
            pd.read_csv(paths["dir"] / "al" / f"round_{r.round_idx}" / "acquisition_selected.csv")
            for r in report.rounds
        ],
        ignore_index=True,
    )
    summary = {
        "kind": "active_learning",
        "source": "fresh",
        "rounds": len(report.rounds),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
    }
    return pool, summary


def _run_initial_pool(arm: Arm, arm_cfg: dict[str, Any], verbose: bool) -> dict[str, Any]:
    """Dock this replicate's scaffold-diverse ChEMBL seed set into its own ledger."""
    paths = arm_paths(arm)
    campaign = f"{arm.arm_id}__initial_pool"
    pool = select_initial_pool(config=arm_cfg)
    frame = pd.DataFrame(
        {
            "mol_id": [f"{arm.arm_id}_pool_{i:04d}" for i in range(len(pool))],
            "canonical_smiles": pool["smiles"].astype(str).to_numpy(),
        }
    )
    reuse = build_reuse_index()
    seed_arm_ledger_with_reuse(arm, frame, reuse, verbose=verbose)
    if verbose:
        print(f"  [{arm.arm_id}] baslangic havuzu: {len(frame)} molekul")
    res = run_docking_campaign(
        items=list(zip(frame["mol_id"], frame["canonical_smiles"])),
        campaign=campaign,
        seed=int(arm_cfg["reproducibility"]["primary_seed"]),
        config=arm_cfg,
        output_dir=paths["poses"] / "initial_pool",
        ledger_path=paths["ledger"],
        verbose=verbose,
    )
    return {"n_billed": res.n_billed, "n_reused": res.n_reused, "n_failed": res.n_failed}


def _train_arm_surrogate(arm: Arm, arm_cfg: dict[str, Any], verbose: bool) -> None:
    """Fit this replicate's round-0 docking surrogate on its own initial pool."""
    from src.models.docking_surrogate import train_docking_surrogate

    paths = arm_paths(arm)
    sur, _rep = train_docking_surrogate(
        split_seed=arm.seed,
        campaign=f"{arm.arm_id}__initial_pool",
        config=arm_cfg,
        force_retrain=True,
        verbose=False,
        ledger_path=paths["ledger"],
        model_tag=arm.arm_id,
    )
    release = getattr(sur, "release_gpu", None)
    if callable(release):
        release()
    del sur
    gc.collect()


def stage_generate(
    arm: Arm, cfg: dict[str, Any], verbose: bool = True
) -> tuple[pd.DataFrame, dict[str, Any]]:
    paths = arm_paths(arm)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    if paths["candidates"].exists() and paths["generation"].exists():
        return (
            pd.read_csv(paths["candidates"]),
            json.loads(paths["generation"].read_text(encoding="utf-8")),
        )

    if arm.ablation == "B0":
        frame, summary = _b0_candidates(arm, cfg, verbose)
    elif arm.ablation == "B4":
        frame, summary = _b4_candidates(arm, cfg, verbose)
    else:
        frame, summary = _rl_candidates(arm, cfg, verbose)

    frame.to_csv(paths["candidates"], index=False, encoding="utf-8")
    paths["generation"].write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return frame, summary


# ---------------------------------------------------------------------------
# Stage 2 - Top-K selection
# ---------------------------------------------------------------------------
def stage_select(
    arm: Arm,
    candidates: pd.DataFrame,
    cfg: dict[str, Any],
    top_k: int,
    verbose: bool = True,
) -> pd.DataFrame:
    """The K molecules this arm proposes, by its own score. No diversity quota."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    paths = arm_paths(arm)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    if paths["topk"].exists():
        return pd.read_csv(paths["topk"])

    frame = candidates.copy()
    score_col = "score" if "score" in frame else "penalized_score"
    frame = frame[frame[score_col].notna()].copy()

    if "canonical_smiles" not in frame:
        canon = []
        for smi in frame["smiles"].astype(str):
            mol = Chem.MolFromSmiles(smi)
            canon.append(Chem.MolToSmiles(mol) if mol is not None else "")
        frame["canonical_smiles"] = canon
    frame = frame[frame["canonical_smiles"].astype(str).str.len() > 0]
    frame = frame.drop_duplicates(subset=["canonical_smiles"], keep="first")

    frame = frame.sort_values(score_col, ascending=False).head(int(top_k)).reset_index(drop=True)
    # B4's pool arrives ALREADY docked, carrying the ids its ledger is keyed on
    # (for the primary seed, a copy of Step 8's). Minting arm-scoped ids over
    # those would orphan every pose at validation time - silently, as an arm
    # with zero poses rather than as an error. Every other arm has no ids yet.
    if "mol_id" in frame.columns:
        mol_ids = frame["mol_id"].astype(str)
    else:
        mol_ids = pd.Series(
            [f"{arm.arm_id}_top{i:03d}" for i in range(len(frame))], index=frame.index
        )
    frame = frame.drop(columns=[c for c in ("mol_id", "arm_id") if c in frame.columns])
    frame.insert(0, "mol_id", mol_ids)
    frame.insert(1, "arm_id", arm.arm_id)
    frame.to_csv(paths["topk"], index=False, encoding="utf-8")
    if verbose:
        print(f"  [{arm.arm_id}] Top-{len(frame)} secildi (skor: {score_col})")
    return frame


# ---------------------------------------------------------------------------
# Stage 3 - real docking
# ---------------------------------------------------------------------------
def stage_dock(
    arm: Arm,
    topk: pd.DataFrame,
    cfg: dict[str, Any],
    verbose: bool = True,
) -> dict[str, Any]:
    paths = arm_paths(arm)
    if paths["docking"].exists():
        return json.loads(paths["docking"].read_text(encoding="utf-8"))

    # Each stage creates what it writes to: a stage must be runnable on its own
    # when resuming, not only as a continuation of the one before it.
    paths["dir"].mkdir(parents=True, exist_ok=True)
    paths["poses"].mkdir(parents=True, exist_ok=True)
    reuse = build_reuse_index()
    n_reused_seeded = seed_arm_ledger_with_reuse(arm, topk, reuse, verbose=verbose)

    t0 = time.perf_counter()
    res = run_docking_campaign(
        items=list(zip(topk["mol_id"].astype(str), topk["canonical_smiles"].astype(str))),
        campaign=arm.arm_id,
        seed=int(cfg["reproducibility"]["primary_seed"]),
        config=cfg,
        output_dir=paths["poses"],
        ledger_path=paths["ledger"],
        verbose=verbose,
    )
    ledger = OracleLedger.load(paths["ledger"])
    payload = {
        "campaign": res.campaign,
        "n_requested": res.n_requested,
        "n_reused_from_other_runs": n_reused_seeded,
        "n_reused_in_ledger": res.n_reused,
        "n_newly_docked": res.n_newly_docked,
        "n_billed": res.n_billed,
        "n_failed": res.n_failed,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "arm_budget": ledger.summary(cfg),
        "pose_dir": _rel(paths["poses"]),
    }
    paths["docking"].write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return payload


# ---------------------------------------------------------------------------
# Stage 4 - physical / biological validation of the Top-K poses
# ---------------------------------------------------------------------------
def build_pose_table(
    arm: Arm,
    topk: pd.DataFrame,
    cfg: dict[str, Any],
    max_workers: int | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Assemble the exact column schema `summarize_validated_subset` expects.

    Step 9's functions are called unchanged; only the assembly is repeated here,
    because `run_step9_validation` audits the canonical ledger as a whole and
    Step 10 needs the same audit restricted to one arm's Top-K.
    """
    from src.data.scaffold_split import load_split
    from src.utils.paths import ensure_ascii_dir
    from src.validation.pose_and_interactions import (
        compute_novelty_and_chemotypes,
        evaluate_posebusters,
        evaluate_prolif_interactions,
        load_pose_record,
    )

    paths = arm_paths(arm)
    ledger = OracleLedger.load(paths["ledger"])
    by_id = {str(r["mol_id"]): r for r in ledger.records}

    records = []
    for mol_id, smi in zip(
        topk["mol_id"].astype(str), topk["canonical_smiles"].astype(str)
    ):
        rec = by_id.get(mol_id)
        if rec is None or not rec.get("success"):
            continue
        sdf = rec.get("output_sdf")
        if not sdf or not Path(sdf).exists():
            continue
        records.append(
            load_pose_record(
                Path(sdf),
                mol_id=mol_id,
                campaign=arm.arm_id,
                canonical_smiles=smi,
                ledger_row=rec,
            )
        )
    if not records:
        return pd.DataFrame()

    pose_mols = [r.pose_mol for r in records]
    all_smiles = [r.canonical_smiles for r in records]

    pb_cache = ensure_ascii_dir("step10_ablation") / "posebusters_cache.jsonl"
    # A pose that cannot be checked inside the budget is sacrificed, not passed:
    # see `_posebusters_chunks_with_timeout`. Unset -> Step 9's untimed path.
    pb_df = evaluate_posebusters(
        pose_mols,
        max_workers=max_workers,
        cache_path=pb_cache,
        per_chunk_timeout_sec=cfg["validation"].get("posebusters_timeout_sec"),
    )
    plf_df = evaluate_prolif_interactions(pose_mols, config=cfg)
    train_smiles = load_split(arm.seed)["train"]["smiles"].astype(str).tolist()
    nov_df = compute_novelty_and_chemotypes(
        all_smiles, train_smiles=train_smiles, config=cfg
    )

    scorer = MultiObjectiveScorer.build(
        mode=mode_from_ablation("B4", cfg, arm.beta),
        split_seed=arm.seed,
        config=cfg,
        device="cpu",
    )
    scored = scorer.score(all_smiles)
    del scorer
    gc.collect()

    base = pd.DataFrame(
        [
            {
                "mol_id": r.mol_id,
                "campaign": r.campaign,
                "arm_id": arm.arm_id,
                "ablation": arm.ablation,
                "seed": arm.seed,
                "beta": arm.beta,
                "n_modes": r.n_modes,
                "mode1_vina_kcal": r.mode1_vina_kcal,
                "best_vina_kcal": r.best_vina_kcal,
                "mode1_cnn_affinity": r.mode1_cnn_affinity,
                "best_cnn_affinity": r.best_cnn_affinity,
                "mode1_cnn_score": r.mode1_cnn_score,
                "best_cnn_score": r.best_cnn_score,
                "geometric_hinge_mode1": r.geometric_hinge_mode1,
                "geometric_hinge_any": r.geometric_hinge_any,
                "sdf_path": r.sdf_path,
            }
            for r in records
        ]
    )
    keep = [
        "qed", "sa_score", "pains", "heavy_atoms", "pic50_mean", "pic50_std",
        "pic50_lcb", "docking_pred", "docking_std", "admet_dili_safe",
        "admet_herg_safe", "admet_safety", "d_potency", "d_docking", "d_qed",
        "d_sa_score", "d_admet", "score",
    ]
    keep = [c for c in keep if c in scored.columns]
    master = pd.concat(
        [
            base,
            nov_df.reset_index(drop=True),
            scored[keep].reset_index(drop=True).rename(columns={"score": "b4_surrogate_score"}),
            plf_df.reset_index(drop=True),
            pb_df.reset_index(drop=True),
        ],
        axis=1,
    )
    return master


def stage_validate(
    arm: Arm,
    topk: pd.DataFrame,
    cfg: dict[str, Any],
    max_workers: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    from src.validation.pose_and_interactions import (
        compute_internal_diversity,
        summarize_validated_subset,
    )

    paths = arm_paths(arm)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    if paths["validation"].exists():
        return json.loads(paths["validation"].read_text(encoding="utf-8"))

    table = build_pose_table(arm, topk, cfg, max_workers=max_workers, verbose=verbose)
    if table.empty:
        payload = {
            "n_poses": 0,
            "n_topk": int(len(topk)),
            "dockable_rate": 0.0,
            "note": "no successful poses for this arm",
        }
    else:
        table.to_csv(paths["pose_table"], index=False, encoding="utf-8")
        payload = summarize_validated_subset(table, config=cfg)
        payload["internal_diversity"] = round(
            compute_internal_diversity(
                table["canonical_smiles"].astype(str).tolist(), config=cfg
            ),
            4,
        )
        # Sacrificed poses are reported, never hidden. A PoseBusters rate is only
        # readable next to the number of poses the checker never got to examine.
        n_to = int(table.get("posebusters_timeout", pd.Series(dtype=bool)).sum())
        payload["posebusters_n_timeout"] = n_to
        payload["posebusters_timeout_rate"] = round(n_to / len(table), 4)
        # The denominator is the arm's OWN Top-K, not the subset that survived
        # ligand preparation. Naive RL proposes strained cages that RDKit cannot
        # embed in 3D at all; scoring only what embedded would drop an arm's
        # worst proposals out of its own score, so a 20% arm reads as 74%.
        payload["n_topk"] = int(len(topk))
        payload["dockable_rate"] = round(len(table) / len(topk), 4)
    paths["validation"].write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    if verbose and payload.get("n_poses"):
        print(
            f"  [{arm.arm_id}] dogrulama: PoseBusters "
            f"%{100 * payload['posebusters_all_pass_rate']:.1f} | ProLIF MET769 "
            f"%{100 * payload['prolif_met769_hbond_rate']:.1f}"
        )
    return payload


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
@dataclass
class ArmResult:
    arm: dict[str, Any]
    generation: dict[str, Any] = field(default_factory=dict)
    selection: dict[str, Any] = field(default_factory=dict)
    docking: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)
    wall_time_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_arm(
    arm: Arm,
    config: dict[str, Any] | None = None,
    top_k: int | None = None,
    max_workers: int | None = None,
    skip_docking: bool = False,
    verbose: bool = True,
) -> ArmResult:
    """Run one arm end to end, resuming at the first incomplete stage."""
    cfg = config if config is not None else load_config()
    k = int(top_k if top_k is not None else max(cfg["validation"]["top_k_eval"]))
    t0 = time.perf_counter()
    if verbose:
        print(f"\n=== {arm.arm_id} ({arm.ablation}, seed {arm.seed}, beta {arm.beta}) ===")

    candidates, gen = stage_generate(arm, cfg, verbose=verbose)
    topk = stage_select(arm, candidates, cfg, top_k=k, verbose=verbose)
    sel = {
        "top_k": int(len(topk)),
        "n_candidates": int(len(candidates)),
        "score_column": "score" if "score" in candidates else "penalized_score",
    }
    dock: dict[str, Any] = {}
    val: dict[str, Any] = {}
    if not skip_docking:
        dock = stage_dock(arm, topk, cfg, verbose=verbose)
        val = stage_validate(arm, topk, cfg, max_workers=max_workers, verbose=verbose)

    return ArmResult(
        arm=arm.to_dict(),
        generation=gen,
        selection=sel,
        docking=dock,
        validation=val,
        wall_time_sec=round(time.perf_counter() - t0, 2),
    )


def run_ablation_matrix(
    config: dict[str, Any] | None = None,
    arms: Sequence[Arm] | None = None,
    top_k: int | None = None,
    only: Sequence[str] | None = None,
    skip_docking: bool = False,
    max_workers: int | None = None,
    metrics_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run every arm, writing the metrics file after each one.

    Written after EACH arm on purpose: a 17-hour matrix that only persists at the
    end is a 17-hour matrix you lose to a power cut.
    """
    cfg = config if config is not None else load_config()
    all_arms = list(arms) if arms is not None else enumerate_arms(cfg)
    if only:
        wanted = set(only)
        all_arms = [a for a in all_arms if a.arm_id in wanted or a.ablation in wanted]

    for d in (ABLATION_ROOT, LEDGER_DIR, POSE_DIR, ARM_DIR):
        d.mkdir(parents=True, exist_ok=True)

    dest = Path(metrics_path) if metrics_path is not None else METRICS_PATH
    payload: dict[str, Any] = {
        "step": 10,
        "top_k": int(top_k if top_k is not None else max(cfg["validation"]["top_k_eval"])),
        "docking_seed": int(cfg["reproducibility"]["primary_seed"]),
        "seeds": [int(s) for s in cfg["reproducibility"]["seeds"]],
        "beta_sweep": [float(b) for b in cfg["potency_surrogate"]["lcb_beta_sweep"]],
        "arms": {},
    }
    if dest.exists():
        try:
            payload = json.loads(dest.read_text(encoding="utf-8"))
            payload.setdefault("arms", {})
        except json.JSONDecodeError:
            pass

    t0 = time.perf_counter()
    for i, arm in enumerate(all_arms, start=1):
        if verbose:
            print(f"\n[{i}/{len(all_arms)}] {arm.arm_id}")
        res = run_arm(
            arm,
            config=cfg,
            top_k=top_k,
            max_workers=max_workers,
            skip_docking=skip_docking,
            verbose=verbose,
        )
        payload["arms"][arm.arm_id] = res.to_dict()
        payload["wall_time_sec"] = round(time.perf_counter() - t0, 2)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Step 10 - B0-B4 ablation matrix")
    parser.add_argument("--only", nargs="*", default=None, help="arm ids or ablation names")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--skip-docking", action="store_true")
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    payload = run_ablation_matrix(
        top_k=args.top_k,
        only=args.only,
        skip_docking=args.skip_docking,
        max_workers=args.max_workers,
        verbose=not args.quiet,
    )
    print(f"\n{len(payload['arms'])} kol tamamlandi -> {METRICS_PATH}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
