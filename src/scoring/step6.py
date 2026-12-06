"""Step 6 (Phase 2B) orchestrator: scorer + initial 400 docking + docking surrogate.

Runs the three deliverables in order and writes
`results/step6_docking_surrogate_metrics.json`. Every stage is resumable:
re-running after an interruption retrains nothing it does not have to and, more
importantly, never re-spends an oracle call.

    uv run python -m src.scoring.step6                 # everything
    uv run python -m src.scoring.step6 --skip-docking  # scorer + ADMET only
    uv run python -m src.scoring.step6 --max-dock 50   # short rehearsal run
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.docking.campaign import (
    OracleLedger,
    docking_score_column,
    load_campaign_frame,
    run_docking_campaign,
    select_initial_pool,
)
from src.utils.config import load_config
from src.utils.paths import PROJECT_ROOT, RESULTS_DIR

INITIAL_CAMPAIGN = "initial_pool"
METRICS_PATH = RESULTS_DIR / "step6_docking_surrogate_metrics.json"


def ensure_admet_models(cfg: dict[str, Any], verbose: bool = True) -> dict[str, Any]:
    """Train the hERG/DILI classifiers if they are not already on disk."""
    from src.scoring.admet import ADMETPredictor, train_admet_models

    try:
        predictor = ADMETPredictor.load(config=cfg)
        if verbose:
            print("ADMET modelleri diskten yuklendi.")
    except FileNotFoundError:
        if verbose:
            print("ADMET modelleri egitiliyor...")
        predictor = train_admet_models(cfg, verbose=verbose)
    return {
        "endpoints": predictor.metrics,
        "desirability_calibration": predictor.calibration,
    }


def run_step6(
    config: dict[str, Any] | None = None,
    split_seed: int = 42,
    skip_docking: bool = False,
    max_dock: int | None = None,
    force_retrain: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    cfg = config if config is not None else load_config()
    t_start = time.perf_counter()
    report: dict[str, Any] = {
        "step": 6,
        "split_seed": split_seed,
        "config_digest": {
            "initial_pool_size": int(cfg["docking"]["initial_pool_size"]),
            "total_oracle_budget": int(cfg["docking"]["total_oracle_budget"]),
            "primary_engine": str(cfg["docking"]["primary_engine"]),
            "aggregation": str(cfg["multi_objective_scoring"]["desirability"]["aggregation"]),
        },
    }

    # -- 1. ADMET safety surrogates ----------------------------------------
    if verbose:
        print("\n=== 1/4  ADMET guvenlik vekilleri ===")
    report["admet"] = ensure_admet_models(cfg, verbose=verbose)

    # -- 2. Scaffold-diverse initial pool ----------------------------------
    if verbose:
        print("\n=== 2/4  Baslangic havuzu secimi ===")
    pool = select_initial_pool(config=cfg)
    from src.data.scaffold_split import load_split

    train_df = load_split(split_seed)["train"]
    random_ref = train_df.sample(n=len(pool), random_state=split_seed)
    report["initial_pool"] = {
        "n": int(len(pool)),
        "unique_scaffolds": int(pool["scaffold"].nunique()),
        "max_molecules_per_scaffold": int(pool["scaffold"].value_counts().max()),
        "pic50_min": round(float(pool["pic50"].min()), 4),
        "pic50_median": round(float(pool["pic50"].median()), 4),
        "pic50_max": round(float(pool["pic50"].max()), 4),
        "pic50_std": round(float(pool["pic50"].std()), 4),
        "random_sampling_would_give_scaffolds": int(random_ref["scaffold"].nunique()),
        "random_sampling_largest_series": int(random_ref["scaffold"].value_counts().max()),
    }
    if verbose:
        ip = report["initial_pool"]
        print(
            f"  {ip['n']} molekul / {ip['unique_scaffolds']} iskelet "
            f"(rastgele secim {ip['random_sampling_would_give_scaffolds']} iskelet verirdi)"
        )
        print(
            f"  pIC50 {ip['pic50_min']:.2f} - {ip['pic50_max']:.2f} "
            f"(medyan {ip['pic50_median']:.2f}, std {ip['pic50_std']:.3f})"
        )

    pool_path = RESULTS_DIR / "step6_initial_pool.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pool.to_csv(pool_path, index=False)

    # -- 3. Real 3D docking of the initial pool ----------------------------
    if skip_docking:
        if verbose:
            print("\n=== 3/4  Kenetlenme ATLANDI (--skip-docking) ===")
        report["docking_campaign"] = {"skipped": True}
    else:
        if verbose:
            print("\n=== 3/4  Gercek 3B kenetlenme (kesintiye dayanikli) ===")
        items = list(zip(pool["mol_id"].astype(str), pool["smiles"].astype(str)))
        if max_dock is not None:
            items = items[: int(max_dock)]
        result = run_docking_campaign(
            items=items,
            campaign=INITIAL_CAMPAIGN,
            seed=split_seed,
            config=cfg,
            verbose=verbose,
        )
        report["docking_campaign"] = {
            "campaign": result.campaign,
            "n_requested": result.n_requested,
            "n_reused_from_ledger": result.n_reused,
            "n_newly_docked": result.n_newly_docked,
            "n_billed_this_run": result.n_billed,
            "n_failed": result.n_failed,
            "runtime_sec": result.runtime_sec,
            "ledger": result.ledger_summary,
        }

    # -- 4. Docking surrogate ----------------------------------------------
    frame = load_campaign_frame(campaign=INITIAL_CAMPAIGN, successful_only=True)
    if frame.empty:
        report["docking_surrogate"] = {"skipped": "no successful docking results yet"}
        report["runtime_sec"] = round(time.perf_counter() - t_start, 2)
        METRICS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report

    scores, score_kind = docking_score_column(frame, cfg)
    report["docking_scores"] = {
        "score_kind": score_kind,
        "n": int(len(scores)),
        "mean": round(float(scores.mean()), 4),
        "std": round(float(scores.std()), 4),
        "min": round(float(scores.min()), 4),
        "max": round(float(scores.max()), 4),
        "hinge_hbond_rate": round(float(frame["any_hinge_hbond"].astype(bool).mean()), 4),
    }

    if verbose:
        print("\n=== 4/4  Kenetlenme vekil D-MPNN egitimi ===")
    from src.models.docking_surrogate import train_docking_surrogate

    surrogate, sur_report = train_docking_surrogate(
        split_seed=split_seed,
        campaign=INITIAL_CAMPAIGN,
        config=cfg,
        force_retrain=force_retrain,
        verbose=verbose,
    )
    report["docking_surrogate"] = sur_report.to_dict()

    # -- 5. Reward-surface record + reference anchors ------------------------
    from src.models.potency_ensemble import PotencyEnsemble
    from src.scoring.admet import ADMETPredictor
    from src.scoring.multi_objective import MultiObjectiveScorer

    potency = PotencyEnsemble.load(split_seed=split_seed, config=cfg)
    scorer = MultiObjectiveScorer(
        config=cfg,
        mode="B3",
        potency=potency,
        docking_surrogate=surrogate,
        admet=ADMETPredictor.load(config=cfg),
    )
    report["reward_surface"] = scorer.describe()

    # Score the reference drug through the finished reward function. If erlotinib
    # ever comes out at zero, the scorer is broken in a way no aggregate metric
    # would reveal.
    erl_smiles = str(cfg["target"]["reference_drug_smiles"])
    erl = scorer.score([erl_smiles]).iloc[0]
    report["reference_drug_anchor"] = {
        "name": str(cfg["target"]["reference_drug_name"]),
        "smiles": erl_smiles,
        **{
            k: (round(float(erl[k]), 4) if k in erl and pd.notna(erl[k]) else None)
            for k in (
                "qed",
                "sa_score",
                "pic50_mean",
                "pic50_std",
                "pic50_lcb",
                "docking_pred",
                "admet_safety",
                "d_potency",
                "d_docking",
                "d_qed",
                "d_sa_score",
                "d_admet",
                "score",
            )
        },
        "pains": bool(erl["pains"]),
    }

    # Where the reference sits against the pool we actually docked.
    pool_scores = scorer.score(pool["smiles"].astype(str).tolist())
    valid_scores = pool_scores.loc[pool_scores["valid"].astype(bool), "score"].to_numpy()
    if valid_scores.size:
        report["reference_drug_anchor"]["percentile_vs_initial_pool"] = round(
            float((valid_scores < float(erl["score"])).mean() * 100.0), 2
        )
        report["initial_pool_reward"] = {
            "mean": round(float(valid_scores.mean()), 4),
            "median": round(float(np.median(valid_scores)), 4),
            "max": round(float(valid_scores.max()), 4),
            "n_scored": int(valid_scores.size),
        }
    pool_scores.to_csv(RESULTS_DIR / "step6_initial_pool_scored.csv", index=False)

    surrogate.release_gpu()
    potency.release_gpu()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report["ledger"] = OracleLedger.load().summary(cfg)
    report["runtime_sec"] = round(time.perf_counter() - t_start, 2)
    METRICS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if verbose:
        print(f"\nRapor yazildi: {METRICS_PATH}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--skip-docking", action="store_true")
    parser.add_argument("--max-dock", type=int, default=None)
    parser.add_argument("--no-retrain", action="store_true")
    args = parser.parse_args()

    run_step6(
        split_seed=args.split_seed,
        skip_docking=args.skip_docking,
        max_dock=args.max_dock,
        force_retrain=not args.no_retrain,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
