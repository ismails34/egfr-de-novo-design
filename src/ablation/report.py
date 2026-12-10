"""Publication tables and the Step 10 figure, aggregated across seeds.

Everything here reads `results/step10_ablation_metrics.json` and nothing else,
so a table can never disagree with the run it describes. Aggregation is always
`mean +/- sample std` across the seeds that actually completed, and `n_seeds` is
carried next to every number: a cell summarising one seed and a cell summarising
three must not look alike in the final report.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.utils.config import load_config
from src.utils.paths import RESULTS_DIR

METRICS_PATH: Path = RESULTS_DIR / "step10_ablation_metrics.json"
TABLE_DIR: Path = RESULTS_DIR
FIGURE_PATH: Path = RESULTS_DIR / "figures" / "step10_ablation.png"

# (json key, short label, higher_is_better, decimals)
HEADLINE_METRICS: list[tuple[str, str, bool | None, int]] = [
    ("mode1_cnn_affinity_mean", "GNINA CNNaff", True, 3),
    ("mode1_vina_kcal_mean", "Vina kcal/mol", False, 3),
    ("dockable_rate", "3D-embeddable", True, 3),
    ("topk_posebusters_all_pass_rate", "PoseBusters (of Top-K)", True, 3),
    ("topk_prolif_met769_hbond_rate", "ProLIF MET769 (of Top-K)", True, 3),
    ("posebusters_all_pass_rate", "PoseBusters (of posed)", True, 3),
    ("prolif_met769_hbond_rate", "ProLIF MET769 (of posed)", True, 3),
    ("novelty_rate", "Novelty", True, 3),
    ("reward_hacking_joint_rate_mode1", "Reward hacking", False, 3),
    # The flag above fires on (predicted pIC50 > cut) AND (weak Vina). The two
    # columns below separate its halves, so a reader can tell an arm whose
    # potency model was exploited from one whose docking merely disagrees across
    # engines. `pic50_mean_pred` is the blunter tell: an arm claiming a mean
    # pIC50 far above anything in ChEMBL has left the ensemble's support, and
    # that is visible without reference to any docking score at all.
    ("high_potency_pred_gt8_rate", "Predicted pIC50 > cut", None, 3),
    ("pic50_mean_pred", "Predicted pIC50 (mean)", None, 3),
    # Mode 1 is the pose the engine ranks first; this re-tests the flag against
    # the BEST of the engine's poses, so a hacking rate that survives here is
    # not an artefact of pose ranking.
    ("reward_hacking_joint_rate_best_vina", "Reward hacking (best pose)", False, 3),
    # Poses whose PoseBusters check was cut off by the Step 10 time cap. They
    # are scored as failures, so a non-zero value here means the arm's physical
    # validity is reported pessimistically rather than left unknown.
    ("posebusters_timeout_rate", "PoseBusters timed out", False, 3),
    ("topk_fully_validated_novel_rate", "Fully validated (of Top-K)", True, 3),
    ("fully_validated_novel_rate", "Fully validated (of posed)", True, 3),
    ("qed_mean", "QED", True, 3),
    ("sa_score_mean", "SA score", False, 3),
    ("int_div_1", "Internal diversity", True, 3),
    ("n_butina_clusters_0p4", "Butina chemotypes", True, 1),
    ("poly_nitrile_ge2_rate", "Poly-nitrile", False, 3),
]


def load_payload(metrics_path: Path | None = None) -> dict[str, Any]:
    path = Path(metrics_path or METRICS_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"No ablation metrics at {path}. Run `uv run python -m src.ablation.runner` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _topk_size(arm_id: str, val: dict[str, Any]) -> int:
    """How many molecules the arm actually proposed.

    Recorded with the arm from now on. Arms validated before that is read back
    off their own `topk.csv`, so no run has to be repeated to be scored on the
    right denominator.
    """
    recorded = val.get("n_topk")
    if recorded:
        return int(recorded)
    # Deferred: `runner` owns the layout constants, and importing it at module
    # load would make a table depend on the orchestrator being importable.
    from src.ablation.runner import ARM_DIR

    csv = ARM_DIR / str(arm_id) / "topk.csv"
    if csv.exists():
        return int(len(pd.read_csv(csv)))
    return int(val.get("n_poses", 0))


def _add_topk_denominated_rates(row: dict[str, Any], val: dict[str, Any]) -> None:
    """Re-base validity rates on the arm's proposals, not on its survivors.

    A molecule RDKit cannot embed in 3D has no pose, so it never reaches
    PoseBusters and silently leaves the denominator. That rewards exactly the
    failure mode the ablation exists to expose: the arm whose proposals are
    least physical loses the most evidence against itself. Both framings are
    kept, because "of the poses we got" is still the right denominator for
    asking how good those poses were.
    """
    n_topk = int(row.get("n_topk") or 0)
    n_poses = int(val.get("n_poses") or 0)
    row["dockable_rate"] = round(n_poses / n_topk, 4) if n_topk else np.nan
    for src, dst in (
        ("posebusters_all_pass_rate", "topk_posebusters_all_pass_rate"),
        ("prolif_met769_hbond_rate", "topk_prolif_met769_hbond_rate"),
        ("fully_validated_novel_rate", "topk_fully_validated_novel_rate"),
    ):
        raw = val.get(src)
        row[dst] = (
            round(float(raw) * n_poses / n_topk, 4)
            if (raw is not None and n_topk)
            else np.nan
        )


def arms_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """One row per completed arm, flattening the validation payload."""
    rows: list[dict[str, Any]] = []
    for arm_id, entry in payload.get("arms", {}).items():
        arm = entry.get("arm", {})
        val = entry.get("validation") or {}
        dock = entry.get("docking") or {}
        row: dict[str, Any] = {
            "arm_id": arm_id,
            "ablation": arm.get("ablation"),
            "seed": arm.get("seed"),
            "beta": arm.get("beta"),
            "in_beta_sweep": bool(arm.get("in_beta_sweep", False)),
            "n_poses": val.get("n_poses", 0),
            "n_billed": (dock.get("arm_budget") or {}).get("billed_calls"),
            "n_reused": dock.get("n_reused_from_other_runs"),
            "wall_time_sec": entry.get("wall_time_sec"),
        }
        row["n_topk"] = _topk_size(arm_id, val)
        for key, _label, _hib, _dp in HEADLINE_METRICS:
            row[key] = val.get(key, np.nan)
        _add_topk_denominated_rates(row, val)
        rows.append(row)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["ablation", "beta", "seed"]).reset_index(drop=True)
    return frame


def _agg(group: pd.DataFrame, key: str, decimals: int) -> dict[str, Any]:
    vals = pd.to_numeric(group[key], errors="coerce").dropna().to_numpy()
    if vals.size == 0:
        return {"mean": np.nan, "std": np.nan, "n": 0, "text": "-"}
    mean = float(np.mean(vals))
    # Sample std (ddof=1): with n seeds we are estimating the spread of the
    # procedure, not describing these n runs as the whole population.
    std = float(np.std(vals, ddof=1)) if vals.size > 1 else float("nan")
    text = (
        f"{mean:.{decimals}f}"
        if vals.size == 1
        else f"{mean:.{decimals}f} ± {std:.{decimals}f}"
    )
    return {"mean": mean, "std": std, "n": int(vals.size), "text": text}


def aggregate(
    frame: pd.DataFrame,
    by: Sequence[str],
    metrics: Sequence[tuple[str, str, bool | None, int]] | None = None,
) -> pd.DataFrame:
    """Mean +/- sample std across seeds, grouped by `by`."""
    use = list(metrics or HEADLINE_METRICS)
    out: list[dict[str, Any]] = []
    if frame.empty:
        return pd.DataFrame()
    for keys, group in frame.groupby(list(by), dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row: dict[str, Any] = dict(zip(by, keys))
        row["n_seeds"] = int(group["seed"].nunique())
        row["n_poses_total"] = int(pd.to_numeric(group["n_poses"], errors="coerce").sum())
        for key, label, _hib, dp in use:
            stats = _agg(group, key, dp)
            row[f"{label}"] = stats["text"]
            row[f"{key}__mean"] = stats["mean"]
            row[f"{key}__std"] = stats["std"]
        out.append(row)
    return pd.DataFrame(out)


def ablation_table(
    payload: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    metrics_path: Path | None = None,
) -> pd.DataFrame:
    """The B0-B4 matrix, one row per ablation, aggregated over seeds."""
    cfg = config if config is not None else load_config()
    data = payload if payload is not None else load_payload(metrics_path)
    frame = arms_frame(data)
    if frame.empty:
        return frame
    default_beta = float(cfg["potency_surrogate"]["lcb_default_beta"])
    # The sweep's non-default beta points are a separate experiment; folding them
    # into the B3 row would silently average four different rewards together.
    keep = frame["beta"].isna() | (frame["beta"] == default_beta)
    return aggregate(frame[keep], by=["ablation"])


def beta_table(
    payload: dict[str, Any] | None = None,
    metrics_path: Path | None = None,
) -> pd.DataFrame:
    """The LCB sensitivity sweep, one row per beta, aggregated over seeds."""
    data = payload if payload is not None else load_payload(metrics_path)
    frame = arms_frame(data)
    if frame.empty:
        return frame
    return aggregate(frame[frame["in_beta_sweep"]], by=["beta"])


def to_markdown(table: pd.DataFrame, index_col: str) -> str:
    """A narrow markdown table: identity, n_seeds, then the labelled columns."""
    if table.empty:
        return "_(no completed arms)_\n"
    labels = [label for _k, label, _h, _d in HEADLINE_METRICS if label in table.columns]
    cols = [index_col, "n_seeds"] + labels
    sub = table[cols].copy()
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    rule = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, rule]
    for _, row in sub.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def write_tables(
    payload: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    metrics_path: Path | None = None,
    dest_dir: Path | None = None,
) -> dict[str, Path]:
    cfg = config if config is not None else load_config()
    data = payload if payload is not None else load_payload(metrics_path)
    out = Path(dest_dir or TABLE_DIR)
    out.mkdir(parents=True, exist_ok=True)

    abl = ablation_table(data, cfg)
    bet = beta_table(data)
    per_arm = arms_frame(data)

    paths = {
        "ablation_csv": out / "step10_ablation_table.csv",
        "beta_csv": out / "step10_beta_sensitivity.csv",
        "per_arm_csv": out / "step10_per_arm_metrics.csv",
        "markdown": out / "step10_ablation_tables.md",
    }
    abl.to_csv(paths["ablation_csv"], index=False, encoding="utf-8")
    bet.to_csv(paths["beta_csv"], index=False, encoding="utf-8")
    per_arm.to_csv(paths["per_arm_csv"], index=False, encoding="utf-8")
    paths["markdown"].write_text(
        "# Step 10 - Ablation matrix (mean ± sample std across seeds)\n\n"
        "## B0-B4 ablation\n\n"
        + to_markdown(abl, "ablation")
        + "\n## LCB beta sensitivity (B3)\n\n"
        + to_markdown(bet, "beta"),
        encoding="utf-8",
    )
    return paths
