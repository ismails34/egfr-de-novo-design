"""Publication figure for Phase 4 - what the 600 active-learning oracle calls bought.

The figure exists to make one result legible: the docking surrogate trained on
400 ChEMBL molecules was WRONG about generated chemistry, the generator found
that blind spot immediately, and three rounds of real labels closed it. Panel A
is the headline (predicted vs. realised); the rest is the evidence that the
correction is real (B, C) and the caveat that it is not complete (E, F).

Every number is read back from `results/step8_active_learning_metrics.json` and
the oracle ledger - nothing here is transcribed by hand, so the figure cannot
drift away from the run it claims to describe.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src.docking.campaign import OracleLedger
from src.utils.config import load_config
from src.utils.paths import RESULTS_DIR, ensure_ascii_dir, sync_from_ascii

# Validated categorical slots 1-2 of the project palette (adjacent pairlist:
# CVD dE 26.6, normal-vision dE 35.2 - both clear of the floors). Orange sits
# below 3:1 against white, so every orange mark carries a visible value label.
SERIES_1 = "#257de0"  # blue - what the surrogate believed
SERIES_2 = "#f47230"  # orange - what GNINA actually reported
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#dcdcdc"
REF_SET = "#9c9c9c"  # the ChEMBL initial pool: a reference set, not an AL round

METRICS_PATH = RESULTS_DIR / "step8_active_learning_metrics.json"
FIGURE_PATH = RESULTS_DIR / "figures" / "step8_active_learning.png"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "text.color": INK,
            "xtick.color": INK_SOFT,
            "ytick.color": INK_SOFT,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _recess(ax: plt.Axes, axis: str = "y") -> None:
    """Push grid and spines behind the data, where they belong."""
    ax.grid(True, axis=axis, color=GRID, linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _ledger_sets() -> dict[str, list[dict[str, Any]]]:
    """Per-campaign successful oracle records, in chronological campaign order."""
    ledger = OracleLedger.load()
    out: dict[str, list[dict[str, Any]]] = {}
    for rec in ledger.records:
        if not rec.get("success"):
            continue
        out.setdefault(str(rec.get("campaign")), []).append(rec)
    order = ["initial_pool"] + sorted(k for k in out if k.startswith("al_round"))
    return {k: out[k] for k in order if k in out}


def save_step8_figure(
    metrics_path: Path | None = None,
    dest_png: Path | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    """Render the 6-panel Phase 4 summary and return the project-side PNG path."""
    cfg = config if config is not None else load_config()
    metrics = json.loads(
        Path(metrics_path or METRICS_PATH).read_text(encoding="utf-8")
    )
    out_path = Path(dest_png) if dest_png is not None else FIGURE_PATH
    work = ensure_ascii_dir("figures")
    staged = work / out_path.name

    rounds = metrics["rounds"]
    base = metrics["baseline_round0"]
    sets = _ledger_sets()

    labels = ["Initial pool\n(ChEMBL, 400)"] + [
        f"Round {r['round_idx']}\n(generated, 200)" for r in rounds
    ]
    set_keys = list(sets.keys())
    colors = [REF_SET] + [SERIES_1] * len(rounds)

    _style()
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2), dpi=200)

    # ---------------------------------------------------------------- Panel A
    # The optimism gap. Two series of the same quantity (GNINA CNNaffinity) on
    # one axis - the whole point is that they are directly comparable.
    ax = axes[0, 0]
    x = np.arange(len(rounds))
    pred = np.array([r["rl"]["top50_docking_pred_mean"] for r in rounds])
    real = np.array([r["real_docking"]["mean"] for r in rounds])
    w = 0.36
    # A 2px surface gap between adjacent bars: the 0.02 inset on each side.
    ax.bar(x - w / 2 - 0.01, pred, w, color=SERIES_1, label="Surrogate belief (Top-50 mean)")
    ax.bar(x + w / 2 + 0.01, real, w, color=SERIES_2, label="Real GNINA (batch mean)")
    for xi, (p, q) in enumerate(zip(pred, real)):
        ax.text(xi - w / 2 - 0.01, p + 0.08, f"{p:.2f}", ha="center", fontsize=8, color=INK)
        ax.text(xi + w / 2 + 0.01, q + 0.08, f"{q:.2f}", ha="center", fontsize=8, color=INK)
        ax.text(
            xi,
            max(p, q) + 0.62,
            f"gap {q - p:+.2f}",
            ha="center",
            fontsize=8.5,
            color=INK,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"Round {r['round_idx']}" for r in rounds])
    ax.set_ylabel("GNINA CNNaffinity (pK-like, higher better)")
    # Headroom for the gap callouts AND the legend, so neither lands on a bar.
    ax.set_ylim(0, max(pred.max(), real.max()) + 2.9)
    ax.set_title("A. The surrogate's optimism closes with real labels")
    ax.legend(loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    _recess(ax)

    # ---------------------------------------------------------------- Panel B
    # Real distributions, not summary stats: all 996 successful oracle calls.
    ax = axes[0, 1]
    data = [[r["best_cnn_affinity"] for r in sets[k]] for k in set_keys]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": "white", "linewidth": 1.6})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_edgecolor(c)
    for key in ("whiskers", "caps"):
        for art in bp[key]:
            art.set_color(INK_SOFT)
    for fl in bp["fliers"]:
        fl.set(marker="o", markersize=2.5, markerfacecolor=INK_SOFT, markeredgecolor="none", alpha=0.5)
    ax.set_xticklabels(labels)
    ax.set_ylabel("GNINA CNNaffinity (higher better)")
    ax.set_title("B. Realised docking quality per oracle batch")
    _recess(ax)

    # ---------------------------------------------------------------- Panel C
    ax = axes[0, 2]
    hinge = np.array(
        [100.0 * np.mean([bool(r["any_hinge_hbond"]) for r in sets[k]]) for k in set_keys]
    )
    ax.bar(np.arange(len(hinge)), hinge, 0.58, color=colors)
    for xi, v in enumerate(hinge):
        ax.text(xi, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(np.arange(len(hinge)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel(
        f"Poses with a {cfg['target']['hinge_residue_pdb_1m17']} hinge H-bond (%)"
    )
    ax.set_title("C. Round 1 lost the hinge contact; the oracle taught it back")
    _recess(ax)

    # ---------------------------------------------------------------- Panel D
    # The honest comparison: a test set that does NOT grow between rounds.
    ax = axes[1, 0]
    fixed = [base["fixed_round0_test"]] + [r["fixed_round0_test"] for r in rounds]
    xs = np.arange(len(fixed))
    rmse = np.array([f["rmse"] for f in fixed])
    trivial = float(base["fixed_round0_test"]["trivial_rmse_on_this_set"])
    ax.axhline(
        trivial,
        color=INK_SOFT,
        linewidth=1.6,
        linestyle="--",
        label=f"Predict-the-mean baseline ({trivial:.3f})",
    )
    ax.plot(xs, rmse, color=SERIES_1, linewidth=2.0, marker="o", markersize=8, label="Docking surrogate")
    for xi, v in zip(xs, rmse):
        ax.text(xi, v + 0.022, f"{v:.3f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Round 0\n(Phase 2B)"] + [f"Round {r['round_idx']}" for r in rounds])
    ax.set_ylim(0, trivial * 1.25)
    ax.set_ylabel(f"RMSE on the fixed {base['n_fixed_test_molecules']} held-out ChEMBL molecules")
    ax.set_title("D. On a frozen in-distribution test set the gain is modest")
    ax.legend(loc="lower left", fontsize=8)
    _recess(ax)

    # ---------------------------------------------------------------- Panel E
    ax = axes[1, 1]
    vina = np.array([np.mean([r["best_vina_affinity_kcal"] for r in sets[k]]) for k in set_keys])
    ax.bar(np.arange(len(vina)), vina, 0.58, color=colors)
    ref_vina = float(
        json.loads(
            (RESULTS_DIR / "step6_gnina_redocking_validation.json").read_text(encoding="utf-8")
        )["mean_best_affinity_kcal"]
    )
    ax.axhline(ref_vina, color=SERIES_2, linewidth=1.8, linestyle="--")
    ax.text(
        len(vina) - 0.45,
        ref_vina - 0.42,
        f"Erlotinib redock {ref_vina:.2f}",
        ha="right",
        fontsize=8,
        color=INK,
    )
    for xi, v in enumerate(vina):
        ax.text(xi, v - 0.35, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(np.arange(len(vina)))
    ax.set_xticklabels(labels)
    ax.set_ylim(min(vina.min(), ref_vina) - 1.4, 0)
    ax.set_ylabel("Vina affinity (kcal/mol, lower better)")
    ax.set_title("E. The physics term never recovers - the reward never saw it")
    _recess(ax)

    # ---------------------------------------------------------------- Panel F
    ax = axes[1, 2]
    rho = []
    for k in set_keys:
        a = [r["best_cnn_affinity"] for r in sets[k]]
        v = [-r["best_vina_affinity_kcal"] for r in sets[k]]
        rho.append(float(spearmanr(a, v).statistic))
    rho_arr = np.array(rho)
    ax.bar(np.arange(len(rho_arr)), rho_arr, 0.58, color=colors)
    for xi, v in enumerate(rho_arr):
        ax.text(xi, v + 0.015, f"{v:+.3f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(np.arange(len(rho_arr)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(0.62, rho_arr.max() + 0.12))
    ax.set_ylabel("Spearman rho (CNNaffinity vs. -Vina)")
    ax.set_title("F. CNN and physics rankings drift apart as RL proceeds")
    _recess(ax)

    budget = metrics["budget"]
    fig.suptitle(
        f"Phase 4 (B4): 3-round active learning, seed {metrics['seed']} - "
        f"{budget['billed_calls']}/{budget['total_budget']} real GNINA calls spent, "
        f"{budget['remaining']} remaining",
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(str(staged), bbox_inches="tight")
    plt.close(fig)
    return sync_from_ascii(staged, out_path)


def main() -> int:
    path = save_step8_figure()
    print(f"Figure written: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
