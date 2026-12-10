"""The Step 10 publication figure: what each component of the system buys.

Six panels, two questions. The top row is the B0-B4 ablation - does adding the
generator, then the multi-objective reward, then the uncertainty penalty, then
active learning actually improve the molecules? The bottom row is the LCB
sensitivity sweep - how hard does beta have to push before it helps or hurts?

Error bars are sample std across seeds and are drawn only where more than one
seed completed; a bar with no whisker is a single run and must not be read as a
tight one. Every value is read back from the metrics file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.ablation.report import (
    FIGURE_PATH,
    METRICS_PATH,
    ablation_table,
    arms_frame,
    beta_table,
    load_payload,
)
from src.utils.config import load_config
from src.utils.paths import ensure_ascii_dir, sync_from_ascii

# Validated categorical slots 1-3 (all-pairs safe in light mode).
SERIES_1 = "#257de0"
SERIES_2 = "#f47230"
SERIES_3 = "#00b894"
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#dcdcdc"
REF = "#9c9c9c"

ABLATION_ORDER = ["B0", "B1", "B2", "B3", "B4"]
ABLATION_LABEL = {
    "B0": "B0\nvirtual screen",
    "B1": "B1\nnaive RL",
    "B2": "B2\n+ multi-obj",
    "B3": "B3\n+ LCB",
    "B4": "B4\n+ active learn",
}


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
    ax.grid(True, axis=axis, color=GRID, linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _series(table: pd.DataFrame, index_col: str, key: str) -> tuple[list, np.ndarray, np.ndarray]:
    """Ordered (labels, means, stds) for one metric, NaN std where n_seeds == 1."""
    if table.empty or f"{key}__mean" not in table.columns:
        return [], np.array([]), np.array([])
    frame = table.copy()
    if index_col == "ablation":
        frame["__order"] = frame["ablation"].map(
            {a: i for i, a in enumerate(ABLATION_ORDER)}
        )
        frame = frame.sort_values("__order")
    else:
        frame = frame.sort_values(index_col)
    labels = frame[index_col].tolist()
    mean = pd.to_numeric(frame[f"{key}__mean"], errors="coerce").to_numpy(dtype=float)
    std = pd.to_numeric(frame[f"{key}__std"], errors="coerce").to_numpy(dtype=float)
    return labels, mean, std


def _no_data(ax: plt.Axes) -> None:
    """Say so, loudly, when a panel has nothing to draw.

    An empty axis with a tidy 0-1 scale looks like a measured result of zero.
    If a beta arm ever fails, the panel must announce the hole rather than
    quietly render a plausible-looking blank.
    """
    ax.text(
        0.5,
        0.5,
        "no completed arms for this panel",
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=9,
        color=INK_SOFT,
        style="italic",
    )


def _bar(
    ax: plt.Axes,
    labels: list,
    mean: np.ndarray,
    std: np.ndarray,
    color: str | list[str],
    fmt: str = "{:.3f}",
    pct: bool = False,
) -> None:
    if len(mean) == 0:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return
    vals = mean * 100.0 if pct else mean
    # NaN, not 0.0: a single-seed cell has an UNKNOWN spread, not a measured
    # spread of zero. Matplotlib omits the bar for a NaN entry, so the reader
    # sees no cap rather than a cap that silently claims perfect agreement.
    errs = np.where(np.isfinite(std), std * (100.0 if pct else 1.0), np.nan)
    x = np.arange(len(vals))
    ax.bar(
        x,
        vals,
        0.58,
        color=color,
        yerr=errs,
        capsize=3,
        error_kw={"ecolor": INK_SOFT, "elinewidth": 1.2},
    )
    span = float(np.nanmax(np.abs(vals))) or 1.0
    for xi, (v, e) in enumerate(zip(vals, errs)):
        if not np.isfinite(v):
            continue
        off = (e if np.isfinite(e) else 0.0) + 0.035 * span
        ax.text(xi, v + off if v >= 0 else v - off, fmt.format(v), ha="center", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)


def render_step10_figure(
    metrics_path: Path | None = None,
    dest_png: Path | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    cfg = config if config is not None else load_config()
    payload = load_payload(metrics_path)
    abl = ablation_table(payload, cfg)
    bet = beta_table(payload)
    per_arm = arms_frame(payload)

    out_path = Path(dest_png) if dest_png is not None else FIGURE_PATH
    work = ensure_ascii_dir("figures")
    staged = work / out_path.name

    _style()
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.4), dpi=200)

    abl_labels = [ABLATION_LABEL.get(a, str(a)) for a in _series(abl, "ablation", "qed_mean")[0]]
    abl_colors = [REF] + [SERIES_1] * 4

    # -- A: realised docking quality ----------------------------------------
    ax = axes[0, 0]
    _, m, s = _series(abl, "ablation", "mode1_cnn_affinity_mean")
    _bar(ax, abl_labels, m, s, abl_colors[: len(m)])
    ax.set_ylabel("GNINA CNNaffinity, Top-K mean (higher better)")
    ax.set_title("A. Realised 3D docking quality")
    if len(m):
        ax.set_ylim(0, float(np.nanmax(m)) * 1.25)
    _recess(ax)

    # -- B: physical + biological validity ----------------------------------
    ax = axes[0, 1]
    # Denominator is the arm's Top-K, not the poses it managed to produce:
    # a ligand RDKit cannot embed in 3D is not a physically valid proposal, and
    # letting it leave the denominator flatters the arm that made it.
    labels, emb, emb_s = _series(abl, "ablation", "dockable_rate")
    _, pb, pb_s = _series(abl, "ablation", "topk_posebusters_all_pass_rate")
    _, plf, plf_s = _series(abl, "ablation", "topk_prolif_met769_hbond_rate")
    x = np.arange(len(pb))
    w = 0.26
    if len(pb):
        ax.bar(x - w - 0.01, emb * 100, w, color=SERIES_3, yerr=emb_s * 100,
               capsize=3, error_kw={"ecolor": INK_SOFT, "elinewidth": 1.2},
               label="Embeddable in 3D")
        ax.bar(x, pb * 100, w, color=SERIES_1, yerr=pb_s * 100,
               capsize=3, error_kw={"ecolor": INK_SOFT, "elinewidth": 1.2},
               label="PoseBusters (all checks)")
        ax.bar(x + w + 0.01, plf * 100, w, color=SERIES_2, yerr=plf_s * 100,
               capsize=3, error_kw={"ecolor": INK_SOFT, "elinewidth": 1.2},
               label="ProLIF MET769 H-bond")
        # Offset by the error bar as well: a value label that lands on its own
        # cap is unreadable exactly where the spread matters most.
        for xs, vs, es in (
            (x - w - 0.01, emb, emb_s), (x, pb, pb_s), (x + w + 0.01, plf, plf_s)
        ):
            for xi, v, e in zip(xs, vs * 100, np.nan_to_num(es) * 100):
                ax.text(xi, v + e + 2.0, f"{v:.0f}", ha="center", fontsize=6.6, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(abl_labels)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Share of the arm's Top-K (%)")
    ax.set_title("B. What survives physics, out of what was proposed")
    ax.legend(loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    _recess(ax)

    # -- C: reward hacking ---------------------------------------------------
    ax = axes[0, 2]
    _, rh, rh_s = _series(abl, "ablation", "reward_hacking_joint_rate_mode1")
    _bar(ax, abl_labels, rh, rh_s, abl_colors[: len(rh)], fmt="{:.0f}", pct=True)
    ax.set_ylabel("Top-K flagged as reward hacking (%)")
    ax.set_title(
        "C. Predicted potent, physically weak\n"
        f"(pIC50 > {cfg['validation']['reward_hacking_pred_pic50_min']:g} and "
        f"Vina > {cfg['validation']['reward_hacking_failed_vina_min_kcal']:g})"
    )
    if len(rh):
        reach = float(np.nanmax(rh * 100 + np.nan_to_num(rh_s) * 100))
        ax.set_ylim(0, max(10.0, reach * 1.22))
    _recess(ax)

    # -- D: novelty and chemotype breadth ------------------------------------
    ax = axes[1, 0]
    _, nov, nov_s = _series(abl, "ablation", "novelty_rate")
    _, fv, fv_s = _series(abl, "ablation", "topk_fully_validated_novel_rate")
    x = np.arange(len(nov))
    if len(nov):
        ax.bar(x - w / 2 - 0.01, nov * 100, w, color=SERIES_1, yerr=nov_s * 100,
               capsize=3, error_kw={"ecolor": INK_SOFT, "elinewidth": 1.2},
               label=f"Novel (Tanimoto < {cfg['validation']['novelty_max_tanimoto']:g})")
        ax.bar(x + w / 2 + 0.01, fv * 100, w, color=SERIES_3, yerr=fv_s * 100,
               capsize=3, error_kw={"ecolor": INK_SOFT, "elinewidth": 1.2},
               label="Fully validated AND novel")
        for xi, (a, b, ae, be) in enumerate(
            zip(nov, fv, np.nan_to_num(nov_s), np.nan_to_num(fv_s))
        ):
            ax.text(xi - w / 2 - 0.01, a * 100 + ae * 100 + 3, f"{a*100:.0f}",
                    ha="center", fontsize=7.5, color=INK)
            ax.text(xi + w / 2 + 0.01, b * 100 + be * 100 + 3, f"{b*100:.0f}",
                    ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(abl_labels)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Top-K (%)")
    ax.set_title("D. Novelty, and how much of it survives validation")
    ax.legend(loc="upper center", ncol=3, fontsize=6.8, bbox_to_anchor=(0.5, 1.0))
    _recess(ax)

    # -- E: beta sweep, the thing LCB is supposed to suppress ----------------
    ax = axes[1, 1]
    blabels, brh, brh_s = _series(bet, "beta", "reward_hacking_joint_rate_mode1")
    xb = np.arange(len(blabels))
    if len(brh):
        ax.errorbar(
            xb, brh * 100, yerr=brh_s * 100, color=SERIES_2,
            linewidth=2.0, marker="o", markersize=8, capsize=3, ecolor=INK_SOFT,
        )
        for xi, v, e in zip(xb, brh * 100, np.nan_to_num(brh_s * 100)):
            ax.text(xi, v + e + 1.6, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    else:
        _no_data(ax)
    ax.set_xticks(xb)
    ax.set_xticklabels([f"β = {b:g}" for b in blabels])
    ax.set_ylabel("Top-K flagged as reward hacking (%)")
    ax.set_title("E. LCB sensitivity: does β suppress reward hacking?")
    _recess(ax)

    # -- F: beta sweep, what it actually trades ------------------------------
    ax = axes[1, 2]
    _, bcnn, bcnn_s = _series(bet, "beta", "mode1_cnn_affinity_mean")
    _, bnov, bnov_s = _series(bet, "beta", "novelty_rate")
    if len(bcnn):
        ax.errorbar(
            xb, bcnn, yerr=bcnn_s, color=SERIES_1,
            linewidth=2.0, marker="o", markersize=8, capsize=3, ecolor=INK_SOFT,
            label="GNINA CNNaffinity (left)",
        )
        for xi, v, e in zip(xb, bcnn, np.nan_to_num(bcnn_s)):
            ax.text(xi, v + e + 0.045, f"{v:.2f}", ha="center", fontsize=8, color=SERIES_1)
        ax2 = ax.twinx()
        ax2.errorbar(
            xb, bnov * 100, yerr=bnov_s * 100, color=SERIES_2,
            linewidth=2.0, marker="s", markersize=7, capsize=3, ecolor=INK_SOFT,
            linestyle="--", label="Novelty (right)",
        )
        for xi, v, e in zip(xb, bnov * 100, np.nan_to_num(bnov_s * 100)):
            ax2.text(xi, v - e - 7.0, f"{v:.0f}", ha="center", fontsize=8, color=SERIES_2)
        ax2.set_ylabel("Novel (Tanimoto < 0.4), %", color=SERIES_2)
        ax2.tick_params(axis="y", labelcolor=SERIES_2, labelsize=7)
        ax2.set_ylim(0, 118)
        # The left series' top label sits above its own error cap; without
        # headroom it is drawn over the panel title.
        _lo = float(np.nanmin(bcnn - np.nan_to_num(bcnn_s)))
        _hi = float(np.nanmax(bcnn + np.nan_to_num(bcnn_s)))
        _pad = max(0.08, (_hi - _lo) * 0.22)
        ax.set_ylim(_lo - _pad * 0.6, _hi + _pad)
        ax2.grid(False)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower left", ncol=1, fontsize=6.8)
    else:
        _no_data(ax)
    ax.set_xticks(xb)
    ax.set_xticklabels([f"β = {b:g}" for b in blabels])
    ax.set_ylabel("GNINA CNNaffinity, Top-K mean", color=SERIES_1)
    ax.tick_params(axis="y", labelcolor=SERIES_1)
    ax.set_title("F. LCB sensitivity: β buys affinity and spends novelty")
    _recess(ax)

    n_arms = int(len(per_arm))
    n_seeds = sorted({int(s) for s in per_arm["seed"].dropna()}) if n_arms else []
    fig.suptitle(
        f"Phase 6A: ablation matrix B0-B4 x seeds {n_seeds} and LCB β sweep - "
        f"{n_arms} arms, Top-{payload.get('top_k')} evaluated by real GNINA, "
        f"PoseBusters and ProLIF (error bars: sample std across seeds)",
        fontsize=11.5,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(str(staged), bbox_inches="tight")
    plt.close(fig)
    return sync_from_ascii(staged, out_path)


def main() -> int:
    path = render_step10_figure()
    print(f"Figure written: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
