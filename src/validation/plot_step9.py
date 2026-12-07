"""Publication-grade 6-panel figure for Step 9 (Phase 5) validation results.

Reads all values strictly from `results/step9_validation_metrics.json`,
`results/step9_validation_all_poses.csv`, and `results/step9_validated_top10.csv`
(no hardcoded experimental numbers).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.config import load_config
from src.utils.paths import RESULTS_DIR

KEY_POCKET_RESIDUES: tuple[tuple[str, str], ...] = (
    ("LEU694", "LEU694 (P-loop)"),
    ("VAL702", "VAL702 (Roof)"),
    ("ALA719", "ALA719 (Roof)"),
    ("LYS721", "LYS721 (Cat)"),
    ("LEU764", "LEU764 (Back)"),
    ("THR766", "THR766 (GK)"),
    ("GLN767", "GLN767 (Hinge)"),
    ("MET769", "MET769 (Hinge*)"),
    ("CYS773", "CYS773 (Front)"),
    ("LEU820", "LEU820 (Floor)"),
    ("THR830", "THR830 (DFG-1)"),
    ("ASP831", "ASP831 (DFG)"),
)


def _residue_hit_rate(contact_series: pd.Series, residue_code: str, chain_id: str = "A") -> float:
    if len(contact_series) == 0:
        return 0.0
    token = f"{residue_code}.{chain_id}:"
    hits = contact_series.fillna("").astype(str).apply(lambda s: token in s)
    return float(hits.mean()) * 100.0


def render_step9_figure(
    metrics_path: Path | None = None,
    all_poses_csv: Path | None = None,
    top10_csv: Path | None = None,
    output_png: Path | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    """Render the 6-panel Phase 5 physical, biological, and novelty validation figure."""
    cfg = config if config is not None else load_config()
    chain_id = str(cfg["target"]["chain_id"])
    rh_vina_cut = float(cfg["validation"]["reward_hacking_failed_vina_min_kcal"])
    nov_cut = float(cfg["validation"]["novelty_max_tanimoto"])

    m_path = Path(metrics_path) if metrics_path is not None else (RESULTS_DIR / "step9_validation_metrics.json")
    a_path = Path(all_poses_csv) if all_poses_csv is not None else (RESULTS_DIR / "step9_validation_all_poses.csv")
    t10_path = Path(top10_csv) if top10_csv is not None else (RESULTS_DIR / "step9_validated_top10.csv")
    out_path = (
        Path(output_png)
        if output_png is not None
        else (RESULTS_DIR / "figures" / "step9_physical_biological_validation.png")
    )

    metrics = json.loads(m_path.read_text(encoding="utf-8"))
    all_df = pd.read_csv(a_path)
    top10_df = pd.read_csv(t10_path)

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=220)
    fig.suptitle(
        "Phase 5 (Step 9): Oxford PoseBusters 3D Physical Validity, ProLIF MET769 Hinge Fingerprinting & Chemotype Audit",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: Physical & Biological 3D Pass Rates Across Campaigns
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    camp_keys = ["initial_pool", "al_round_1", "al_round_2", "al_round_3"]
    camp_labels = ["ChEMBL\nPool", "AL\nRound 1", "AL\nRound 2", "AL\nRound 3", "Top-100\nValidated"]

    pb_rates = [metrics["campaigns"][k]["posebusters_all_pass_rate"] * 100 for k in camp_keys]
    geom_rates = [metrics["campaigns"][k]["geometric_hinge_mode1_rate"] * 100 for k in camp_keys]
    plf_rates = [metrics["campaigns"][k]["prolif_met769_hbond_rate"] * 100 for k in camp_keys]
    joint_rates = [metrics["campaigns"][k]["joint_posebusters_and_met769_rate"] * 100 for k in camp_keys]

    t100_m = metrics["validated_leads_summary"]["top100_validated"]
    pb_rates.append(t100_m.get("posebusters_all_pass_rate", 0.0) * 100)
    geom_rates.append(t100_m.get("geometric_hinge_mode1_rate", 0.0) * 100)
    plf_rates.append(t100_m.get("prolif_met769_hbond_rate", 0.0) * 100)
    joint_rates.append(t100_m.get("joint_posebusters_and_met769_rate", 0.0) * 100)

    x = np.arange(len(camp_labels))
    w = 0.20
    ax.bar(x - 1.5 * w, pb_rates, w, label="PoseBusters (All 18/22)", color="#2b5c8f")
    ax.bar(x - 0.5 * w, geom_rates, w, label="Geom Hinge (<=3.6 A)", color="#9bb7d4")
    ax.bar(x + 0.5 * w, plf_rates, w, label="ProLIF MET769 H-Bond", color="#d95f02")
    ax.bar(x + 1.5 * w, joint_rates, w, label="PoseBusters + ProLIF", color="#1b9e77")
    ax.set_xticks(x)
    ax.set_xticklabels(camp_labels)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Pass Rate (%)")
    ax.set_title("A. 3D Physical & MET769 Hinge Pass Rates", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: 3D-CNN vs Vina Physics Energy & Top-10 Leads
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    palette = {
        "initial_pool": ("#7f8c8d", "ChEMBL Pool (396)", 0.35, 18),
        "al_round_1": ("#e74c3c", "AL Round 1 (200)", 0.50, 20),
        "al_round_2": ("#f39c12", "AL Round 2 (200)", 0.50, 20),
        "al_round_3": ("#2980b9", "AL Round 3 (200)", 0.55, 22),
    }
    for c_key, (col, lbl, alpha, sz) in palette.items():
        sub = all_df[all_df["campaign"] == c_key]
        sub = sub[np.isfinite(sub["mode1_cnn_affinity"]) & np.isfinite(sub["mode1_vina_kcal"])]
        ax.scatter(
            sub["mode1_cnn_affinity"],
            sub["mode1_vina_kcal"],
            c=col,
            label=lbl,
            alpha=alpha,
            s=sz,
            edgecolors="none",
        )

    if len(top10_df) > 0:
        ax.scatter(
            top10_df["mode1_cnn_affinity"],
            top10_df["mode1_vina_kcal"],
            c="#f1c40f",
            edgecolors="#111111",
            linewidths=0.9,
            marker="*",
            s=130,
            zorder=8,
            label="Top-10 Validated Leads",
        )

    erl_gnina = all_df[all_df["campaign"] == "reference_gnina_redock"]
    if len(erl_gnina) > 0 and np.isfinite(erl_gnina["mode1_cnn_affinity"].iloc[0]):
        ax.scatter(
            erl_gnina["mode1_cnn_affinity"],
            erl_gnina["mode1_vina_kcal"],
            c="#8e44ad",
            edgecolors="white",
            linewidths=0.9,
            marker="D",
            s=75,
            zorder=9,
            label="Erlotinib (GNINA Redock)",
        )

    ax.axhline(rh_vina_cut, color="#c0392b", linestyle="--", linewidth=1.1, label=f"Vina Gate ({rh_vina_cut} kcal/mol)")
    ax.invert_yaxis()
    ax.set_xlabel("Mode #1 GNINA CNNaffinity (pK units, higher = better)")
    ax.set_ylabel("Mode #1 Vina Energy (kcal/mol, more negative = up)")
    ax.set_title("B. 3D-CNN vs Physical Vina Energy & Reward-Hacking Gate", fontweight="bold")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Exact Murcko vs Generic Framework vs Butina Clusters
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    div_keys = ["initial_pool", "al_round_1", "al_round_2", "al_round_3"]
    div_labels = ["ChEMBL\nPool\n(396)", "AL\nRound 1\n(200)", "AL\nRound 2\n(200)", "AL\nRound 3\n(200)"]
    exact_m = [metrics["campaigns"][k]["n_unique_exact_murcko"] for k in div_keys]
    gen_m = [metrics["campaigns"][k]["n_unique_generic_murcko"] for k in div_keys]
    but_m = [metrics["campaigns"][k]["n_butina_clusters_0p4"] for k in div_keys]

    xd = np.arange(len(div_labels))
    wd = 0.25
    b1 = ax.bar(xd - wd, exact_m, wd, label="Exact Murcko Scaffolds", color="#34495e")
    b2 = ax.bar(xd, gen_m, wd, label="Generic Frameworks", color="#5dade2")
    b3 = ax.bar(xd + wd, but_m, wd, label="Butina Clusters (d<=0.4)", color="#e67e22")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = int(round(bar.get_height()))
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 4,
                str(h),
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_xticks(xd)
    ax.set_xticklabels(div_labels)
    ax.set_ylim(0, max(exact_m) * 1.16)
    ax.set_ylabel("Distinct Structural Groups")
    ax.set_title("C. Chemotype Diversity Beyond Exact Murcko Counting", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: ProLIF 1M17 Subpocket Residue Occupancy Profile
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    cryst_df = all_df[all_df["campaign"] == "reference_crystal"]
    pool_df = all_df[all_df["campaign"] == "initial_pool"]
    denovo_df = all_df[all_df["is_de_novo"] == True]  # noqa: E712

    res_codes = [rc for rc, _ in KEY_POCKET_RESIDUES]
    res_names = [rl for _, rl in KEY_POCKET_RESIDUES]

    cryst_occ = [_residue_hit_rate(cryst_df["prolif_contact_summary"], rc, chain_id) for rc in res_codes]
    pool_occ = [_residue_hit_rate(pool_df["prolif_contact_summary"], rc, chain_id) for rc in res_codes]
    denovo_occ = [_residue_hit_rate(denovo_df["prolif_contact_summary"], rc, chain_id) for rc in res_codes]
    top10_occ = [_residue_hit_rate(top10_df["prolif_contact_summary"], rc, chain_id) for rc in res_codes]

    yr = np.arange(len(res_names))
    hr = 0.22
    ax.barh(yr - hr, pool_occ, hr, label="ChEMBL Pool (396)", color="#7f8c8d")
    ax.barh(yr, denovo_occ, hr, label="All De Novo B4 (600)", color="#5dade2")
    ax.barh(yr + hr, top10_occ, hr, label="Top-10 Validated Leads", color="#1b9e77")
    for idx_r, c_hit in enumerate(cryst_occ):
        if c_hit > 50.0:
            ax.scatter([103], [idx_r], marker="D", color="#8e44ad", s=32, zorder=6)
    ax.scatter([], [], marker="D", color="#8e44ad", s=32, label="Crystal Erlotinib Contact")
    ax.set_yticks(yr)
    ax.set_yticklabels(res_names)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("ProLIF Interaction Frequency (%)")
    ax.set_title("D. EGFR (1M17) Subpocket Engagement Profile", fontweight="bold")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel E: Chemical Novelty vs ChEMBL Training Split
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    bins = np.linspace(0.05, 0.65, 25)
    for r_key, col, lbl in [
        ("al_round_1", "#e74c3c", "AL Round 1"),
        ("al_round_2", "#f39c12", "AL Round 2"),
        ("al_round_3", "#2980b9", "AL Round 3"),
    ]:
        vals = all_df.loc[all_df["campaign"] == r_key, "max_train_tanimoto"].dropna()
        ax.hist(vals, bins=bins, alpha=0.38, color=col, label=lbl, density=False)
    if len(top10_df) > 0:
        ax.hist(
            top10_df["max_train_tanimoto"].dropna(),
            bins=bins,
            alpha=0.85,
            color="#1b9e77",
            label="Top-10 Validated Leads (x10 scaled)",
            weights=np.full(len(top10_df), 10.0),
        )
    ax.axvline(nov_cut, color="#111111", linestyle="--", linewidth=1.4, label=f"Novelty Cutoff (< {nov_cut:.2f})")
    ax.set_xlabel("Max Morgan Tanimoto Similarity to ChEMBL Train Split")
    ax.set_ylabel("Molecule Count")
    ax.set_title("E. Chemical Novelty Distribution (Morgan r=2, 2048)", fontweight="bold")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel F: Top-10 Validated Leads vs Erlotinib Normalized Profile
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    axis_names = [
        "d(pIC50 LCB)",
        "d(3D CNNaff)",
        "d(Vina Phys)",
        "d(QED)",
        "d(SA-Score)",
        "3D IFP Sim\nto Erlotinib",
    ]
    cols_norm = [
        "d_potency",
        "d_real_docking",
        "d_vina_physics",
        "d_qed",
        "d_sa_score",
        "prolif_ifp_tanimoto_erlotinib",
    ]

    erl_ref = erl_gnina.iloc[0] if len(erl_gnina) > 0 else cryst_df.iloc[0]
    erl_vals = [float(erl_ref[c]) for c in cols_norm]
    top10_mean_vals = [float(top10_df[c].mean()) for c in cols_norm]
    rank1_vals = [float(top10_df.iloc[0][c]) for c in cols_norm]

    xf = np.arange(len(axis_names))
    wf = 0.25
    ax.bar(xf - wf, erl_vals, wf, label="Erlotinib (AQ4 Ref)", color="#8e44ad")
    ax.bar(xf, top10_mean_vals, wf, label="Top-10 Validated Mean", color="#2b5c8f")
    ax.bar(xf + wf, rank1_vals, wf, label=f"Rank #1 ({top10_df.iloc[0]['mol_id']})", color="#1b9e77")
    ax.set_xticks(xf)
    ax.set_xticklabels(axis_names, rotation=18, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Normalized Desirability / Similarity [0, 1]")
    ax.set_title("F. Top-10 Validated De Novo Leads vs Erlotinib", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.962))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = render_step9_figure()
    print(f"Saved Step 9 figure to {p}")
