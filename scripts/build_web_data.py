"""Assemble the data files the published results page loads."""

import json
import pathlib
import sys

import pandas as pd
from rdkit import Chem

from src.ui import data_access as da
from src.utils.config import load_config

OUT = pathlib.Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

cfg = load_config()

# --- receptor -------------------------------------------------------------
receptor = da.load_receptor_pdb_text()
(OUT / "receptor.pdb").write_text(receptor, encoding="utf-8")

# --- ligands --------------------------------------------------------------
leads = da.load_top10()
crystal = da.load_crystal_mol()
crystal_contact = da.hinge_contact(crystal, cfg)

def pack(mol, contact, meta):
    return {
        **meta,
        "molblock": Chem.MolToMolBlock(mol, kekulize=False),
        "hinge": None
        if contact is None
        else {
            "donor": [round(float(v), 3) for v in contact.donor_n_xyz],
            "acceptor": [round(float(v), 3) for v in contact.acceptor_xyz],
            "n_distance": round(contact.n_distance, 2),
            "h_distance": round(contact.h_distance, 2),
            "formed": bool(contact.formed),
            "atom": f"{contact.acceptor_symbol}{contact.acceptor_idx}",
            "residue": contact.residue_label,
        },
    }

payload = {
    "crystal": pack(
        crystal,
        crystal_contact,
        {
            "id": "AQ4",
            "name": "Erlotinib (kristal)",
            "smiles": cfg["target"]["reference_drug_smiles"],
        },
    ),
    "leads": [],
}

for _, row in leads.iterrows():
    mol = da.load_pose_mol(row)
    payload["leads"].append(
        pack(
            mol,
            da.hinge_contact(mol, cfg),
            {
                "id": str(row["mol_id"]),
                "rank": int(row["validated_rank"]),
                "smiles": str(row["canonical_smiles"]),
                "cnn": round(float(row["mode1_cnn_affinity"]), 3),
                "vina": round(float(row["mode1_vina_kcal"]), 3),
                "pic50": round(float(row["pic50_mean"]), 2),
                "pic50_lcb": round(float(row["pic50_lcb"]), 2),
                "qed": round(float(row["qed"]), 3),
                "sa": round(float(row["sa_score"]), 2),
                "mw": round(float(row["molecular_weight"]), 1),
                "heavy": int(row["heavy_atoms"]),
                "novelty": round(float(row["max_train_tanimoto"]), 3),
                "tan_erlotinib": round(float(row["tanimoto_to_erlotinib"]), 3),
                "pb_passed": int(row["posebusters_n_passed"]),
                "pb_total": int(row["posebusters_n_total"]),
                "contacts": str(row["prolif_contact_summary"]),
                "scaffold": str(row["scaffold"]),
                "campaign": str(row["campaign"]),
                "d": {
                    "potency": round(float(row["d_potency"]), 3),
                    "docking": round(float(row["d_real_docking"]), 3),
                    "qed": round(float(row["d_qed"]), 3),
                    "sa": round(float(row["d_sa_score"]), 3),
                    "admet": round(float(row["d_admet"]), 3),
                },
            },
        )
    )

(OUT / "ligands.json").write_text(
    json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
)

# --- tables ---------------------------------------------------------------
def split_pm(value):
    text = str(value)
    if "±" in text:
        mean, _, std = text.partition("±")
        return [float(mean.strip()), float(std.strip())]
    try:
        return [float(text), None]
    except ValueError:
        return [None, None]

beta_csv = pd.read_csv("results/step10_beta_sensitivity.csv")
abl_csv = pd.read_csv("results/step10_ablation_table.csv")

def rows(frame, key, columns):
    out = []
    for _, r in frame.iterrows():
        item = {"label": str(r[key])}
        for src, dst in columns.items():
            if src in frame.columns:
                item[dst] = split_pm(r[src])
        out.append(item)
    return out

COLS = {
    "Reward hacking": "hack",
    "Reward hacking (best pose)": "hack_best",
    "Predicted pIC50 (mean)": "pic50",
    "GNINA CNNaff": "cnn",
    "ProLIF MET769 (of Top-K)": "hinge",
    "PoseBusters (of Top-K)": "pb",
    "3D-embeddable": "embed",
    "Novelty": "novelty",
    "SA score": "sa",
}

audit = json.loads(pathlib.Path("results/step12_reproducibility_audit.json").read_text(encoding="utf-8"))
leak = json.loads(pathlib.Path("results/step12_leakage_impact.json").read_text(encoding="utf-8"))
s5 = json.loads(pathlib.Path("results/step5_potency_ensemble_metrics.json").read_text(encoding="utf-8"))
s9 = json.loads(pathlib.Path("results/step9_validation_metrics.json").read_text(encoding="utf-8"))
s3 = json.loads(pathlib.Path("results/step3_redocking_validation.json").read_text(encoding="utf-8"))

curated = pd.read_csv("data/processed/egfr_ic50_curated.csv")
pic = pd.to_numeric(curated[[c for c in curated.columns if c.lower() == "pic50"][0]], errors="coerce").dropna()

results = {
    "beta": rows(beta_csv, "beta", COLS),
    "ablation": rows(abl_csv, "ablation", COLS),
    "audit": {
        "n_checks": audit["n_checks"],
        "n_passed": audit["n_passed"],
        "n_independent": audit["n_independent"],
    },
    "leakage": {
        "per_seed": [
            {
                "seed": e["split_seed"],
                "share": e["share_pct"],
                "all": round(e["test_all"]["rmse"], 4),
                "clean": round(e["test_without_shared_chemotypes"]["rmse"], 4),
                "shared": round(e["test_shared_chemotypes_only"]["rmse"], 4),
            }
            for e in leak["per_seed"]
        ],
        "mean_inflation": leak["rmse_inflation_mean"],
        "max_inflation": leak["rmse_inflation_max"],
    },
    "ensemble": {
        "rmse": s5["aggregate_across_seeds"]["ensemble_test_rmse_mean"],
        "rmse_std": s5["aggregate_across_seeds"]["ensemble_test_rmse_std"],
        "r2": s5["aggregate_across_seeds"]["ensemble_test_r2_mean"],
        "spearman": s5["aggregate_across_seeds"]["ensemble_test_spearman_mean"],
        "sigma_in": s5["aggregate_across_seeds"]["in_domain_sigma_mean"],
        "sigma_far": s5["aggregate_across_seeds"]["far_scaffold_sigma_mean"],
        "sigma_ood": s5["aggregate_across_seeds"]["non_kinase_ood_sigma_mean"],
    },
    "leads_summary": {
        "docked": s9["validated_leads_summary"]["total_de_novo_docked"],
        "validated": s9["validated_leads_summary"]["fully_validated_novel_leads_count"],
        "physics": s9["validated_leads_summary"]["physics_consistent_validated_leads_count"],
    },
    "rounds": [
        {"name": k, "n": v.get("n_poses"), "hinge": v.get("prolif_met769_hbond_rate")}
        for k, v in s9["campaigns"].items()
        if isinstance(v, dict) and k.startswith("al_round")
    ],
    "redock": {
        "rmsd": s3["mean_best_rmsd_angstrom"],
        "threshold": s3["rmsd_threshold_angstrom"],
        "engine": s3["engine_version"],
    },
    "library": {
        "n": int(len(curated)),
        "median": round(float(pic.median()), 2),
        "p90": round(float(pic.quantile(0.90)), 2),
        "p99": round(float(pic.quantile(0.99)), 2),
        "max": round(float(pic.max()), 2),
    },
    "budget": s9["oracle_budget_audit"],
}

(OUT / "results.json").write_text(
    json.dumps(results, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
)

for f in sorted(OUT.iterdir()):
    print(f"  {f.name:<16} {f.stat().st_size:>9,} bayt")
