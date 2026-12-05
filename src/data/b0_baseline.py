"""Step 4 (Phase 1): the B0 virtual-screening baseline.

B0 is the "do nothing clever" control in the ablation matrix: instead of
generating anything, it reports the best molecules that *already exist* in the
curated ChEMBL EGFR set, alongside the structural reference measured for
erlotinib in Step 3.

This is the number every generative variant (B1-B4) has to be compared against.
Without it, a generated molecule with pIC50-hat = 9.2 sounds impressive until
somebody points out that ChEMBL already contains hundreds of known compounds
above 9.0 - at which point the contribution has to be restated as novelty and
3D validity at comparable potency, not raw potency.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.chembl_egfr import load_curated_dataset, standardize_smiles
from src.utils.config import load_config
from src.utils.paths import PROCESSED_DATA_DIR, RESULTS_DIR

STEP3_REDOCKING_JSON = "step3_redocking_validation.json"


def _describe(series: pd.Series, digits: int = 4) -> dict[str, float | None]:
    """Standard distribution summary for a numeric column."""
    clean = series.dropna().astype(float)
    if clean.empty:
        return {k: None for k in ("n", "mean", "std", "min", "q25", "median", "q75", "max")}
    return {
        "n": int(clean.size),
        "mean": round(float(clean.mean()), digits),
        "std": round(float(clean.std(ddof=0)), digits),
        "min": round(float(clean.min()), digits),
        "q25": round(float(clean.quantile(0.25)), digits),
        "median": round(float(clean.median()), digits),
        "q75": round(float(clean.quantile(0.75)), digits),
        "max": round(float(clean.max()), digits),
    }


def _top_k(dataset: pd.DataFrame, k: int) -> dict[str, Any]:
    """Summarise the k most potent molecules in the screening library."""
    top = dataset.nlargest(k, "pic50")
    return {
        "k": k,
        "pic50_mean": round(float(top["pic50"].mean()), 4),
        "pic50_min": round(float(top["pic50"].min()), 4),
        "pic50_max": round(float(top["pic50"].max()), 4),
        "qed_mean": round(float(top["qed"].mean()), 4),
        "sa_score_mean": round(float(top["sa_score"].mean()), 4),
        "n_pains": int(top["pains"].sum()),
        "n_scaffolds": int(top["scaffold"].nunique()),
        "frac_sa_under_target": round(float((top["sa_score"] <= 3.5).mean()), 4),
    }


def _load_step3_reference(results_dir: Path) -> dict[str, Any]:
    """Read the Step 3 erlotinib redocking reference, if it exists.

    Both the top-1 and the best-over-modes RMSD are reported. The literature
    criterion for redocking success is top-1 (the pose the scoring function
    actually ranks first); best-over-modes is the more forgiving number. Keeping
    both prevents the stricter figure from quietly disappearing.
    """
    path = results_dir / STEP3_REDOCKING_JSON
    if not path.exists():
        return {"available": False, "note": f"{STEP3_REDOCKING_JSON} not found"}

    data = json.loads(path.read_text(encoding="utf-8"))
    per_seed = data.get("per_seed", [])

    top1 = [s["top1_rmsd_angstrom"] for s in per_seed if s.get("top1_rmsd_angstrom") is not None]
    best = [s["best_rmsd_angstrom"] for s in per_seed if s.get("best_rmsd_angstrom") is not None]
    affinities = [
        s["best_vina_affinity_kcal"]
        for s in per_seed
        if s.get("best_vina_affinity_kcal") is not None
    ]
    threshold = float(data.get("rmsd_threshold_angstrom", 2.0))

    return {
        "available": True,
        "source": str(path),
        "engine": data.get("engine_version"),
        "drug_name": data.get("drug_name"),
        "canonical_smiles": data.get("canonical_smiles"),
        "rmsd_threshold_angstrom": threshold,
        "affinity_kcal_mean": round(sum(affinities) / len(affinities), 4) if affinities else None,
        "affinity_kcal_per_seed": affinities,
        "rmsd_best_over_modes": {
            "per_seed": best,
            "mean": round(sum(best) / len(best), 4) if best else None,
            "n_seeds_under_threshold": sum(1 for v in best if v < threshold),
        },
        "rmsd_top1": {
            "per_seed": top1,
            "mean": round(sum(top1) / len(top1), 4) if top1 else None,
            "n_seeds_under_threshold": sum(1 for v in top1 if v < threshold),
            "note": (
                "Top-1 is the stricter, literature-standard redocking criterion. "
                "Any seed above the threshold here means the scoring function "
                "ranked a decoy pose first even though a correct pose was "
                "generated."
            ),
        },
    }


def _find_reference_drug(dataset: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Check whether the reference drug is itself in the screening library.

    This matters for the novelty metric defined in Step 9: if erlotinib and its
    close analogues are in the training set, then a generated molecule that
    merely rediscovers the 4-anilinoquinazoline series is not novel, however
    good its predicted potency.
    """
    ds_cfg = config["dataset"]
    allowed = {str(e) for e in ds_cfg["allowed_elements"]}
    reference_smiles = standardize_smiles(
        str(config["target"]["reference_drug_smiles"]), allowed
    )

    hit = dataset[dataset["smiles"] == reference_smiles]
    if hit.empty:
        return {
            "name": config["target"]["reference_drug_name"],
            "standardized_smiles": reference_smiles,
            "present_in_library": False,
        }

    row = hit.iloc[0]
    scaffold = row["scaffold"]
    same_scaffold = dataset[dataset["scaffold"] == scaffold]

    return {
        "name": config["target"]["reference_drug_name"],
        "standardized_smiles": reference_smiles,
        "present_in_library": True,
        "molecule_chembl_id": row["molecule_chembl_id"],
        "pic50": round(float(row["pic50"]), 4),
        "pic50_std": round(float(row["pic50_std"]), 4),
        "n_measurements": int(row["n_measurements"]),
        "qed": round(float(row["qed"]), 4),
        "sa_score": round(float(row["sa_score"]), 4),
        "pains": bool(row["pains"]),
        "scaffold": scaffold,
        "n_library_molecules_sharing_scaffold": int(len(same_scaffold)),
        "pic50_percentile_in_library": round(
            float((dataset["pic50"] < row["pic50"]).mean() * 100.0), 2
        ),
    }


def build_b0_baseline(
    dataset: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
    output_path: Path | None = None,
    processed_dir: Path | None = None,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Assemble the B0 baseline report and write it to `results/`."""
    cfg = config if config is not None else load_config()
    data = dataset if dataset is not None else load_curated_dataset()
    proc_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
    res_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR

    ds_cfg = cfg["dataset"]
    scoring = cfg["multi_objective_scoring"]
    active = float(ds_cfg["potency_threshold_active_pic50"])
    strong = float(ds_cfg["potency_threshold_strong_pic50"])
    sa_max = float(scoring["sa_score_max_target"])
    qed_min = float(scoring["qed_min_target"])

    splits_summary_path = proc_dir / "egfr_scaffold_splits_summary.json"
    splits_summary = (
        json.loads(splits_summary_path.read_text(encoding="utf-8"))
        if splits_summary_path.exists()
        else {"available": False}
    )

    audit_path = proc_dir / "egfr_curation_audit.json"
    curation_audit = (
        json.loads(audit_path.read_text(encoding="utf-8"))
        if audit_path.exists()
        else {"available": False}
    )

    report: dict[str, Any] = {
        "variant": "B0",
        "name": cfg["ablations"]["B0"]["name"],
        "description": (
            "Virtual-screening baseline: no molecules are generated. Reports the "
            "best compounds already present in the curated ChEMBL EGFR library, "
            "plus the erlotinib structural reference measured in Step 3. Every "
            "generative variant (B1-B4) is compared against these numbers."
        ),
        "target": {
            "gene": cfg["target"]["name"],
            "chembl_target_id": cfg["target"]["chembl_target_id"],
            "uniprot_id": cfg["target"]["uniprot_id"],
            "pdb_id": cfg["target"]["pdb_id"],
            "wild_type_only": bool(ds_cfg.get("exclude_mutant_assays", False)),
        },
        "library": {
            "n_molecules": int(len(data)),
            "n_scaffolds": int(data["scaffold"].nunique()),
            "n_singleton_scaffolds": int(
                (data["scaffold"].value_counts() == 1).sum()
            ),
            "largest_scaffold_size": int(data["scaffold"].value_counts().iloc[0]),
            "mean_measurements_per_molecule": round(
                float(data["n_measurements"].mean()), 4
            ),
        },
        "distributions": {
            "pic50": _describe(data["pic50"]),
            "qed": _describe(data["qed"]),
            "sa_score": _describe(data["sa_score"]),
            "heavy_atoms": _describe(data["heavy_atoms"], digits=2),
        },
        "quality_filters": {
            "n_pains": int(data["pains"].sum()),
            "frac_pains": round(float(data["pains"].mean()), 4),
            "n_sa_under_target": int((data["sa_score"] <= sa_max).sum()),
            "sa_score_max_target": sa_max,
            "n_qed_over_target": int((data["qed"] >= qed_min).sum()),
            "qed_min_target": qed_min,
            "n_passing_all_three": int(
                (
                    (~data["pains"])
                    & (data["sa_score"] <= sa_max)
                    & (data["qed"] >= qed_min)
                ).sum()
            ),
        },
        "potency_classes": {
            "active_threshold_pic50": active,
            "n_active": int((data["pic50"] >= active).sum()),
            "frac_active": round(float((data["pic50"] >= active).mean()), 4),
            "strong_threshold_pic50": strong,
            "n_strong": int((data["pic50"] >= strong).sum()),
            "frac_strong": round(float((data["pic50"] >= strong).mean()), 4),
        },
        "top_k": {str(k): _top_k(data, k) for k in cfg["validation"]["top_k_eval"]},
        "reference_drug": _find_reference_drug(data, cfg),
        "erlotinib_structural_reference": _load_step3_reference(res_dir),
        "scaffold_splits": splits_summary,
        "curation_audit": curation_audit,
    }

    dest = Path(output_path) if output_path is not None else res_dir / "step4_b0_baseline.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["_written_to"] = str(dest)
    return report


def main() -> int:
    report = build_b0_baseline()
    lib = report["library"]
    pic = report["distributions"]["pic50"]
    pot = report["potency_classes"]
    qf = report["quality_filters"]
    ref = report["reference_drug"]

    print(f"B0 - {report['name']}")
    print(f"  library        : {lib['n_molecules']} molecules, {lib['n_scaffolds']} scaffolds "
          f"(largest series {lib['largest_scaffold_size']})")
    print(f"  pIC50          : median {pic['median']}  mean {pic['mean']} +/- {pic['std']}  "
          f"max {pic['max']}")
    print(f"  active >= {pot['active_threshold_pic50']}   : {pot['n_active']} "
          f"({pot['frac_active'] * 100:.1f}%)")
    print(f"  strong >= {pot['strong_threshold_pic50']}   : {pot['n_strong']} "
          f"({pot['frac_strong'] * 100:.1f}%)")
    print(f"  PAINS          : {qf['n_pains']}")
    print(f"  passes QED+SA+PAINS targets : {qf['n_passing_all_three']}")
    for k, info in report["top_k"].items():
        print(f"  Top-{k:<4}      : pIC50 mean {info['pic50_mean']}  "
              f"scaffolds {info['n_scaffolds']}  SA<=3.5 {info['frac_sa_under_target'] * 100:.0f}%")

    if ref["present_in_library"]:
        print(f"  {ref['name']}      : IN LIBRARY, pIC50 {ref['pic50']} "
              f"({ref['pic50_percentile_in_library']}th percentile), "
              f"QED {ref['qed']}, SA {ref['sa_score']}, "
              f"{ref['n_library_molecules_sharing_scaffold']} molecules share its scaffold")
    else:
        print(f"  {ref['name']}      : not in library")

    struct = report["erlotinib_structural_reference"]
    if struct.get("available"):
        print(f"  redocking      : top-1 mean {struct['rmsd_top1']['mean']} A "
              f"({struct['rmsd_top1']['n_seeds_under_threshold']}/3 seeds under threshold), "
              f"best-of-modes mean {struct['rmsd_best_over_modes']['mean']} A "
              f"({struct['rmsd_best_over_modes']['n_seeds_under_threshold']}/3)")
        print(f"  affinity ref   : {struct['affinity_kcal_mean']} kcal/mol")

    print(f"  written        : {report['_written_to']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
