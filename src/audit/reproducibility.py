"""Recompute every headline claim from its source artefact, independently.

Run it with:

    uv run python -m src.audit.reproducibility

Each check returns a `Finding`: what was published, what this module got by
recomputing it, and whether they agree. The exit status is non-zero if any
check fails, so the audit is usable as a gate rather than only as a report.

`independent=False` marks a check that re-reads a number rather than
re-deriving it (a count of records, say). Those are consistency checks and
the report labels them as such; they are not evidence that the number is
right, only that the artefacts agree with each other.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.utils.config import load_config
from src.utils.paths import PROCESSED_DATA_DIR, PROJECT_ROOT, RESULTS_DIR, STRUCTURES_DIR

RDLogger.DisableLog("rdApp.*")

AUDIT_JSON: Path = RESULTS_DIR / "step12_reproducibility_audit.json"
AUDIT_MD: Path = RESULTS_DIR / "step12_reproducibility_audit.md"
SUMMARY_CSV: Path = RESULTS_DIR / "step12_statistical_summary.csv"


# ---------------------------------------------------------------------------
# Finding
# ---------------------------------------------------------------------------
@dataclass
class Finding:
    """One audited claim."""

    check: str
    phase: str
    claim: Any
    recomputed: Any
    agrees: bool
    method: str
    independent: bool = True
    tolerance: float | None = None
    detail: str = ""

    def status(self) -> str:
        if self.agrees:
            return "PASS" if self.independent else "ok (consistency)"
        return "FAIL"


def _close(a: float, b: float, tol: float) -> bool:
    if a is None or b is None:
        return False
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return False
    return abs(fa - fb) <= tol


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# A. Dataset integrity (Step 4)
# ---------------------------------------------------------------------------
def audit_dataset(cfg: dict[str, Any]) -> list[Finding]:
    out: list[Finding] = []
    curated = pd.read_csv(PROCESSED_DATA_DIR / "egfr_ic50_curated.csv")
    splits = pd.read_csv(PROCESSED_DATA_DIR / "egfr_scaffold_splits.csv")
    summary = _load_json(PROCESSED_DATA_DIR / "egfr_scaffold_splits_summary.json")
    b0 = _load_json(RESULTS_DIR / "step4_b0_baseline.json")

    claimed_n = int(b0["library"]["n_molecules"])
    out.append(
        Finding(
            "dataset_size", "Step 4", claimed_n, int(len(curated)),
            agrees=int(len(curated)) == claimed_n,
            method="row count of the curated CSV",
            independent=False,
        )
    )

    smiles_col = next(c for c in curated.columns if c.lower() in ("canonical_smiles", "smiles"))
    n_unique = int(curated[smiles_col].nunique())
    out.append(
        Finding(
            "no_duplicate_molecules", "Step 4", claimed_n, n_unique,
            agrees=n_unique == len(curated),
            method="unique canonical SMILES vs row count",
        )
    )

    # Re-derive Bemis-Murcko scaffolds from SMILES rather than trusting the
    # split file's own scaffold column: a leak would hide in exactly that
    # column if it were computed wrongly. Step 4's definition is
    # `MolToSmiles(GetScaffoldForMol(mol))`, whose default keeps
    # stereochemistry; this reproduces that definition from the SMILES.
    split_cols = [c for c in splits.columns if c.lower().startswith("split")]
    sm_col = next(c for c in splits.columns if c.lower() in ("canonical_smiles", "smiles"))

    strict: list[str] = []
    flat: list[str] = []
    failures = 0
    for smi in splits[sm_col].astype(str):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            failures += 1
            strict.append("")
            flat.append("")
            continue
        core = MurckoScaffold.GetScaffoldForMol(mol)
        strict.append(Chem.MolToSmiles(core))
        flat.append(Chem.MolToSmiles(core, isomericSmiles=False))

    def _spanning(labels: list[str], column: str) -> dict[str, list[str]]:
        mapping: dict[str, set[str]] = defaultdict(set)
        for label, split in zip(labels, splits[column].astype(str)):
            mapping[label].add(split)
        return {k: sorted(v) for k, v in mapping.items() if len(v) > 1}

    worst_strict = 0
    for column in split_cols:
        worst_strict = max(worst_strict, len(_spanning(strict, column)))
    out.append(
        Finding(
            "scaffold_split_is_leak_free_under_its_own_definition", "Step 4",
            "no scaffold spans two splits, for any seed",
            f"{worst_strict} spanning scaffolds (worst of {len(split_cols)} seeds)",
            agrees=worst_strict == 0,
            method=(
                "scaffolds re-derived from SMILES with Step 4's definition "
                "(MolToSmiles(GetScaffoldForMol(mol)), stereochemistry retained), "
                "then intersected across splits for every seed"
            ),
            detail=f"{failures} SMILES unparseable" if failures else "",
        )
    )

    # The conventional Bemis-Murcko scaffold ignores stereochemistry. Under
    # that stricter reading some test molecules do share a chemotype with
    # training molecules. This is a disclosed limitation, so the check is
    # whether its measured effect on the reported metrics is small - not
    # whether the overlap exists, which it does.
    impact_path = RESULTS_DIR / "step12_leakage_impact.json"
    overlap = {column: len(_spanning(flat, column)) for column in split_cols}
    n_strict = len(set(strict))
    n_flat = len(set(flat))
    if impact_path.exists():
        impact = _load_json(impact_path)
        worst = impact.get("rmse_inflation_max")
        shares = [e["share_pct"] for e in impact.get("per_seed", [])]
        out.append(
            Finding(
                "stereochemical_chemotype_overlap_is_bounded", "Step 4",
                "removing the overlap shifts test RMSE by < 0.05",
                f"max shift {worst}",
                agrees=worst is not None and float(worst) < 0.05,
                method=(
                    "scaffolds re-derived with stereochemistry removed; the saved ensembles "
                    "re-scored on the test fold with and without the overlapping molecules "
                    "(src/audit/leakage_impact.py)"
                ),
                tolerance=0.05,
                detail=(
                    f"flattening collapses {n_strict} scaffold identities to {n_flat}; "
                    f"spanning scaffolds per seed {overlap}; "
                    f"{min(shares):.1f}-{max(shares):.1f}% of each test fold affected"
                    if shares else ""
                ),
            )
        )
    else:
        out.append(
            Finding(
                "stereochemical_chemotype_overlap_is_bounded", "Step 4",
                "impact measured", "src/audit/leakage_impact.py has not been run",
                agrees=False,
                method="requires results/step12_leakage_impact.json",
            )
        )

    primary = int(cfg["reproducibility"]["primary_seed"])
    split_col = next(
        (c for c in split_cols if str(primary) in c), split_cols[0]
    )
    counts = splits[split_col].value_counts(normalize=True).to_dict()
    want = {k: float(v) for k, v in cfg["reproducibility"]["split_ratios"].items()}
    worst = max(
        abs(counts.get(k, 0.0) - v) for k, v in want.items()
    )
    out.append(
        Finding(
            "split_ratios_match_config", "Step 4",
            {k: round(v, 3) for k, v in want.items()},
            {k: round(float(v), 3) for k, v in counts.items()},
            agrees=worst <= 0.02,
            method="split proportions recounted from the split file against configs/experiment.yaml",
            tolerance=0.02,
            detail=f"largest deviation {worst:.4f}",
        )
    )

    pic50 = pd.to_numeric(
        curated[next(c for c in curated.columns if c.lower() == "pic50")], errors="coerce"
    ).dropna()
    out.append(
        Finding(
            "potency_values_are_physically_plausible", "Step 4",
            "4 <= pIC50 <= 12", f"[{pic50.min():.2f}, {pic50.max():.2f}]",
            agrees=bool(pic50.min() >= 4.0 and pic50.max() <= 12.0),
            method="range of the curated pIC50 column",
        )
    )
    return out


# ---------------------------------------------------------------------------
# B. Oracle budget (Steps 6, 8, 10)
# ---------------------------------------------------------------------------
def audit_budget(cfg: dict[str, Any]) -> list[Finding]:
    out: list[Finding] = []
    ledger = PROCESSED_DATA_DIR / "docking_oracle_calls.jsonl"
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]

    budget_cfg = cfg["active_learning"]
    initial = int(budget_cfg.get("initial_pool_size", 400))
    rounds = int(budget_cfg.get("n_rounds", 3))
    per_round = int(budget_cfg.get("batch_size", 200))
    claimed_total = initial + rounds * per_round

    billed = [r for r in rows if r.get("counts_against_budget")]
    out.append(
        Finding(
            "canonical_budget_equals_config", f"Steps 6/8",
            f"{claimed_total} = {initial} + {rounds}x{per_round}", len(billed),
            agrees=len(billed) == claimed_total,
            method="raw JSONL lines recounted; budget recomputed from configs/experiment.yaml",
        )
    )

    ids = [str(r.get("mol_id")) for r in billed]
    dupes = {k: v for k, v in Counter(ids).items() if v > 1}
    out.append(
        Finding(
            "no_molecule_was_billed_twice", "Steps 6/8",
            "every billed mol_id unique", f"{len(dupes)} duplicated",
            agrees=len(dupes) == 0,
            method="Counter over billed mol_ids in the raw ledger",
            detail="" if not dupes else f"examples: {list(dupes.items())[:3]}",
        )
    )

    arm_dir = PROCESSED_DATA_DIR / "ablation" / "ledgers"
    over: dict[str, int] = {}
    arm_counts: dict[str, int] = {}
    if arm_dir.exists():
        for path in sorted(arm_dir.glob("*.jsonl")):
            n = sum(
                1
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and json.loads(line).get("counts_against_budget")
            )
            arm_counts[path.stem] = n
            if n > claimed_total:
                over[path.stem] = n
    out.append(
        Finding(
            "every_arm_stayed_inside_its_own_budget", "Step 10",
            f"each arm <= {claimed_total}", f"max {max(arm_counts.values()) if arm_counts else 0}",
            agrees=len(over) == 0 and bool(arm_counts),
            method=f"billed lines recounted in each of {len(arm_counts)} per-arm ledgers",
            detail="" if not over else f"over budget: {over}",
        )
    )
    return out


# ---------------------------------------------------------------------------
# C. Redocking validation (Step 3)
# ---------------------------------------------------------------------------
def _best_rms(probe: Chem.Mol, ref: Chem.Mol) -> float:
    """Symmetry-aware RMSD without re-aligning: poses are already in frame."""
    p = Chem.RemoveHs(Chem.Mol(probe))
    r = Chem.RemoveHs(Chem.Mol(ref))
    try:
        return float(rdMolAlign.CalcRMS(p, r))
    except Exception:
        return float("nan")


def audit_redocking(cfg: dict[str, Any]) -> list[Finding]:
    out: list[Finding] = []
    claim = _load_json(RESULTS_DIR / "step3_redocking_validation.json")
    threshold = float(claim["rmsd_threshold_angstrom"])

    crystal_block = (STRUCTURES_DIR / "AQ4_crystal_ref.sdf").read_bytes().decode("utf-8", "replace")
    crystal = Chem.MolFromMolBlock(crystal_block, removeHs=False, sanitize=True)

    recomputed: dict[int, float] = {}
    for entry in claim["per_seed"]:
        seed = int(entry["seed"])
        sdf = STRUCTURES_DIR / f"AQ4_redocked_seed{seed}.sdf"
        if not sdf.exists() or crystal is None:
            continue
        supplier = Chem.SDMolSupplier()
        supplier.SetData(sdf.read_bytes().decode("utf-8", "replace"), removeHs=False, sanitize=True)
        best = float("inf")
        for pose in supplier:
            if pose is None:
                continue
            value = _best_rms(pose, crystal)
            if math.isfinite(value):
                best = min(best, value)
        if math.isfinite(best):
            recomputed[seed] = best

    for entry in claim["per_seed"]:
        seed = int(entry["seed"])
        if seed not in recomputed:
            continue
        claimed = float(entry["best_rmsd_angstrom"])
        got = recomputed[seed]
        out.append(
            Finding(
                f"redocking_rmsd_seed_{seed}", "Step 3", round(claimed, 3), round(got, 3),
                agrees=_close(claimed, got, 0.35),
                method="RMSD recomputed from the pose SDF against the crystal with RDKit CalcRMS (symmetry-aware)",
                tolerance=0.35,
            )
        )

    if recomputed:
        mean_got = float(np.mean(list(recomputed.values())))
        out.append(
            Finding(
                "redocking_passes_threshold", "Step 3",
                f"all seeds < {threshold} A", f"mean {mean_got:.3f} A, max {max(recomputed.values()):.3f} A",
                agrees=all(v < threshold for v in recomputed.values()),
                method="independently recomputed per-seed RMSD compared to the configured threshold",
            )
        )
    return out


# ---------------------------------------------------------------------------
# D. Validated leads (Step 9)
# ---------------------------------------------------------------------------
def _morgan(smiles: str, radius: int, nbits: int):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    gen = AllChem.GetMorganGenerator(radius=radius, fpSize=nbits)
    return gen.GetFingerprint(mol)


def audit_validated_leads(cfg: dict[str, Any]) -> list[Finding]:
    from rdkit import DataStructs

    out: list[Finding] = []
    val_cfg = cfg["validation"]
    radius = int(val_cfg["morgan_radius"])
    nbits = int(val_cfg["morgan_nbits"])
    novelty_cut = float(val_cfg["novelty_max_tanimoto"])

    top10 = pd.read_csv(RESULTS_DIR / "step9_validated_top10.csv")
    splits = pd.read_csv(PROCESSED_DATA_DIR / "egfr_scaffold_splits.csv")
    sm_col = next(c for c in splits.columns if c.lower() in ("canonical_smiles", "smiles"))

    train_fps = [fp for fp in (_morgan(s, radius, nbits) for s in splits[sm_col].astype(str)) if fp is not None]

    worst_delta = 0.0
    recomputed_novel = 0
    for _, row in top10.iterrows():
        fp = _morgan(str(row["canonical_smiles"]), radius, nbits)
        if fp is None:
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fp, train_fps)
        got = float(max(sims))
        worst_delta = max(worst_delta, abs(got - float(row["max_train_tanimoto"])))
        if got < novelty_cut:
            recomputed_novel += 1

    out.append(
        Finding(
            "novelty_recomputed_from_smiles", "Step 9",
            [round(float(v), 4) for v in top10["max_train_tanimoto"]],
            f"largest deviation {worst_delta:.4f}",
            agrees=worst_delta <= 0.01,
            method=(
                f"Morgan r={radius}/{nbits}b fingerprints rebuilt from SMILES, "
                f"BulkTanimoto against all {len(train_fps)} library molecules"
            ),
            tolerance=0.01,
        )
    )
    out.append(
        Finding(
            "all_top10_clear_the_novelty_gate", "Step 9",
            f"10 of 10 below Tanimoto {novelty_cut}", f"{recomputed_novel} of {len(top10)}",
            agrees=recomputed_novel == len(top10),
            method="novelty gate re-applied to the independently recomputed similarities",
        )
    )

    # Erlotinib similarity, recomputed from the configured reference SMILES.
    ref_fp = _morgan(str(cfg["target"]["reference_drug_smiles"]), radius, nbits)
    worst_ref = 0.0
    for _, row in top10.iterrows():
        fp = _morgan(str(row["canonical_smiles"]), radius, nbits)
        if fp is None or ref_fp is None:
            continue
        got = float(DataStructs.TanimotoSimilarity(fp, ref_fp))
        worst_ref = max(worst_ref, abs(got - float(row["tanimoto_to_erlotinib"])))
    out.append(
        Finding(
            "erlotinib_similarity_recomputed", "Step 9",
            [round(float(v), 4) for v in top10["tanimoto_to_erlotinib"]],
            f"largest deviation {worst_ref:.4f}",
            agrees=worst_ref <= 0.01,
            method="Tanimoto to the reference SMILES in configs/experiment.yaml, recomputed",
            tolerance=0.01,
        )
    )

    # PoseBusters: recount the per-check columns instead of trusting the total.
    pb_cols = [c for c in top10.columns if c.startswith("pb_")]
    mismatches = []
    for _, row in top10.iterrows():
        counted = sum(1 for c in pb_cols if bool(row[c]) is True and not pd.isna(row[c]))
        if counted != int(row["posebusters_n_passed"]):
            mismatches.append((str(row["mol_id"]), counted, int(row["posebusters_n_passed"])))
    out.append(
        Finding(
            "posebusters_totals_match_their_own_checks", "Step 9",
            [int(v) for v in top10["posebusters_n_passed"]],
            f"{len(mismatches)} mismatches",
            agrees=len(mismatches) == 0,
            method=f"recounted the {len(pb_cols)} per-check boolean columns per lead",
            detail="" if not mismatches else str(mismatches[:3]),
        )
    )

    # Murcko scaffolds re-derived from SMILES.
    bad_scaffold = []
    for _, row in top10.iterrows():
        mol = Chem.MolFromSmiles(str(row["canonical_smiles"]))
        if mol is None:
            continue
        got = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        if got != str(row["scaffold"]):
            bad_scaffold.append((str(row["mol_id"]), got, str(row["scaffold"])))
    out.append(
        Finding(
            "scaffolds_recomputed_from_smiles", "Step 9",
            "recorded Murcko scaffolds", f"{len(bad_scaffold)} differ",
            agrees=len(bad_scaffold) == 0,
            method="MurckoScaffoldSmiles re-derived from each lead's SMILES",
            detail="" if not bad_scaffold else str(bad_scaffold[:2]),
        )
    )

    # Hinge geometry re-measured from the receptor and the exported poses.
    from src.ui.data_access import hinge_contact, load_pose_mol

    worst_hinge = 0.0
    hinge_ok = 0
    for _, row in top10.iterrows():
        contact = hinge_contact(load_pose_mol(row), cfg)
        if contact is None:
            continue
        worst_hinge = max(worst_hinge, abs(contact.h_distance - float(row["min_hinge_h_dist_mode1"])))
        if contact.formed == bool(row["geometric_hinge_mode1"]):
            hinge_ok += 1
    out.append(
        Finding(
            "hinge_distance_remeasured_from_structures", "Step 9",
            [round(float(v), 3) for v in top10["min_hinge_h_dist_mode1"]],
            f"largest deviation {worst_hinge:.4f} A, {hinge_ok}/{len(top10)} verdicts match",
            agrees=worst_hinge <= 0.01 and hinge_ok == len(top10),
            method="MET769 backbone amide located in the receptor PDB; nearest ligand acceptor re-measured per pose",
            tolerance=0.01,
        )
    )
    return out


# ---------------------------------------------------------------------------
# D2. Potency ensemble (Step 5)
# ---------------------------------------------------------------------------
def audit_potency_ensemble(cfg: dict[str, Any]) -> list[Finding]:
    """Do the saved checkpoints still produce the metrics that were published?

    This is the strongest reproducibility claim the project can make about a
    trained model: not that the training script runs, but that the weights on
    disk, re-scored today on the same test fold, return the same numbers.
    The comparison uses `src/audit/leakage_impact.py`, which performs the
    inference pass independently of the Step 5 training code.
    """
    out: list[Finding] = []
    impact_path = RESULTS_DIR / "step12_leakage_impact.json"
    if not impact_path.exists():
        return [
            Finding(
                "potency_metrics_reproduce_from_saved_weights", "Step 5",
                "re-scored metrics", "src/audit/leakage_impact.py has not been run",
                agrees=False, method="requires results/step12_leakage_impact.json",
            )
        ]

    published = _load_json(RESULTS_DIR / "step5_potency_ensemble_metrics.json")
    rescored = {e["split_seed"]: e["test_all"] for e in _load_json(impact_path)["per_seed"]}

    worst_rmse = 0.0
    worst_r2 = 0.0
    detail = []
    for entry in published["per_seed"]:
        seed = int(entry["split_seed"])
        if seed not in rescored:
            continue
        d_rmse = abs(float(entry["ensemble_test_rmse"]) - float(rescored[seed]["rmse"]))
        d_r2 = abs(float(entry["ensemble_test_r2"]) - float(rescored[seed]["r2"]))
        worst_rmse = max(worst_rmse, d_rmse)
        worst_r2 = max(worst_r2, d_r2)
        detail.append(
            f"seed {seed}: RMSE {float(entry['ensemble_test_rmse']):.4f} vs "
            f"{float(rescored[seed]['rmse']):.4f}"
        )

    out.append(
        Finding(
            "potency_metrics_reproduce_from_saved_weights", "Step 5",
            [round(float(e["ensemble_test_rmse"]), 4) for e in published["per_seed"]],
            f"largest RMSE deviation {worst_rmse:.5f}, largest R2 deviation {worst_r2:.5f}",
            agrees=worst_rmse <= 1e-3 and worst_r2 <= 1e-3,
            method=(
                "the five saved ensemble members per seed were reloaded and re-scored on the "
                "test fold, independently of the Step 5 training path"
            ),
            tolerance=1e-3,
            detail="; ".join(detail),
        )
    )

    agg = published["aggregate_across_seeds"]
    rmses = [float(v["rmse"]) for v in rescored.values()]
    out.append(
        Finding(
            "ensemble_beats_its_average_single_member", "Step 5",
            f"ensemble {float(agg['ensemble_test_rmse_mean']):.4f} < "
            f"single {float(agg['single_member_test_rmse_mean']):.4f}",
            f"gain {float(agg['ensemble_rmse_gain_over_single']):.4f}",
            agrees=float(agg["ensemble_test_rmse_mean"]) < float(agg["single_member_test_rmse_mean"]),
            method="published ensemble vs mean single-member test RMSE; re-scored ensemble mean "
                   f"is {float(np.mean(rmses)):.4f}",
            independent=False,
        )
    )

    out.append(
        Finding(
            "uncertainty_grows_with_distance_from_training_data", "Step 5",
            "in-domain < far-scaffold < non-kinase OOD",
            f"{float(agg['in_domain_sigma_mean']):.4f} < "
            f"{float(agg['far_scaffold_sigma_mean']):.4f} < "
            f"{float(agg['non_kinase_ood_sigma_mean']):.4f}",
            agrees=(
                float(agg["in_domain_sigma_mean"])
                < float(agg["far_scaffold_sigma_mean"])
                < float(agg["non_kinase_ood_sigma_mean"])
            ),
            method="ordering of the published mean sigma across the three domain bins",
            independent=False,
            detail=(
                "sigma is the quantity the LCB reward penalises, so it has to be larger "
                "where the ensemble knows less, or the penalty is noise"
            ),
        )
    )
    return out


# ---------------------------------------------------------------------------
# E. Ablation matrix (Step 10)
# ---------------------------------------------------------------------------
def _arm_axis(arm: dict[str, Any]) -> tuple[str, float | None]:
    """Split an arm id into its ablation label and beta, without the tables."""
    meta = arm.get("arm", {})
    return str(meta.get("ablation", "?")), meta.get("beta")


def audit_ablation(cfg: dict[str, Any]) -> list[Finding]:
    out: list[Finding] = []
    payload = _load_json(RESULTS_DIR / "step10_ablation_metrics.json")
    arms = payload["arms"]

    out.append(
        Finding(
            "matrix_is_complete", "Step 10",
            f"{len(cfg['ablations']['variants']) if 'variants' in cfg.get('ablations', {}) else 5} arms x 3 seeds + beta sweep",
            f"{len(arms)} arms",
            agrees=len(arms) == 24,
            method="arm records counted in the metrics JSON",
            independent=False,
        )
    )

    # Re-reduce the published table from the per-arm records.
    table = pd.read_csv(RESULTS_DIR / "step10_ablation_table.csv")
    grouped: dict[str, list[float]] = defaultdict(list)
    for arm in arms.values():
        label, beta = _arm_axis(arm)
        value = arm["validation"].get("reward_hacking_joint_rate_mode1")
        if label == "B3" and beta is not None and float(beta) != 1.0:
            continue  # the ablation row for B3 is the beta=1 configuration
        if value is not None:
            grouped[label].append(float(value))

    worst = 0.0
    details = []
    for _, trow in table.iterrows():
        label = str(trow["ablation"])
        published = str(trow["Reward hacking"])
        if label not in grouped or "±" not in published:
            continue
        mean_pub = float(published.split("±")[0].strip())
        mean_got = float(np.mean(grouped[label]))
        worst = max(worst, abs(mean_pub - mean_got))
        details.append(f"{label}: table {mean_pub:.3f} vs recomputed {mean_got:.3f}")

    out.append(
        Finding(
            "ablation_means_re_reduce_from_the_arm_records", "Step 10",
            "published Reward hacking means", f"largest deviation {worst:.4f}",
            agrees=worst <= 0.0011,
            method="per-arm values re-averaged directly from the metrics JSON, bypassing report.py",
            tolerance=0.0011,
            detail="; ".join(details),
        )
    )

    # Determinism: beta=0 makes LCB equal to the mean, so B3_b0 must equal B2.
    b2 = arms.get("B3_s42_b0", {}).get("validation", {})
    b2_ref = arms.get("B2_s42", {}).get("validation", {})
    # Timing fields measure the machine, not the molecules: two separate runs
    # of identical arms differ there by construction, so comparing them would
    # make a correct determinism result look like a failure.
    def _is_timing(key: str) -> bool:
        k = key.lower()
        return any(t in k for t in ("time", "sec", "duration", "elapsed", "wall"))

    # `pic50_lcb_mean` is an annotation computed with each arm's own beta, not
    # a property of the molecules selected. B3(beta=0) records mu - 0*sigma =
    # mu; B2, which has no beta, is annotated with the project default. Two
    # arms can select identical molecules and still differ there, so the field
    # is excluded here and checked separately below, where that relationship
    # is exactly what is being tested.
    def _is_beta_annotation(key: str) -> bool:
        return "lcb" in key.lower()

    shared = [
        k for k in b2
        if k in b2_ref
        and isinstance(b2[k], (int, float))
        and not _is_timing(k)
        and not _is_beta_annotation(k)
    ]
    identical = [k for k in shared if b2[k] == b2_ref[k]]
    differing = [k for k in shared if b2[k] != b2_ref[k]]
    out.append(
        Finding(
            "beta_zero_reproduces_the_no_lcb_arm", "Step 10",
            "B3(beta=0) identical to B2 on the same seed",
            f"{len(identical)}/{len(shared)} numeric metrics identical",
            agrees=len(shared) > 0 and len(identical) == len(shared),
            method=(
                "field-by-field comparison of two independently executed arms, timing "
                "fields excluded; beta=0 makes mu-0*sigma = mu, so the reward is B2's"
            ),
            detail="" if not differing else f"differing: {differing}",
        )
    )

    # The formula behind the whole contribution: with beta = 0 the lower
    # confidence bound must collapse onto the mean. If it does not, the
    # reward's uncertainty penalty is not doing what the paper says it does.
    zero_beta = [
        (name, arm)
        for name, arm in arms.items()
        if arm.get("arm", {}).get("beta") == 0.0
    ]
    offenders = []
    for name, arm in zero_beta:
        v = arm["validation"]
        mu, lcb = v.get("pic50_mean_pred"), v.get("pic50_lcb_mean")
        if mu is None or lcb is None or abs(float(mu) - float(lcb)) > 1e-6:
            offenders.append((name, mu, lcb))
    out.append(
        Finding(
            "lcb_collapses_onto_the_mean_when_beta_is_zero", "Step 10",
            "mu - 0*sigma == mu for every beta=0 arm",
            f"{len(zero_beta) - len(offenders)}/{len(zero_beta)} arms satisfy it",
            agrees=bool(zero_beta) and not offenders,
            method="recorded LCB compared against the recorded mean prediction for each beta=0 arm",
            tolerance=1e-6,
            detail="" if not offenders else f"offenders: {offenders}",
        )
    )

    # Where beta > 0, the penalty must actually bite: LCB strictly below mu.
    positive = [
        (name, arm)
        for name, arm in arms.items()
        if isinstance(arm.get("arm", {}).get("beta"), (int, float))
        and float(arm["arm"]["beta"]) > 0.0
    ]
    not_penalised = [
        name
        for name, arm in positive
        if float(arm["validation"]["pic50_lcb_mean"]) >= float(arm["validation"]["pic50_mean_pred"])
    ]
    out.append(
        Finding(
            "lcb_penalises_whenever_beta_is_positive", "Step 10",
            "LCB strictly below the mean for every beta>0 arm",
            f"{len(positive) - len(not_penalised)}/{len(positive)} arms satisfy it",
            agrees=bool(positive) and not not_penalised,
            method="recorded LCB compared against the recorded mean prediction for each beta>0 arm",
            detail="" if not not_penalised else f"not penalised: {not_penalised}",
        )
    )

    # Monotonicity of the central claim.
    beta_table = pd.read_csv(RESULTS_DIR / "step10_beta_sensitivity.csv")
    betas = [float(b) for b in beta_table["beta"]]
    hacks = [float(str(v).split("±")[0].strip()) for v in beta_table["Reward hacking"]]
    order = np.argsort(betas)
    series = [hacks[i] for i in order]
    monotone = all(series[i] >= series[i + 1] for i in range(len(series) - 1))
    out.append(
        Finding(
            "reward_hacking_falls_monotonically_with_beta", "Step 10",
            "monotonic decrease", " -> ".join(f"{v:.3f}" for v in series),
            agrees=monotone,
            method="beta-sorted reward-hacking means read from the sensitivity table and tested for monotonicity",
        )
    )

    # The sharper claim: at the strongest penalty the ensemble returns to the
    # measured potency band.
    curated = pd.read_csv(PROCESSED_DATA_DIR / "egfr_ic50_curated.csv")
    pic50 = pd.to_numeric(
        curated[next(c for c in curated.columns if c.lower() == "pic50")], errors="coerce"
    ).dropna()
    p99 = float(pic50.quantile(0.99))
    preds = {
        float(r["beta"]): float(str(r["Predicted pIC50 (mean)"]).split("±")[0].strip())
        for _, r in beta_table.iterrows()
        if "Predicted pIC50 (mean)" in beta_table.columns
    }
    if preds:
        strongest = max(preds)
        out.append(
            Finding(
                "strongest_penalty_pulls_predictions_back_into_the_measured_band", "Step 10",
                f"beta={strongest:g} mean prediction below the measured 99th percentile {p99:.2f}",
                f"{preds[strongest]:.3f}",
                agrees=preds[strongest] < p99,
                method="99th percentile recomputed from the curated ChEMBL measurements and compared to the arm's mean prediction",
                detail="; ".join(f"beta={b:g}: {v:.2f}" for b, v in sorted(preds.items())),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Statistical summary
# ---------------------------------------------------------------------------
SUMMARY_METRICS: tuple[tuple[str, str, int], ...] = (
    ("mode1_cnn_affinity_mean", "GNINA CNNaffinity", 3),
    ("mode1_vina_kcal_mean", "Vina (kcal/mol)", 3),
    ("dockable_rate", "3D-embeddable", 3),
    ("topk_posebusters_all_pass_rate", "PoseBusters (of Top-K)", 3),
    ("topk_prolif_met769_hbond_rate", "MET769 H-bond (of Top-K)", 3),
    ("novelty_rate", "Novelty", 3),
    ("reward_hacking_joint_rate_mode1", "Reward hacking", 3),
    ("reward_hacking_joint_rate_best_vina", "Reward hacking (best pose)", 3),
    ("pic50_mean_pred", "Predicted pIC50", 3),
    ("qed_mean", "QED", 3),
    ("sa_score_mean", "SA score", 3),
)


def _with_topk_rates(validation: dict[str, Any]) -> dict[str, Any]:
    """Re-base the physics rates on the arm's own Top-K, not on what posed.

    A molecule that fails 3D embedding has no pose, so it silently leaves the
    denominator of any rate computed over posed ligands - which deletes an
    arm's worst proposals from its own scorecard. Step 10 records `n_topk`
    for exactly this reason; the summary re-derives the Top-K-denominated
    rates here rather than reading them from the published tables, so the
    figures in this report are independent of `src/ablation/report.py`.
    """
    out = dict(validation)
    n_topk = int(out.get("n_topk") or 0)
    n_poses = int(out.get("n_poses") or 0)
    if not n_topk:
        return out
    out["dockable_rate"] = round(n_poses / n_topk, 4)
    for source, target in (
        ("posebusters_all_pass_rate", "topk_posebusters_all_pass_rate"),
        ("prolif_met769_hbond_rate", "topk_prolif_met769_hbond_rate"),
    ):
        raw = out.get(source)
        if raw is not None:
            out[target] = round(float(raw) * n_poses / n_topk, 4)
    return out


def statistical_summary() -> pd.DataFrame:
    """mean +/- sample std across seeds, recomputed from the arm records.

    Sample std (`ddof=1`): the three seeds are a sample of the runs the
    pipeline could have produced, not the population of them. A single-seed
    cell gets NaN rather than 0 - unknown spread is not measured zero.
    """
    payload = _load_json(RESULTS_DIR / "step10_ablation_metrics.json")
    rows: list[dict[str, Any]] = []
    groups: dict[tuple[str, Any], list[dict[str, Any]]] = defaultdict(list)

    for arm in payload["arms"].values():
        label, beta = _arm_axis(arm)
        key = (label, None if label != "B3" else beta)
        groups[key].append(_with_topk_rates(arm["validation"]))

    for (label, beta), records in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] is None, kv[0][1])):
        row: dict[str, Any] = {
            "arm": label if beta is None else f"{label} (beta={beta:g})",
            "n_seeds": len(records),
        }
        for key, display, nd in SUMMARY_METRICS:
            values = [float(r[key]) for r in records if r.get(key) is not None and np.isfinite(float(r[key]))]
            if not values:
                row[display] = "—"
                continue
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
            row[display] = (
                f"{mean:.{nd}f} ± {std:.{nd}f}" if math.isfinite(std) else f"{mean:.{nd}f} (n=1)"
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
AUDITS: tuple[tuple[str, Callable[[dict[str, Any]], list[Finding]]], ...] = (
    ("Dataset integrity", audit_dataset),
    ("Oracle budget", audit_budget),
    ("Redocking validation", audit_redocking),
    ("Validated leads", audit_validated_leads),
    ("Potency ensemble", audit_potency_ensemble),
    ("Ablation matrix", audit_ablation),
)


def run_audit(verbose: bool = True) -> tuple[list[Finding], pd.DataFrame]:
    cfg = load_config()
    findings: list[Finding] = []
    for title, fn in AUDITS:
        if verbose:
            print(f"[{title}] ...", flush=True)
        try:
            section = fn(cfg)
        except Exception as exc:  # a check that cannot run is a failed check
            section = [
                Finding(
                    f"{title.lower().replace(' ', '_')}_could_not_run", title,
                    "check runs", f"{type(exc).__name__}: {exc}",
                    agrees=False, method="n/a",
                )
            ]
        findings.extend(section)
        if verbose:
            for f in section:
                print(f"   {f.status():<20} {f.check}")
    return findings, statistical_summary()


def write_report(findings: list[Finding], summary: pd.DataFrame) -> dict[str, Path]:
    n_pass = sum(1 for f in findings if f.agrees)
    n_fail = len(findings) - n_pass
    n_independent = sum(1 for f in findings if f.independent)

    payload = {
        "step": 12,
        "phase": "Independent reproducibility audit",
        "n_checks": len(findings),
        "n_passed": n_pass,
        "n_failed": n_fail,
        "n_independent": n_independent,
        "all_passed": n_fail == 0,
        "findings": [asdict(f) | {"status": f.status()} for f in findings],
    }
    AUDIT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    SUMMARY_CSV.write_text(summary.to_csv(index=False), encoding="utf-8")

    lines = [
        "# Step 12 — Independent reproducibility audit",
        "",
        f"**{n_pass} of {len(findings)} checks pass.** "
        f"{n_independent} recompute a published number from its source artefact; "
        f"the remainder check that artefacts agree with one another.",
        "",
        "| Check | Phase | Published | Recomputed | Status |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for f in findings:
        claim = str(f.claim)
        got = str(f.recomputed)
        claim = claim if len(claim) <= 58 else claim[:55] + "..."
        got = got if len(got) <= 58 else got[:55] + "..."
        lines.append(
            f"| `{f.check}` | {f.phase} | {claim} | {got} | **{f.status()}** |"
        )

    lines += ["", "## How each number was recomputed", ""]
    for f in findings:
        lines.append(f"- **`{f.check}`** — {f.method}" + (f" (tolerance {f.tolerance})" if f.tolerance else ""))
        if f.detail:
            lines.append(f"  - {f.detail}")

    lines += ["", "## Statistical summary (mean ± sample std across seeds)", ""]
    lines.append(summary.to_markdown(index=False))
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"json": AUDIT_JSON, "markdown": AUDIT_MD, "summary_csv": SUMMARY_CSV}


def main() -> int:
    findings, summary = run_audit(verbose=True)
    paths = write_report(findings, summary)
    n_fail = sum(1 for f in findings if not f.agrees)
    print()
    for key, path in paths.items():
        print(f"{key:<13} -> {path}")
    print()
    if n_fail:
        print(f"AUDIT FAILED: {n_fail} of {len(findings)} checks did not reproduce.")
        return 1
    print(f"AUDIT PASSED: all {len(findings)} checks reproduce.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
