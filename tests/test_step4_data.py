"""Tests for Step 4: ChEMBL curation, replicate aggregation and scaffold splits.

The tests that matter most are the ones guarding scientific claims rather than
code paths:

* `test_real_splits_have_zero_scaffold_leakage` - if this ever fails, every
  reported R^2 and every uncertainty calibration curve downstream is optimistic
  and the thesis' central claim about out-of-distribution behaviour collapses.
* `test_pic50_matches_chembl_pchembl_value` - catches a unit error in the label,
  which would be invisible in any accuracy metric.
* `test_merge_replicates_*` - pin the aggregation rules that decide which
  molecules exist at all.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from src.data.chembl_egfr import (
    _ACTIVITY_FIELDS,
    merge_replicates,
    murcko_scaffold,
    pic50_from_nm,
    standardize_smiles,
)
from src.data.scaffold_split import (
    SplitResult,
    assert_no_scaffold_leakage,
    group_by_scaffold,
    scaffold_balanced_split,
)
from src.utils.config import load_config
from src.utils.paths import PROCESSED_DATA_DIR, RAW_DATA_DIR

ORGANIC = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I"}

CURATED_CSV = PROCESSED_DATA_DIR / "egfr_ic50_curated.csv"
SPLITS_CSV = PROCESSED_DATA_DIR / "egfr_scaffold_splits.csv"

requires_dataset = pytest.mark.skipif(
    not CURATED_CSV.exists() or not SPLITS_CSV.exists(),
    reason="run `python -m src.data.chembl_egfr` then `python -m src.data.scaffold_split`",
)


# ---------------------------------------------------------------------------
# Label arithmetic
# ---------------------------------------------------------------------------
def test_pic50_from_nm_known_values() -> None:
    assert pic50_from_nm(1.0) == pytest.approx(9.0)
    assert pic50_from_nm(1000.0) == pytest.approx(6.0)
    assert pic50_from_nm(1_000_000.0) == pytest.approx(3.0)
    # 41 nM is the first erlotinib-series record in ChEMBL; ChEMBL reports 7.39.
    assert pic50_from_nm(41.0) == pytest.approx(7.39, abs=0.005)


def test_pic50_from_nm_rejects_nonpositive() -> None:
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError):
            pic50_from_nm(bad)


# ---------------------------------------------------------------------------
# Structure standardisation
# ---------------------------------------------------------------------------
def test_standardize_strips_salts_and_neutralises() -> None:
    # Sodium aspirin must reduce to neutral aspirin.
    assert standardize_smiles("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]", ORGANIC) == (
        "CC(=O)Oc1ccccc1C(=O)O"
    )
    # A hydrochloride salt must lose the counter-ion.
    assert standardize_smiles("CCN.Cl", ORGANIC) == "CCN"


def test_standardize_is_idempotent_and_canonical() -> None:
    first = standardize_smiles("C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1", ORGANIC)
    assert first is not None
    assert standardize_smiles(first, ORGANIC) == first
    # Two spellings of the same molecule must converge.
    assert standardize_smiles("c1ccccc1", ORGANIC) == standardize_smiles("C1=CC=CC=C1", ORGANIC)


def test_standardize_rejects_invalid_and_inorganic() -> None:
    assert standardize_smiles("not_a_smiles", ORGANIC) is None
    assert standardize_smiles("", ORGANIC) is None
    # Organometallics cannot be docked or featurised meaningfully here.
    assert standardize_smiles("[Pt](Cl)(Cl)(N)N", ORGANIC) is None


def test_murcko_scaffold_of_erlotinib_is_the_anilinoquinazoline_core() -> None:
    scaffold = murcko_scaffold("C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1")
    assert scaffold == "c1ccc(Nc2ncnc3ccccc23)cc1"
    # Acyclic molecules have no scaffold.
    assert murcko_scaffold("CCCCO") == ""
    assert murcko_scaffold("not_a_smiles") == ""


# ---------------------------------------------------------------------------
# Replicate aggregation
# ---------------------------------------------------------------------------
def _activity_frame(rows: list[tuple[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "smiles": smiles,
                "pic50": value,
                "molecule_chembl_id": f"CHEMBL_{smiles}",
                "document_chembl_id": f"DOC{i}",
            }
            for i, (smiles, value) in enumerate(rows)
        ]
    )


def test_merge_replicates_takes_median_of_consistent_values() -> None:
    df = _activity_frame([("CCO", 7.0), ("CCO", 7.2), ("CCO", 7.4)])
    merged = merge_replicates(df, max_std_pic50=1.0)
    assert len(merged) == 1
    assert merged.loc[0, "pic50"] == pytest.approx(7.2)
    assert merged.loc[0, "n_measurements"] == 3
    assert merged.loc[0, "n_outliers_trimmed"] == 0


def test_merge_replicates_trims_outliers_beyond_window() -> None:
    # Four tight values plus one measurement 3 log units away.
    df = _activity_frame(
        [("CCO", 7.0), ("CCO", 7.1), ("CCO", 7.2), ("CCO", 7.3), ("CCO", 10.2)]
    )
    merged = merge_replicates(df, max_std_pic50=0.5, outlier_max_deviation=1.5)
    assert len(merged) == 1, "molecule should survive once the outlier is trimmed"
    assert merged.loc[0, "n_outliers_trimmed"] == 1
    assert merged.loc[0, "n_measurements"] == 4
    assert merged.loc[0, "n_measurements_raw"] == 5
    assert merged.loc[0, "pic50_max"] == pytest.approx(7.3)


def test_merge_replicates_narrows_a_wide_spread_to_its_core() -> None:
    """A wide but unimodal spread is narrowed to the values around the median.

    This is the behaviour that keeps erlotinib - 59 measurements spanning
    pIC50 5.2-10.5 - in the library: the tails are dropped and the core is
    aggregated. It is deliberately documented by a test, because it is the most
    consequential judgement call in the whole curation pipeline.
    """
    df = _activity_frame([("CCO", v) for v in (5.0, 6.0, 7.0, 8.0, 9.0)])
    merged = merge_replicates(df, max_std_pic50=1.0, outlier_max_deviation=1.5)

    assert len(merged) == 1
    assert merged.loc[0, "pic50"] == pytest.approx(7.0)
    # 5.0 and 9.0 are exactly 2.0 from the median, so both are trimmed.
    assert merged.loc[0, "n_measurements"] == 3
    assert merged.loc[0, "n_outliers_trimmed"] == 2


def test_merge_replicates_drops_bimodal_measurements() -> None:
    """Two tight clusters 5 log units apart cannot be rescued by trimming.

    The median falls in the empty gap between them, so nothing lies inside the
    trimming window, the full set is kept, and the consistency threshold then
    correctly discards the molecule: its true potency is unknowable.
    """
    df = _activity_frame(
        [("CCO", v) for v in (4.0, 4.1, 4.2, 9.0, 9.1, 9.2)]
    )
    merged = merge_replicates(df, max_std_pic50=1.0, outlier_max_deviation=1.5)
    assert merged.empty


def test_merge_replicates_does_not_trim_tiny_groups() -> None:
    """With two disagreeing values there is no basis for picking a winner."""
    df = _activity_frame([("CCO", 5.0), ("CCO", 9.0)])
    merged = merge_replicates(
        df, max_std_pic50=1.0, outlier_max_deviation=1.5, min_measurements_for_trimming=3
    )
    assert merged.empty, "neither value may be silently discarded"


def test_merge_replicates_keeps_singletons() -> None:
    df = _activity_frame([("CCO", 7.0), ("CCN", 8.0)])
    merged = merge_replicates(df, max_std_pic50=1.0)
    assert len(merged) == 2
    assert set(merged["pic50_std"]) == {0.0}


# ---------------------------------------------------------------------------
# Scaffold splitting
# ---------------------------------------------------------------------------
def test_group_by_scaffold_collects_indices() -> None:
    groups = group_by_scaffold(["A", "B", "A", "", "B", "A"])
    assert groups["A"] == [0, 2, 5]
    assert groups["B"] == [1, 4]
    assert groups[""] == [3]


def _synthetic_scaffolds(n_groups: int = 200, per_group: int = 5) -> list[str]:
    return [f"S{i}" for i in range(n_groups) for _ in range(per_group)]


def test_scaffold_split_respects_ratios_and_covers_everything() -> None:
    scaffolds = _synthetic_scaffolds()
    split = scaffold_balanced_split(scaffolds, seed=42, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)

    n = len(scaffolds)
    assert len(split.train_idx) + len(split.val_idx) + len(split.test_idx) == n
    assert len(split.train_idx) == pytest.approx(0.8 * n, abs=per_group_tolerance(scaffolds))
    assert len(split.val_idx) == pytest.approx(0.1 * n, abs=per_group_tolerance(scaffolds))


def per_group_tolerance(scaffolds: list[str]) -> int:
    """Greedy group assignment can miss the exact ratio by up to one group."""
    from collections import Counter

    return max(Counter(scaffolds).values())


def test_scaffold_split_never_leaks_a_scaffold() -> None:
    scaffolds = _synthetic_scaffolds()
    for seed in (42, 1337, 2026):
        split = scaffold_balanced_split(
            scaffolds, seed=seed, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1
        )
        assert_no_scaffold_leakage(scaffolds, split)


def test_scaffold_split_is_deterministic_per_seed() -> None:
    scaffolds = _synthetic_scaffolds()
    a = scaffold_balanced_split(scaffolds, 42, 0.8, 0.1, 0.1)
    b = scaffold_balanced_split(scaffolds, 42, 0.8, 0.1, 0.1)
    assert a.test_idx == b.test_idx


def test_different_seeds_give_different_splits() -> None:
    scaffolds = _synthetic_scaffolds()
    a = scaffold_balanced_split(scaffolds, 42, 0.8, 0.1, 0.1)
    b = scaffold_balanced_split(scaffolds, 1337, 0.8, 0.1, 0.1)
    assert a.test_idx != b.test_idx, "seeds must produce genuinely different folds"


def test_scaffold_split_rejects_bad_ratios() -> None:
    with pytest.raises(ValueError):
        scaffold_balanced_split(["A", "B"], seed=1, train_ratio=0.8, val_ratio=0.3, test_ratio=0.1)


def test_leakage_detector_actually_detects_leakage() -> None:
    """A deliberately leaky split must be rejected - otherwise the guard is useless."""
    scaffolds = ["A", "A", "B", "B"]
    leaky = SplitResult(
        seed=0,
        train_idx=[0, 2],
        val_idx=[3],
        test_idx=[1],  # scaffold "A" now spans train and test
        n_scaffolds_train=2,
        n_scaffolds_val=1,
        n_scaffolds_test=1,
        n_singleton_scaffolds=0,
    )
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_scaffold_leakage(scaffolds, leaky)


def test_leakage_detector_rejects_incomplete_coverage() -> None:
    scaffolds = ["A", "B", "C"]
    incomplete = SplitResult(
        seed=0,
        train_idx=[0],
        val_idx=[1],
        test_idx=[],
        n_scaffolds_train=1,
        n_scaffolds_val=1,
        n_scaffolds_test=0,
        n_singleton_scaffolds=3,
    )
    with pytest.raises(AssertionError):
        assert_no_scaffold_leakage(scaffolds, incomplete)


# ---------------------------------------------------------------------------
# Tests against the generated dataset
# ---------------------------------------------------------------------------
@requires_dataset
def test_curated_dataset_is_well_formed() -> None:
    df = pd.read_csv(CURATED_CSV, keep_default_na=False, na_values=[""])
    cfg = load_config()
    ds = cfg["dataset"]

    assert len(df) > 5000, "EGFR should yield thousands of curated molecules"
    assert df["smiles"].is_unique, "one row per unique structure"
    assert df["pic50"].notna().all()
    assert df["pic50"].between(float(ds["pic50_min"]), float(ds["pic50_max"])).all()
    assert (df["pic50_std"] <= float(ds["duplicate_max_std_pic50"]) + 1e-9).all()
    assert df["heavy_atoms"].between(
        int(ds["min_heavy_atoms"]), int(ds["max_heavy_atoms"])
    ).all()
    assert df["qed"].between(0.0, 1.0).all()
    assert (df["n_measurements"] >= 1).all()
    assert (df["n_measurements"] <= df["n_measurements_raw"]).all()


@requires_dataset
def test_real_splits_have_zero_scaffold_leakage() -> None:
    """The single most important test in Step 4.

    Scaffold leakage would make the Step 5 ensemble look accurate on chemistry
    it has effectively already seen, which in turn would make sigma(x) look
    well-behaved exactly where the LCB reward needs it to grow.
    """
    assignments = pd.read_csv(SPLITS_CSV, keep_default_na=False)
    seeds = [int(s) for s in load_config()["reproducibility"]["seeds"]]

    for seed in seeds:
        column = f"split_seed{seed}"
        assert column in assignments.columns, f"missing split for seed {seed}"

        folds = {
            name: set(assignments.loc[assignments[column] == name, "scaffold"])
            for name in ("train", "val", "test")
        }
        assert folds["train"] & folds["test"] == set(), f"train/test leakage at seed {seed}"
        assert folds["train"] & folds["val"] == set(), f"train/val leakage at seed {seed}"
        assert folds["val"] & folds["test"] == set(), f"val/test leakage at seed {seed}"

        counts = assignments[column].value_counts()
        n = len(assignments)
        assert counts["train"] / n == pytest.approx(0.80, abs=0.02)
        assert counts["val"] / n == pytest.approx(0.10, abs=0.02)
        assert counts["test"] / n == pytest.approx(0.10, abs=0.02)


@requires_dataset
def test_splits_cover_the_dataset_exactly_once() -> None:
    df = pd.read_csv(CURATED_CSV, keep_default_na=False, na_values=[""])
    assignments = pd.read_csv(SPLITS_CSV, keep_default_na=False)
    assert len(assignments) == len(df)
    assert set(assignments["smiles"]) == set(df["smiles"])
    for seed in load_config()["reproducibility"]["seeds"]:
        labels = assignments[f"split_seed{seed}"]
        assert set(labels.unique()) == {"train", "val", "test"}


@requires_dataset
def test_reference_drug_survives_curation() -> None:
    """Erlotinib must be in the library, otherwise B0 has no potency reference."""
    cfg = load_config()
    reference = standardize_smiles(
        str(cfg["target"]["reference_drug_smiles"]),
        {str(e) for e in cfg["dataset"]["allowed_elements"]},
    )
    df = pd.read_csv(CURATED_CSV, keep_default_na=False, na_values=[""])
    hit = df[df["smiles"] == reference]
    assert len(hit) == 1, "erlotinib is missing from the curated dataset"
    # Aggregated across assay formats erlotinib lands in the mid-7s; a value far
    # outside this band would mean the aggregation rules changed character.
    assert 6.5 <= float(hit.iloc[0]["pic50"]) <= 8.0


@pytest.mark.network
@pytest.mark.slow
def test_pic50_matches_chembl_pchembl_value() -> None:
    """Cross-check our derived label against ChEMBL's own pChEMBL value.

    A silent nM/uM mix-up would shift every label by exactly 3 log units and
    would not show up in any accuracy metric, because the model would simply
    learn the shifted scale.
    """
    cfg = load_config()
    cache = (
        RAW_DATA_DIR
        / f"chembl_{cfg['target']['chembl_target_id']}_"
        f"{cfg['dataset']['bioactivity_types'][0]}_activities.json.gz"
    )
    if not cache.exists():
        pytest.skip("raw ChEMBL cache not present; run src.data.chembl_egfr first")

    with gzip.open(cache, "rt", encoding="utf-8") as fh:
        records = json.load(fh)

    checked = 0
    for record in records:
        value = record.get("standard_value")
        pchembl = record.get("pchembl_value")
        if not value or not pchembl or record.get("standard_units") != "nM":
            continue
        ours = pic50_from_nm(float(value))
        theirs = float(pchembl)
        assert math.isclose(ours, theirs, abs_tol=0.02), (
            f"pIC50 mismatch for activity {record.get('activity_id')}: "
            f"ours {ours:.3f} vs ChEMBL {theirs:.3f}"
        )
        checked += 1
        if checked >= 2000:
            break

    assert checked > 100, "not enough comparable records to validate the label"


@requires_dataset
def test_b0_baseline_report_is_complete() -> None:
    path = Path("results") / "step4_b0_baseline.json"
    if not path.exists():
        pytest.skip("run `python -m src.data.b0_baseline` first")

    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["variant"] == "B0"
    assert report["library"]["n_molecules"] > 5000
    assert report["distributions"]["pic50"]["median"] is not None
    assert report["reference_drug"]["present_in_library"] is True
    assert report["target"]["wild_type_only"] is True
    assert report["scaffold_splits"]["seeds"]

    # Both redocking criteria must be recorded, so the stricter top-1 figure
    # cannot quietly disappear from the comparison.
    struct = report["erlotinib_structural_reference"]
    if struct.get("available"):
        assert struct["rmsd_top1"]["mean"] is not None
        assert struct["rmsd_best_over_modes"]["mean"] is not None


def test_activity_fields_requested_cover_every_curation_rule() -> None:
    """Every field a curation rule reads must actually be requested from the API."""
    required = {
        "standard_type",
        "assay_type",
        "standard_units",
        "standard_relation",
        "standard_flag",
        "target_organism",
        "data_validity_comment",
        "assay_variant_mutation",
        "potential_duplicate",
        "standard_value",
        "canonical_smiles",
        "molecule_chembl_id",
        "document_chembl_id",
    }
    missing = required - set(_ACTIVITY_FIELDS)
    assert not missing, f"curation reads fields that are never downloaded: {missing}"
