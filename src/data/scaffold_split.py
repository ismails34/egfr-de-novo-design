"""Step 4 (Phase 1): deterministic Bemis-Murcko scaffold splitting.

Why not a random split
----------------------
A random train/test split of a congeneric medicinal-chemistry series puts close
analogues of the same chemical series on both sides of the split. The model then
scores well by memorising the series, and the reported R^2 says nothing about
whether it can predict a *new* scaffold. Since this project's whole point is to
generate novel scaffolds, a random split would make every downstream metric -
including the uncertainty calibration the LCB reward depends on - optimistic in
precisely the regime we care about.

The scaffold-balanced split used here follows the Chemprop / MoleculeNet
protocol: molecules are grouped by Bemis-Murcko scaffold, groups larger than
half a held-out fold are routed to train first (so val/test stay chemically
diverse rather than dominated by one series), the remaining groups are shuffled
with the run seed, and groups are then assigned greedily to train, val and test.

Because assignment happens at **group** granularity and no group is ever split,
zero scaffold leakage is a structural guarantee, not something we hope for.
`assert_no_scaffold_leakage` re-checks it anyway, and a unit test locks it down.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.utils.config import load_config
from src.utils.paths import PROCESSED_DATA_DIR

SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class SplitResult:
    """Index assignment for one seed, plus the statistics used to report it."""

    seed: int
    train_idx: list[int]
    val_idx: list[int]
    test_idx: list[int]
    n_scaffolds_train: int
    n_scaffolds_val: int
    n_scaffolds_test: int
    n_singleton_scaffolds: int

    @property
    def sizes(self) -> dict[str, int]:
        return {
            "train": len(self.train_idx),
            "val": len(self.val_idx),
            "test": len(self.test_idx),
        }

    def as_series(self, n_rows: int) -> pd.Series:
        """Return a length-`n_rows` Series of 'train' / 'val' / 'test' labels."""
        labels = pd.Series(["" for _ in range(n_rows)], dtype="object")
        for name, indices in zip(SPLIT_NAMES, (self.train_idx, self.val_idx, self.test_idx)):
            labels.iloc[list(indices)] = name
        if (labels == "").any():
            raise RuntimeError("Split did not cover every row")
        return labels


def group_by_scaffold(scaffolds: Sequence[str]) -> dict[str, list[int]]:
    """Map each scaffold SMILES to the row indices that share it.

    Acyclic molecules have an empty Bemis-Murcko scaffold and therefore all land
    in a single group keyed by `""`. That is deliberate: they are not analogues
    of each other, but they also cannot be separated by scaffold, so treating
    them as one indivisible group is the conservative choice - it keeps them out
    of two folds at once.
    """
    groups: dict[str, list[int]] = {}
    for index, scaffold in enumerate(scaffolds):
        groups.setdefault("" if scaffold is None else str(scaffold), []).append(index)
    return groups


def scaffold_balanced_split(
    scaffolds: Sequence[str],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> SplitResult:
    """Assign scaffold groups to train/val/test without ever splitting a group."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    n = len(scaffolds)
    if n == 0:
        raise ValueError("Cannot split an empty dataset")

    train_size = train_ratio * n
    val_size = val_ratio * n
    test_size = test_ratio * n

    groups = group_by_scaffold(scaffolds)
    index_sets = list(groups.values())

    # Large series go to train first, so the held-out folds are not swamped by a
    # single over-represented scaffold.
    big_sets: list[list[int]] = []
    small_sets: list[list[int]] = []
    for index_set in index_sets:
        if len(index_set) > val_size / 2 or len(index_set) > test_size / 2:
            big_sets.append(index_set)
        else:
            small_sets.append(index_set)

    rng = random.Random(seed)
    rng.shuffle(big_sets)
    rng.shuffle(small_sets)
    ordered = big_sets + small_sets

    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    scaffolds_per_split = {"train": 0, "val": 0, "test": 0}

    for index_set in ordered:
        if len(train) + len(index_set) <= train_size:
            train.extend(index_set)
            scaffolds_per_split["train"] += 1
        elif len(val) + len(index_set) <= val_size:
            val.extend(index_set)
            scaffolds_per_split["val"] += 1
        else:
            test.extend(index_set)
            scaffolds_per_split["test"] += 1

    return SplitResult(
        seed=seed,
        train_idx=sorted(train),
        val_idx=sorted(val),
        test_idx=sorted(test),
        n_scaffolds_train=scaffolds_per_split["train"],
        n_scaffolds_val=scaffolds_per_split["val"],
        n_scaffolds_test=scaffolds_per_split["test"],
        n_singleton_scaffolds=sum(1 for s in index_sets if len(s) == 1),
    )


def assert_no_scaffold_leakage(scaffolds: Sequence[str], split: SplitResult) -> None:
    """Fail loudly if any scaffold appears in more than one fold."""
    sets = {
        name: {str(scaffolds[i]) for i in indices}
        for name, indices in zip(
            SPLIT_NAMES, (split.train_idx, split.val_idx, split.test_idx)
        )
    }

    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        overlap = sets[a] & sets[b]
        if overlap:
            sample = sorted(overlap)[:3]
            raise AssertionError(
                f"Scaffold leakage between {a} and {b}: {len(overlap)} shared "
                f"scaffolds, e.g. {sample}"
            )

    covered = len(split.train_idx) + len(split.val_idx) + len(split.test_idx)
    if covered != len(scaffolds):
        raise AssertionError(f"Split covers {covered} of {len(scaffolds)} molecules")

    all_indices = set(split.train_idx) | set(split.val_idx) | set(split.test_idx)
    if len(all_indices) != len(scaffolds):
        raise AssertionError("Split folds overlap at the molecule level")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build_splits(
    dataset: pd.DataFrame,
    config: dict[str, Any] | None = None,
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Produce one scaffold split per project seed and verify each one."""
    cfg = config if config is not None else load_config()
    repro = cfg["reproducibility"]
    ratios = repro["split_ratios"]
    seeds = [int(s) for s in repro["seeds"]]

    if str(repro.get("split_method")) != "bemis_murcko_scaffold":
        raise ValueError(
            "reproducibility.split_method must be 'bemis_murcko_scaffold'; "
            f"got {repro.get('split_method')!r}"
        )

    if "scaffold" not in dataset.columns:
        raise ValueError("dataset is missing the 'scaffold' column (run chembl_egfr first)")

    scaffolds = dataset["scaffold"].fillna("").astype(str).tolist()

    assignments = dataset[["smiles", "scaffold"]].copy()
    summary: dict[str, Any] = {
        "split_method": "bemis_murcko_scaffold_balanced",
        "ratios": {k: float(v) for k, v in ratios.items()},
        "n_molecules": len(dataset),
        "n_scaffolds": len(set(scaffolds)),
        "seeds": {},
    }

    for seed in seeds:
        split = scaffold_balanced_split(
            scaffolds,
            seed=seed,
            train_ratio=float(ratios["train"]),
            val_ratio=float(ratios["val"]),
            test_ratio=float(ratios["test"]),
        )
        assert_no_scaffold_leakage(scaffolds, split)
        assignments[f"split_seed{seed}"] = split.as_series(len(dataset)).to_numpy()

        fold_stats = {}
        for name in SPLIT_NAMES:
            mask = assignments[f"split_seed{seed}"] == name
            fold = dataset[mask.to_numpy()]
            fold_stats[name] = {
                "n_molecules": int(len(fold)),
                "n_scaffolds": int(fold["scaffold"].nunique()),
                "pic50_mean": round(float(fold["pic50"].mean()), 4),
                "pic50_std": round(float(fold["pic50"].std(ddof=0)), 4),
                "pic50_max": round(float(fold["pic50"].max()), 4),
            }

        summary["seeds"][str(seed)] = {
            "sizes": split.sizes,
            "scaffold_groups_per_fold": {
                "train": split.n_scaffolds_train,
                "val": split.n_scaffolds_val,
                "test": split.n_scaffolds_test,
            },
            "n_singleton_scaffolds": split.n_singleton_scaffolds,
            "folds": fold_stats,
            "leakage_verified": True,
        }

    out_dir = Path(output_dir) if output_dir is not None else PROCESSED_DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "egfr_scaffold_splits.csv"
    assignments.to_csv(csv_path, index=False)
    summary["assignments_csv"] = str(csv_path)

    json_path = out_dir / "egfr_scaffold_splits_summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["summary_json"] = str(json_path)

    return assignments, summary


def load_split(
    seed: int,
    dataset: pd.DataFrame | None = None,
    assignments_path: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Return {'train': df, 'val': df, 'test': df} for one seed.

    Step 5 (potency ensemble) and Step 10 (ablations) should obtain their folds
    from here rather than re-implementing the split.
    """
    from src.data.chembl_egfr import load_curated_dataset

    data = dataset if dataset is not None else load_curated_dataset()
    path = (
        Path(assignments_path)
        if assignments_path is not None
        else PROCESSED_DATA_DIR / "egfr_scaffold_splits.csv"
    )
    if not path.exists():
        raise FileNotFoundError(
            f"Split assignments not found: {path}. Run `python -m src.data.scaffold_split` first."
        )

    assignments = pd.read_csv(path)
    column = f"split_seed{seed}"
    if column not in assignments.columns:
        available = [c for c in assignments.columns if c.startswith("split_seed")]
        raise ValueError(f"No split for seed {seed}. Available: {available}")

    merged = data.merge(assignments[["smiles", column]], on="smiles", how="left")
    if merged[column].isna().any():
        raise RuntimeError(
            "Some molecules have no split assignment - dataset and splits are out of sync. "
            "Re-run src.data.chembl_egfr then src.data.scaffold_split."
        )

    return {name: merged[merged[column] == name].reset_index(drop=True) for name in SPLIT_NAMES}


def main() -> int:
    from src.data.chembl_egfr import load_curated_dataset

    dataset = load_curated_dataset()
    _, summary = build_splits(dataset)

    print(f"molecules {summary['n_molecules']}  scaffolds {summary['n_scaffolds']}")
    for seed, info in summary["seeds"].items():
        sizes = info["sizes"]
        groups = info["scaffold_groups_per_fold"]
        print(
            f"  seed {seed:>5}: "
            f"train {sizes['train']:>5} ({groups['train']} scaffolds)  "
            f"val {sizes['val']:>4} ({groups['val']})  "
            f"test {sizes['test']:>4} ({groups['test']})  "
            f"leakage {'none' if info['leakage_verified'] else 'FOUND'}"
        )
    print(f"written: {summary['assignments_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
