"""Bound the effect of the stereochemical scaffold overlap on Step 5's metrics.

Step 4 defined Bemis-Murcko scaffolds with `MolToSmiles(scaffold)`, whose
default keeps stereochemistry. Under that definition the 80/10/10 split has
*zero* leakage, and `src/data/scaffold_split.py` asserts it.

The conventional Bemis-Murcko scaffold ignores stereochemistry: two
enantiomers of one ring system are the same chemotype. Flattening the
scaffolds collapses 3,306 scaffold identities to 3,201, and under that
stricter reading some test molecules share a chemotype with a training
molecule.

Disclosing that is necessary but not sufficient - the question a reader
actually has is whether it inflated the reported test numbers. This module
answers it by re-scoring the saved ensembles on the test fold and comparing
the full fold against the subset with no flattened-scaffold sibling in train.

    uv run python -m src.audit.leakage_impact

Inference only: no training, no new oracle calls. Each seed's ensemble is
loaded, used and released before the next (CLAUDE.md rule 2.3).
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.utils.config import load_config
from src.utils.paths import PROCESSED_DATA_DIR, RESULTS_DIR

RDLogger.DisableLog("rdApp.*")

OUT_JSON: Path = RESULTS_DIR / "step12_leakage_impact.json"


def flat_scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold with stereochemistry removed (the usual reading)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), isomericSmiles=False)
    except Exception:  # noqa: BLE001
        return ""


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "n": int(len(y_true)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
    }


def run(verbose: bool = True) -> dict[str, Any]:
    cfg = load_config()
    splits = pd.read_csv(PROCESSED_DATA_DIR / "egfr_scaffold_splits.csv")
    curated = pd.read_csv(PROCESSED_DATA_DIR / "egfr_ic50_curated.csv")

    sm_col = next(c for c in curated.columns if c.lower() in ("canonical_smiles", "smiles"))
    pic_col = next(c for c in curated.columns if c.lower() == "pic50")
    truth = dict(zip(curated[sm_col].astype(str), pd.to_numeric(curated[pic_col], errors="coerce")))

    if verbose:
        print("Flattening scaffolds (stereochemistry removed) ...", flush=True)
    splits["flat_scaffold"] = [flat_scaffold(s) for s in splits["smiles"].astype(str)]

    seeds = [int(s) for s in cfg["reproducibility"]["seeds"]]
    report: dict[str, Any] = {
        "step": 12,
        "question": (
            "Step 4's scaffolds keep stereochemistry, so the split is leak-free under its own "
            "definition. Under the conventional stereochemistry-agnostic Bemis-Murcko scaffold, "
            "do any test molecules share a chemotype with training molecules, and did that "
            "inflate the reported test metrics?"
        ),
        "n_scaffolds_with_stereochemistry": int(splits["scaffold"].nunique()),
        "n_scaffolds_flattened": int(splits["flat_scaffold"].nunique()),
        "per_seed": [],
    }

    for seed in seeds:
        col = f"split_seed{seed}"
        if col not in splits.columns:
            continue
        train_flat = set(splits.loc[splits[col] == "train", "flat_scaffold"])
        test = splits[splits[col] == "test"].copy()
        test["shares_chemotype_with_train"] = test["flat_scaffold"].isin(train_flat)

        smiles = test["smiles"].astype(str).tolist()
        y_true = np.array([truth.get(s, np.nan) for s in smiles], dtype=float)
        keep_truth = np.isfinite(y_true)

        if verbose:
            n_shared = int(test["shares_chemotype_with_train"].sum())
            print(
                f"[seed {seed}] test={len(test)}  sharing a flattened scaffold with train="
                f"{n_shared} ({100 * n_shared / max(len(test), 1):.1f}%)  scoring ...",
                flush=True,
            )

        from src.models.potency_ensemble import PotencyEnsemble

        model = PotencyEnsemble.load(split_seed=seed, config=cfg, device="auto")
        try:
            batch = model.predict(smiles)
            y_pred = np.asarray(batch.mean_pic50, dtype=float)
            sigma = np.asarray(batch.std_pic50, dtype=float)
            # A molecule the ensemble could not featurise has no prediction;
            # excluding it is honest, silently scoring a NaN is not.
            valid = np.asarray(batch.valid_mask, dtype=bool)
        finally:
            # Sequential models only: release before the next seed is loaded.
            try:
                model.release_gpu()
            except Exception:  # noqa: BLE001
                pass
            del model
            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

        shared = test["shares_chemotype_with_train"].to_numpy()
        keep = keep_truth & valid & np.isfinite(y_pred)
        m_all = _metrics(y_true[keep], y_pred[keep])
        clean = keep & ~shared
        dirty = keep & shared
        m_clean = _metrics(y_true[clean], y_pred[clean]) if clean.sum() else {}
        m_shared = _metrics(y_true[dirty], y_pred[dirty]) if dirty.sum() else {}

        entry = {
            "split_seed": seed,
            "n_test": int(len(test)),
            "n_sharing_flattened_scaffold_with_train": int(shared.sum()),
            "share_pct": round(100.0 * float(shared.sum()) / max(len(test), 1), 2),
            "test_all": m_all,
            "test_without_shared_chemotypes": m_clean,
            "test_shared_chemotypes_only": m_shared,
            "rmse_inflation": (
                round(m_clean["rmse"] - m_all["rmse"], 4) if m_clean else None
            ),
            "mean_sigma_shared": round(float(np.mean(sigma[dirty])), 4) if dirty.sum() else None,
            "mean_sigma_clean": round(float(np.mean(sigma[clean])), 4) if clean.sum() else None,
        }
        report["per_seed"].append(entry)
        if verbose:
            print(
                f"           RMSE all={m_all['rmse']:.4f}  "
                f"without shared={m_clean.get('rmse', float('nan')):.4f}  "
                f"shared only={m_shared.get('rmse', float('nan')):.4f}",
                flush=True,
            )

    if report["per_seed"]:
        infl = [e["rmse_inflation"] for e in report["per_seed"] if e["rmse_inflation"] is not None]
        report["rmse_inflation_mean"] = round(float(np.mean(infl)), 4) if infl else None
        report["rmse_inflation_max"] = round(float(np.max(infl)), 4) if infl else None
        report["verdict"] = (
            "The reported test RMSE is not materially inflated by the stereochemical "
            "scaffold overlap."
            if infl and max(infl) < 0.05
            else "The overlap moves the test RMSE enough to matter; report the clean-subset figure."
        )

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    report = run(verbose=True)
    print()
    print(json.dumps({k: v for k, v in report.items() if k != "per_seed"}, indent=2, ensure_ascii=False))
    print(f"\nwritten -> {OUT_JSON}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
