"""Step 6 (Phase 2B): local hERG / DILI safety surrogates.

Why this file exists instead of `admet-ai`
------------------------------------------
`admet-ai` is the obvious off-the-shelf choice, but it depends on **chemprop v1**
while the Step 5 potency ensemble is built on **chemprop 2.3.1**. The two cannot
coexist in one environment, and installing a second environment just to call two
binary classifiers would mean a subprocess bridge on the hot path of every RL
reward evaluation (Step 7 scores a batch of 64 molecules per step, for 150 steps,
for every ablation and seed - tens of thousands of calls).

So both endpoints are trained here from the frozen TDC datasets in
`data/external/`: Morgan fingerprint -> gradient-boosted trees. That is CPU-only,
in-process, costs milliseconds per batch, and adds no dependency beyond
scikit-learn, which Step 5 already pulled in.

Label convention
----------------
Both TDC datasets label **1 = toxic** (hERG blocker / DILI positive). Everything
this module returns is a *safety* probability, `P(class 0) = P(not toxic)`, so
that higher is always better and the multi-objective scorer never has to carry a
per-endpoint sign convention.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.utils.config import load_config
from src.utils.paths import PROJECT_ROOT

RDLogger.DisableLog("rdApp.*")

__all__ = [
    "ADMETPredictor",
    "ADMETEndpointMetrics",
    "featurize_morgan",
    "train_admet_models",
]


# ---------------------------------------------------------------------------
# Featurisation
# ---------------------------------------------------------------------------
def featurize_morgan(
    smiles: Sequence[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(X, valid_mask)` Morgan count fingerprints for a list of SMILES.

    Rows of `X` for invalid SMILES are left as zeros; `valid_mask` says which
    rows are meaningful. Callers must never silently treat an all-zero row as a
    real molecule - an unparseable SMILES is not a safe molecule.
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=int(radius), fpSize=int(n_bits))
    x = np.zeros((len(smiles), int(n_bits)), dtype=np.float32)
    valid = np.zeros(len(smiles), dtype=bool)
    for i, smi in enumerate(smiles):
        if not isinstance(smi, str) or not smi.strip():
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() < 1:
            continue
        x[i] = np.asarray(gen.GetCountFingerprintAsNumPy(mol), dtype=np.float32)
        valid[i] = True
    return x, valid


def _murcko(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return ""


def _scaffold_holdout(
    scaffolds: Sequence[str],
    test_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Group-disjoint train/test split by Murcko scaffold.

    A random split of a 475-molecule toxicity set leaks congeneric series across
    the split and inflates ROC-AUC by a wide margin, which would then be quoted
    in the thesis as evidence the safety model works. Splitting by scaffold is
    the same discipline Step 4 applied to the potency data.
    """
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    for idx, scf in enumerate(scaffolds):
        groups.setdefault(scf if scf else f"__acyclic_{idx}", []).append(idx)

    keys = list(groups.keys())
    rng.shuffle(keys)
    n_target = int(round(len(scaffolds) * float(test_fraction)))
    test_idx: list[int] = []
    for key in keys:
        if len(test_idx) >= n_target:
            break
        test_idx.extend(groups[key])
    test_set = set(test_idx)
    train_idx = [i for i in range(len(scaffolds)) if i not in test_set]
    return np.asarray(train_idx, dtype=int), np.asarray(sorted(test_set), dtype=int)


# ---------------------------------------------------------------------------
# Metrics / container
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ADMETEndpointMetrics:
    """Held-out performance of one safety endpoint."""

    endpoint: str
    n_total: int
    n_train: int
    n_test: int
    positive_rate: float
    roc_auc: float
    average_precision: float
    majority_class_baseline: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "n_total": self.n_total,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "positive_rate_toxic": round(self.positive_rate, 4),
            "roc_auc": round(self.roc_auc, 4),
            "average_precision": round(self.average_precision, 4),
            "majority_class_baseline": round(self.majority_class_baseline, 4),
        }


@dataclass
class ADMETPredictor:
    """Trained hERG + DILI safety classifiers, loaded once and reused."""

    models: dict[str, Any] = field(default_factory=dict)
    radius: int = 2
    n_bits: int = 2048
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Library-calibrated desirability anchors, filled in at training time.
    calibration: dict[str, float] = field(default_factory=dict)

    @property
    def endpoints(self) -> list[str]:
        return sorted(self.models.keys())

    def desirability_anchors(self, config: dict[str, Any] | None = None) -> tuple[float, float]:
        """Return the `(at_10pct, at_90pct)` pair the scorer should use.

        Falls back to the absolute anchors in the config when no calibration was
        stored, so an older model directory still loads - but the fallback is
        the regime documented in experiment.yaml as nearly non-discriminative,
        which is why training always writes the calibrated values.
        """
        cfg = config if config is not None else load_config()
        section = cfg["multi_objective_scoring"]["desirability"]["admet_safety"]
        mode = str(section.get("calibration", "absolute"))
        if mode == "library_percentile" and self.calibration:
            return float(self.calibration["at_10pct"]), float(self.calibration["at_90pct"])
        return float(section["at_10pct"]), float(section["at_90pct"])

    # -- persistence --------------------------------------------------------
    def save(self, model_dir: Path) -> Path:
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        for endpoint, model in self.models.items():
            with (model_dir / f"{endpoint}.pkl").open("wb") as fh:
                pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
        manifest = {
            "endpoints": self.endpoints,
            "morgan_radius": self.radius,
            "morgan_nbits": self.n_bits,
            "label_convention": "stored models predict P(toxic); callers receive P(safe) = 1 - P(toxic)",
            "metrics": self.metrics,
            "desirability_calibration": self.calibration,
        }
        (model_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return model_dir

    @classmethod
    def load(cls, config: dict[str, Any] | None = None) -> "ADMETPredictor":
        cfg = config if config is not None else load_config()
        admet_cfg = cfg["multi_objective_scoring"]["admet"]
        model_dir = PROJECT_ROOT / str(admet_cfg["model_dir"])
        manifest_path = model_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"No trained ADMET models at {model_dir}. Run "
                "`uv run python -m src.scoring.admet` first (Step 6)."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        models: dict[str, Any] = {}
        for endpoint in manifest["endpoints"]:
            with (model_dir / f"{endpoint}.pkl").open("rb") as fh:
                models[endpoint] = pickle.load(fh)
        return cls(
            models=models,
            radius=int(manifest["morgan_radius"]),
            n_bits=int(manifest["morgan_nbits"]),
            metrics=manifest.get("metrics", {}),
            calibration=manifest.get("desirability_calibration", {}),
        )

    # -- inference ----------------------------------------------------------
    def predict_safety(self, smiles: Sequence[str]) -> pd.DataFrame:
        """Return per-endpoint `P(safe)` plus their minimum, for a batch of SMILES.

        The aggregate is the **minimum** across endpoints, not the mean: a
        molecule that is clean on DILI but a potent hERG blocker is not half
        safe, it is unsafe. Taking the mean would let one endpoint mask the other.
        """
        smiles = list(smiles)
        x, valid = featurize_morgan(smiles, radius=self.radius, n_bits=self.n_bits)
        out = pd.DataFrame({"smiles": smiles, "admet_valid": valid})

        safe_cols: list[str] = []
        for endpoint in self.endpoints:
            col = f"admet_{endpoint.lower()}_safe"
            safe_cols.append(col)
            probs = np.zeros(len(smiles), dtype=np.float64)
            if valid.any():
                p_toxic = self.models[endpoint].predict_proba(x[valid])[:, 1]
                probs[valid] = 1.0 - p_toxic
            out[col] = probs

        out["admet_safety"] = out[safe_cols].min(axis=1) if safe_cols else 1.0
        # An unparseable molecule gets zero safety credit rather than a free pass.
        out.loc[~valid, safe_cols + ["admet_safety"]] = 0.0
        return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_admet_models(
    config: dict[str, Any] | None = None,
    seed: int | None = None,
    verbose: bool = True,
) -> ADMETPredictor:
    """Train and persist the hERG + DILI safety classifiers from the frozen TDC CSVs."""
    cfg = config if config is not None else load_config()
    admet_cfg = cfg["multi_objective_scoring"]["admet"]
    run_seed = int(seed if seed is not None else cfg["reproducibility"]["primary_seed"])

    radius = int(admet_cfg["morgan_radius"])
    n_bits = int(admet_cfg["morgan_nbits"])
    test_fraction = float(admet_cfg["test_fraction"])
    n_estimators = int(admet_cfg["n_estimators"])

    models: dict[str, Any] = {}
    metrics: dict[str, dict[str, Any]] = {}

    for endpoint in cfg["multi_objective_scoring"]["admet_endpoints"]:
        csv_path = PROJECT_ROOT / str(admet_cfg["datasets"][endpoint])
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Frozen TDC dataset missing: {csv_path}. Fetch it once with "
                "`scripts/fetch_tdc_admet.py` (Step 6)."
            )
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=["smiles", "label"]).reset_index(drop=True)

        x, valid = featurize_morgan(df["smiles"].tolist(), radius=radius, n_bits=n_bits)
        df = df.loc[valid].reset_index(drop=True)
        x = x[valid]
        y = df["label"].astype(int).to_numpy()

        scaffolds = [_murcko(s) for s in df["smiles"]]
        train_idx, test_idx = _scaffold_holdout(scaffolds, test_fraction, run_seed)

        model = HistGradientBoostingClassifier(
            max_iter=n_estimators,
            learning_rate=0.06,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=run_seed,
        )
        model.fit(x[train_idx], y[train_idx])

        p_test = model.predict_proba(x[test_idx])[:, 1]
        y_test = y[test_idx]
        majority = float(max(y_test.mean(), 1.0 - y_test.mean()))
        endpoint_metrics = ADMETEndpointMetrics(
            endpoint=endpoint,
            n_total=int(len(df)),
            n_train=int(len(train_idx)),
            n_test=int(len(test_idx)),
            positive_rate=float(y.mean()),
            roc_auc=float(roc_auc_score(y_test, p_test)),
            average_precision=float(average_precision_score(y_test, p_test)),
            majority_class_baseline=majority,
        )

        # Refit on everything: the held-out split exists to produce an honest
        # quality number, not to throw away 20% of an already small dataset.
        final = HistGradientBoostingClassifier(
            max_iter=n_estimators,
            learning_rate=0.06,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=run_seed,
        )
        final.fit(x, y)

        models[endpoint] = final
        metrics[endpoint] = endpoint_metrics.to_dict()
        if verbose:
            print(
                f"  {endpoint:<6} n={endpoint_metrics.n_total:<5} "
                f"scaffold-holdout ROC-AUC={endpoint_metrics.roc_auc:.4f} "
                f"AP={endpoint_metrics.average_precision:.4f} "
                f"(toxic oran {endpoint_metrics.positive_rate:.3f})"
            )

    predictor = ADMETPredictor(models=models, radius=radius, n_bits=n_bits, metrics=metrics)
    predictor.calibration = calibrate_on_library(predictor, cfg, verbose=verbose)
    predictor.save(PROJECT_ROOT / str(admet_cfg["model_dir"]))
    return predictor


def calibrate_on_library(
    predictor: "ADMETPredictor",
    config: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, float]:
    """Set the safety desirability anchors from the curated EGFR library.

    See the long note under `multi_objective_scoring.desirability.admet_safety`
    in experiment.yaml: the classifiers inherit the TDC training prior (68.8%
    hERG blockers), so absolute probability anchors leave the safety objective
    almost flat across real EGFR chemistry. Anchoring on percentiles of this
    library turns it back into a usable ranking signal.
    """
    cfg = config if config is not None else load_config()
    section = cfg["multi_objective_scoring"]["desirability"]["admet_safety"]
    if str(section.get("calibration", "absolute")) != "library_percentile":
        return {}

    from src.data.chembl_egfr import load_curated_dataset

    library = load_curated_dataset()
    safety = predictor.predict_safety(library["smiles"].astype(str).tolist())["admet_safety"]
    values = safety.to_numpy(dtype=float)
    anchors = {
        "at_10pct": float(np.percentile(values, float(section["library_percentile_at_10pct"]))),
        "at_90pct": float(np.percentile(values, float(section["library_percentile_at_90pct"]))),
        "library_n": int(len(values)),
        "library_median_safety": float(np.median(values)),
        "library_fraction_above_half": float((values > 0.5).mean()),
    }
    if verbose:
        print(
            f"  kalibrasyon (n={anchors['library_n']}): "
            f"d=0.10 -> P(safe)={anchors['at_10pct']:.4f}, "
            f"d=0.90 -> P(safe)={anchors['at_90pct']:.4f} "
            f"(kutuphane medyani {anchors['library_median_safety']:.4f})"
        )
    return anchors


def main() -> int:
    cfg = load_config()
    print("ADMET guvenlik vekilleri egitiliyor (hERG, DILI)...")
    predictor = train_admet_models(cfg)
    print(f"Kaydedildi: {PROJECT_ROOT / cfg['multi_objective_scoring']['admet']['model_dir']}")
    print(f"Endpoint'ler: {predictor.endpoints}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
