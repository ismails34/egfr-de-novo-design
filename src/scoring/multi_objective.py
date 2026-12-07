"""Step 6 (Phase 2B): multi-objective drug-likeness and safety scorer.

This is the reward surface that Step 7's RL bridge, Step 8's active learning and
Step 10's ablation runner all score molecules through. It combines five
objectives:

    potency        mu(x) or LCB = mu(x) - beta*sigma(x)   from the Step 5 ensemble
    docking        predicted 3D score                     from the Step 6 surrogate
    qed            Bickerton drug-likeness                RDKit
    sa_score       Ertl synthetic accessibility           RDKit contrib
    admet_safety   min(P(not hERG blocker), P(not DILI))  src.scoring.admet

plus a multiplicative PAINS gate.

Two design decisions are load-bearing and both are documented in
`configs/experiment.yaml` under `multi_objective_scoring.desirability`:

1. **Smooth desirability, not hard thresholds.** Step 4 found that erlotinib -
   the approved reference drug - has QED 0.4179 and therefore *fails* the
   configured `qed_min_target: 0.60`. A hard gate would score the reference drug
   zero. Each objective is instead mapped through a logistic curve pinned at its
   10% and 90% points, so thresholds become soft shoulders and RL keeps a usable
   gradient everywhere.

2. **Weighted geometric mean, not weighted sum.** A weighted sum is
   compensatory: a molecule predicted to be extraordinarily potent can buy its
   way past a hERG liability. That is exactly the reward-hacking behaviour this
   project sets out to measure, so making it *easy* in the reward function would
   contaminate the result. The geometric mean makes every objective a necessary
   condition.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import QED, FilterCatalog

from src.utils.config import load_config

RDLogger.DisableLog("rdApp.*")

_SA_SCORE_DIR = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _SA_SCORE_DIR not in sys.path:
    sys.path.append(_SA_SCORE_DIR)
import sascorer  # noqa: E402  (requires the sys.path mutation above)

__all__ = [
    "DesirabilityCurve",
    "ScoringMode",
    "MultiObjectiveScorer",
    "compute_molecular_properties",
    "mode_from_ablation",
]

# Components that participate in the weighted aggregate, mapped to their
# `multi_objective_scoring.weights` key.
_WEIGHT_KEYS = {
    "potency": "potency_lcb",
    "docking": "docking_surrogate",
    "qed": "qed",
    "sa_score": "sa_score",
    "admet": "admet_safety",
}


# ---------------------------------------------------------------------------
# Desirability
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DesirabilityCurve:
    """Logistic desirability pinned at its 10% and 90% points.

        d(x) = 1 / (1 + exp(-k * (x - x0)))
        x0   = (at_10pct + at_90pct) / 2
        k    = 2*ln(9) / (at_90pct - at_10pct)

    Set `at_90pct < at_10pct` for objectives where smaller is better (SA-Score,
    or a Vina affinity in kcal/mol): `k` goes negative and the curve decreases.
    No branching, no sign flags at the call site.
    """

    at_10pct: float
    at_90pct: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.at_10pct) or not math.isfinite(self.at_90pct):
            raise ValueError(f"Non-finite desirability anchors: {self.at_10pct}, {self.at_90pct}")
        if self.at_10pct == self.at_90pct:
            raise ValueError(
                "at_10pct and at_90pct must differ; a degenerate curve is a step "
                "function and defeats the purpose of smooth desirability."
            )

    @property
    def midpoint(self) -> float:
        return 0.5 * (self.at_10pct + self.at_90pct)

    @property
    def steepness(self) -> float:
        return 2.0 * math.log(9.0) / (self.at_90pct - self.at_10pct)

    def __call__(self, x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        z = -self.steepness * (arr - self.midpoint)
        # Clip the exponent rather than the input: keeps the curve exact in the
        # region that matters and only saturates where it is already 0 or 1.
        return 1.0 / (1.0 + np.exp(np.clip(z, -700.0, 700.0)))

    def to_dict(self) -> dict[str, float]:
        return {
            "at_10pct": round(float(self.at_10pct), 6),
            "at_90pct": round(float(self.at_90pct), 6),
            "midpoint": round(float(self.midpoint), 6),
            "steepness": round(float(self.steepness), 6),
        }

    @classmethod
    def from_config(cls, section: dict[str, Any]) -> "DesirabilityCurve":
        return cls(at_10pct=float(section["at_10pct"]), at_90pct=float(section["at_90pct"]))


# ---------------------------------------------------------------------------
# Ablation modes
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScoringMode:
    """How one ablation arm (`B1`-`B4`) configures the reward."""

    name: str
    use_lcb: bool
    use_multi_objective: bool
    use_active_learning: bool
    beta: float
    single_member: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "use_lcb": self.use_lcb,
            "use_multi_objective": self.use_multi_objective,
            "use_active_learning": self.use_active_learning,
            "beta": self.beta,
            "single_member": self.single_member,
        }


def mode_from_ablation(
    ablation: str,
    config: dict[str, Any] | None = None,
    beta: float | None = None,
) -> ScoringMode:
    """Build a `ScoringMode` from the `ablations` block of experiment.yaml.

    Nothing about the arms is hardcoded here: `B1` is "naive" only because the
    YAML says `use_lcb: false, use_multi_objective: false`, so Step 10 can add or
    retune an arm without touching this module.
    """
    cfg = config if config is not None else load_config()
    arms = cfg["ablations"]
    if ablation not in arms:
        raise KeyError(f"Unknown ablation '{ablation}'. Available: {sorted(arms)}")
    arm = arms[ablation]
    use_lcb = bool(arm.get("use_lcb", False))
    default_beta = float(cfg["potency_surrogate"]["lcb_default_beta"])
    return ScoringMode(
        name=ablation,
        use_lcb=use_lcb,
        use_multi_objective=bool(arm.get("use_multi_objective", False)),
        use_active_learning=bool(arm.get("use_active_learning", False)),
        beta=float(beta if beta is not None else (default_beta if use_lcb else 0.0)),
        # B1 is explicitly the single-model baseline: no ensemble averaging at all,
        # otherwise it would already enjoy most of the ensemble's accuracy gain and
        # the comparison against B3 would understate what uncertainty buys.
        single_member=(not use_lcb and not bool(arm.get("use_multi_objective", False))),
    )


# ---------------------------------------------------------------------------
# Cheap RDKit properties
# ---------------------------------------------------------------------------
_PAINS_CATALOG: FilterCatalog.FilterCatalog | None = None


def _pains_catalog() -> FilterCatalog.FilterCatalog:
    global _PAINS_CATALOG
    if _PAINS_CATALOG is None:
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        _PAINS_CATALOG = FilterCatalog.FilterCatalog(params)
    return _PAINS_CATALOG


def compute_molecular_properties(smiles: Sequence[str]) -> pd.DataFrame:
    """QED, SA-Score, PAINS flag and heavy-atom count for a batch of SMILES."""
    catalog = _pains_catalog()
    rows: list[dict[str, Any]] = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi.strip() else None
        if mol is None or mol.GetNumHeavyAtoms() < 1:
            rows.append(
                {
                    "valid": False,
                    "qed": 0.0,
                    "sa_score": 10.0,
                    "pains": True,
                    "heavy_atoms": 0,
                }
            )
            continue
        try:
            qed_val = float(QED.qed(mol))
        except Exception:
            qed_val = 0.0
        try:
            sa_val = float(sascorer.calculateScore(mol))
        except Exception:
            sa_val = 10.0
        rows.append(
            {
                "valid": True,
                "qed": qed_val,
                "sa_score": sa_val,
                "pains": bool(catalog.HasMatch(mol)),
                "heavy_atoms": int(mol.GetNumHeavyAtoms()),
            }
        )
    return pd.DataFrame(rows, index=range(len(smiles)))


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------
class MultiObjectiveScorer:
    """Combine potency, docking, drug-likeness and safety into one reward."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        mode: str | ScoringMode = "B3",
        potency: Any | None = None,
        docking_surrogate: Any | None = None,
        admet: Any | None = None,
        docking_curve: DesirabilityCurve | None = None,
    ) -> None:
        self.config = config if config is not None else load_config()
        self.mode = mode if isinstance(mode, ScoringMode) else mode_from_ablation(mode, self.config)
        self.potency = potency
        self.docking_surrogate = docking_surrogate
        self.admet = admet

        des = self.config["multi_objective_scoring"]["desirability"]
        self.aggregation = str(des.get("aggregation", "weighted_geometric"))
        self.curves: dict[str, DesirabilityCurve] = {
            "potency": DesirabilityCurve.from_config(des["potency_pic50"]),
            "qed": DesirabilityCurve.from_config(des["qed"]),
            "sa_score": DesirabilityCurve.from_config(des["sa_score"]),
            "admet": DesirabilityCurve.from_config(des["admet_safety"]),
        }
        # The ADMET classifiers inherit the TDC training prior and their absolute
        # probabilities are shifted; if the predictor carries library-calibrated
        # anchors, they replace the absolute ones. See the note in experiment.yaml.
        if admet is not None and hasattr(admet, "desirability_anchors"):
            lo, hi = admet.desirability_anchors(self.config)
            self.curves["admet"] = DesirabilityCurve(at_10pct=lo, at_90pct=hi)
        if docking_curve is not None:
            self.curves["docking"] = docking_curve
        elif docking_surrogate is not None:
            curve = getattr(docking_surrogate, "desirability_curve", None)
            if curve is not None:
                self.curves["docking"] = curve

    # -- construction -------------------------------------------------------
    @classmethod
    def build(
        cls,
        mode: str | ScoringMode = "B3",
        split_seed: int = 42,
        config: dict[str, Any] | None = None,
        load_potency: bool = True,
        load_docking: bool = True,
        load_admet: bool = True,
        device: str = "auto",
    ) -> "MultiObjectiveScorer":
        """Load every available component from disk.

        Components are imported lazily so that a caller who only wants QED and
        SA (for example the Step 10 table generator) never pays to import torch
        or to move a D-MPNN onto the GPU.
        """
        cfg = config if config is not None else load_config()
        potency = docking = admet = None

        if load_potency:
            from src.models.potency_ensemble import PotencyEnsemble

            potency = PotencyEnsemble.load(split_seed=split_seed, config=cfg, device=device)
        if load_docking:
            try:
                from src.models.docking_surrogate import DockingSurrogate

                docking = DockingSurrogate.load(split_seed=split_seed, config=cfg, device=device)
            except FileNotFoundError:
                docking = None
        if load_admet:
            from src.scoring.admet import ADMETPredictor

            admet = ADMETPredictor.load(config=cfg)

        return cls(config=cfg, mode=mode, potency=potency, docking_surrogate=docking, admet=admet)

    # -- weights ------------------------------------------------------------
    def active_weights(self) -> dict[str, float]:
        """Weights for the components actually available, renormalised to sum 1.

        Renormalising matters: `B1` uses potency alone, and without this the
        aggregate would be `d_potency ** 0.30`, which is a different function of
        the same quantity and would make `B1` look artificially strong against
        the geometric mean of the other arms.
        """
        weights_cfg = self.config["multi_objective_scoring"]["weights"]
        active: dict[str, float] = {}

        if self.mode.use_multi_objective:
            components = ["potency", "docking", "qed", "sa_score", "admet"]
        else:
            components = ["potency"]

        for comp in components:
            if comp == "docking" and self.docking_surrogate is None:
                continue
            if comp == "admet" and self.admet is None:
                continue
            active[comp] = float(weights_cfg[_WEIGHT_KEYS[comp]])

        total = sum(active.values())
        if total <= 0.0:
            raise ValueError(f"No active scoring components for mode {self.mode.name}")
        return {k: v / total for k, v in active.items()}

    # -- scoring ------------------------------------------------------------
    def score(self, smiles: Sequence[str]) -> pd.DataFrame:
        """Score a batch of SMILES; returns one row per input, in input order."""
        smiles = list(smiles)
        if not smiles:
            return pd.DataFrame(columns=["smiles", "valid", "score"])

        props = compute_molecular_properties(smiles)
        out = pd.DataFrame({"smiles": smiles})
        out["valid"] = props["valid"].to_numpy()
        out["qed"] = props["qed"].to_numpy()
        out["sa_score"] = props["sa_score"].to_numpy()
        out["pains"] = props["pains"].to_numpy()
        out["heavy_atoms"] = props["heavy_atoms"].to_numpy()

        desirabilities: dict[str, np.ndarray] = {}

        # --- potency -------------------------------------------------------
        if self.potency is None:
            raise RuntimeError("MultiObjectiveScorer requires a potency model; none was supplied.")
        if self.mode.single_member:
            mean_pic50, pot_valid = self.potency.predict_single_member(smiles, member_index=0)
            std_pic50 = np.zeros_like(mean_pic50)
            lcb = mean_pic50.copy()
        else:
            batch = self.potency.predict(smiles, beta=self.mode.beta)
            mean_pic50 = batch.mean_pic50
            std_pic50 = batch.std_pic50
            lcb = batch.lcb_pic50
            pot_valid = batch.valid_mask

        out["pic50_mean"] = mean_pic50
        out["pic50_std"] = std_pic50
        out["pic50_lcb"] = lcb
        # B1/B2 set beta = 0, so `lcb` is numerically mu and this one line covers
        # every arm without a branch.
        potency_signal = lcb
        desirabilities["potency"] = self.curves["potency"](potency_signal) * pot_valid

        # --- docking -------------------------------------------------------
        if self.docking_surrogate is not None and self.mode.use_multi_objective:
            dock = self.docking_surrogate.predict(smiles)
            out["docking_pred"] = dock.mean_score
            out["docking_std"] = dock.std_score
            if "docking" not in self.curves:
                raise RuntimeError(
                    "A docking surrogate was supplied but no calibrated desirability "
                    "curve came with it. The docking scale is engine-dependent and "
                    "must be calibrated on the initial pool, never assumed."
                )
            desirabilities["docking"] = self.curves["docking"](dock.mean_score) * dock.valid_mask

        # --- drug-likeness & safety ----------------------------------------
        if self.mode.use_multi_objective:
            desirabilities["qed"] = self.curves["qed"](out["qed"].to_numpy())
            desirabilities["sa_score"] = self.curves["sa_score"](out["sa_score"].to_numpy())
            if self.admet is not None:
                admet_df = self.admet.predict_safety(smiles)
                for col in admet_df.columns:
                    if col.startswith("admet_") and col != "admet_valid":
                        out[col] = admet_df[col].to_numpy()
                desirabilities["admet"] = self.curves["admet"](
                    admet_df["admet_safety"].to_numpy()
                )

        for comp, values in desirabilities.items():
            out[f"d_{comp}"] = values

        # --- aggregate ------------------------------------------------------
        weights = self.active_weights()
        out["pains_factor"] = self._pains_factor(out["pains"].to_numpy())
        out["score"] = self._aggregate(desirabilities, weights) * out["pains_factor"].to_numpy()
        out.loc[~out["valid"].astype(bool), "score"] = 0.0
        out["mode"] = self.mode.name
        return out

    def aggregate_desirabilities(
        self,
        desirabilities: dict[str, np.ndarray],
        pains_factor: np.ndarray | None = None,
    ) -> np.ndarray:
        """Combine already-computed desirabilities with the live weights.

        Exposed for Step 8's acquisition function, which needs the reward
        recomputed with an OPTIMISTIC docking term (`mu + kappa*sigma`) in place
        of the mean. Routing that through the same aggregation the reward itself
        uses is the point: a second implementation could silently drift from the
        weighted-geometric contract that makes every objective necessary.
        """
        weights = self.active_weights()
        score = self._aggregate(desirabilities, weights)
        if pains_factor is not None:
            score = score * np.asarray(pains_factor, dtype=np.float64)
        return score

    def _pains_factor(self, pains: np.ndarray) -> np.ndarray:
        penalty = float(self.config["multi_objective_scoring"]["pains_penalty"])
        return np.where(pains.astype(bool), max(0.0, 1.0 - penalty), 1.0)

    def _aggregate(
        self,
        desirabilities: dict[str, np.ndarray],
        weights: dict[str, float],
    ) -> np.ndarray:
        missing = set(weights) - set(desirabilities)
        if missing:
            raise RuntimeError(f"Weighted components without a desirability: {sorted(missing)}")

        if self.aggregation == "weighted_arithmetic":
            total = np.zeros(len(next(iter(desirabilities.values()))), dtype=np.float64)
            for comp, w in weights.items():
                total += w * desirabilities[comp]
            return total

        if self.aggregation != "weighted_geometric":
            raise ValueError(
                f"Unknown aggregation '{self.aggregation}'; expected "
                "'weighted_geometric' or 'weighted_arithmetic'."
            )

        # Work in log space with a floor: exactly-zero desirability would send the
        # log to -inf and erase the contribution of every other objective, which
        # destroys the ranking among equally-bad molecules that RL needs early on.
        log_total = np.zeros(len(next(iter(desirabilities.values()))), dtype=np.float64)
        for comp, w in weights.items():
            log_total += w * np.log(np.clip(desirabilities[comp], 1e-9, 1.0))
        return np.exp(log_total)

    # -- introspection ------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        """Full, serialisable description of the reward surface, for the record."""
        return {
            "mode": self.mode.to_dict(),
            "aggregation": self.aggregation,
            "weights_active": {k: round(v, 6) for k, v in self.active_weights().items()},
            "curves": {name: curve.to_dict() for name, curve in self.curves.items()},
            "components_loaded": {
                "potency": self.potency is not None,
                "docking_surrogate": self.docking_surrogate is not None,
                "admet": self.admet is not None,
            },
        }
