"""Step 6/8: cheap D-MPNN surrogate for the expensive 3D docking oracle.

The project's budget claim is that only `N = 1000` real 3D docking calls are
ever made. That is only useful if something can score the millions of molecules
RL proposes in between, which is this surrogate's job: a small Chemprop v2
D-MPNN ensemble trained on whatever real docking scores the ledger holds.

Two things make it different from the Step 5 potency ensemble, and both matter:

* **It is small on purpose.** It starts from ~400 labels, not 7228. A
  300-dimensional 5-member ensemble would fit that perfectly and report a
  confidently small sigma - and Step 8's acquisition function reads exactly that
  sigma to decide where to spend the remaining 600 oracle calls. An overconfident
  surrogate does not merely predict badly, it stops the active learning from
  exploring.

* **It is retrained, not frozen.** Step 8 appends 200 fresh docking scores per
  round and calls `train_docking_surrogate` again. The train/val/test assignment
  is therefore derived deterministically from a hash of each molecule's ID rather
  than from a shuffle of the current dataframe, so a molecule keeps its fold as
  the dataset grows and round-3 metrics stay comparable with round-1 metrics.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from chemprop import data as cp_data
from chemprop import featurizers as cp_featurizers
from chemprop import models as cp_models
from lightning.pytorch.callbacks import EarlyStopping
from rdkit import Chem, RDLogger
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.docking.campaign import docking_score_column, load_campaign_frame
from src.models.potency_ensemble import (
    _BestValStateCallback,
    _load_member_checkpoint,
    _predict_dataset_with_model,
    _save_member_checkpoint,
    build_dmpnn_member,
)
from src.scoring.multi_objective import DesirabilityCurve
from src.utils.config import load_config
from src.utils.paths import PROJECT_ROOT, RESULTS_DIR

RDLogger.DisableLog("rdApp.*")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning, module="lightning")

__all__ = [
    "DockingSurrogate",
    "DockingPredictionBatch",
    "DockingSurrogateReport",
    "assign_fold",
    "train_docking_surrogate",
]


# ---------------------------------------------------------------------------
# Deterministic, growth-stable folds
# ---------------------------------------------------------------------------
def assign_fold(
    mol_id: str,
    split_seed: int,
    train_ratio: float,
    val_ratio: float,
) -> str:
    """Map a molecule ID to train/val/test by hash, independently of dataset size.

    Using a hash rather than `DataFrame.sample` means that when Step 8 grows the
    dataset from 400 to 600 to 800 to 1000, every molecule stays in the fold it
    started in. Otherwise a molecule could sit in test in round 1 and in train in
    round 2, and the reported round-over-round improvement would partly be
    leakage rather than learning.
    """
    digest = hashlib.sha256(f"{split_seed}:{mol_id}".encode("utf-8")).digest()
    # 53 bits keeps the ratio exact in float64 without bias from modulo folding.
    frac = int.from_bytes(digest[:7], "big") / float(1 << 56)
    if frac < train_ratio:
        return "train"
    if frac < train_ratio + val_ratio:
        return "val"
    return "test"


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DockingPredictionBatch:
    """Batch inference output; `mean_score` is oriented so HIGHER IS BETTER."""

    mean_score: np.ndarray
    std_score: np.ndarray
    member_predictions: np.ndarray
    valid_mask: np.ndarray


@dataclass(frozen=True)
class DockingSurrogateReport:
    """Held-out quality of one surrogate fit."""

    split_seed: int
    score_kind: str
    n_train: int
    n_val: int
    n_test: int
    ensemble_size: int
    test_rmse: float
    test_mae: float
    test_r2: float
    test_spearman: float
    test_pearson: float
    single_member_test_rmse: float
    label_mean: float
    label_std: float
    trivial_rmse: float
    train_runtime_sec: float
    peak_vram_gb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "split_seed": self.split_seed,
            "score_kind": self.score_kind,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "n_test": self.n_test,
            "ensemble_size": self.ensemble_size,
            "test_rmse": round(self.test_rmse, 4),
            "test_mae": round(self.test_mae, 4),
            "test_r2": round(self.test_r2, 4),
            "test_spearman": round(self.test_spearman, 4),
            "test_pearson": round(self.test_pearson, 4),
            "single_member_test_rmse": round(self.single_member_test_rmse, 4),
            "ensemble_gain_rmse": round(self.single_member_test_rmse - self.test_rmse, 4),
            "label_mean": round(self.label_mean, 4),
            "label_std": round(self.label_std, 4),
            # Predicting the training mean for everything. A surrogate that does
            # not beat this has learned nothing, however good its R^2 looks.
            "trivial_rmse": round(self.trivial_rmse, 4),
            "beats_trivial": bool(self.test_rmse < self.trivial_rmse),
            "train_runtime_sec": round(self.train_runtime_sec, 2),
            "peak_vram_gb": round(self.peak_vram_gb, 4),
        }


# ---------------------------------------------------------------------------
# Surrogate
# ---------------------------------------------------------------------------
def surrogate_model_dir(
    split_seed: int,
    config: dict[str, Any] | None = None,
    model_tag: str | None = None,
) -> Path:
    """Where one surrogate's checkpoints live.

    `model_tag` isolates an ablation arm's surrogate from the canonical Step 6/8
    one. Step 10 trains a surrogate per B4 replicate on that replicate's OWN
    ledger; without a tag they would all write to `seed_42` and the last arm to
    finish would silently become the model every other arm loads.
    """
    cfg = config if config is not None else load_config()
    base = PROJECT_ROOT / str(cfg["docking_surrogate"]["model_dir"])
    name = f"seed_{split_seed}" if not model_tag else f"seed_{split_seed}__{model_tag}"
    return base / name


@dataclass
class DockingSurrogate:
    """Loaded D-MPNN ensemble predicting the 3D docking score from SMILES."""

    members: list[cp_models.MPNN]
    split_seed: int
    score_kind: str
    desirability_curve: DesirabilityCurve | None = None
    batch_size: int = 64
    device: torch.device = torch.device("cpu")
    report: dict[str, Any] | None = None

    _featurizer: Any = None

    def __post_init__(self) -> None:
        if self._featurizer is None:
            self._featurizer = cp_featurizers.SimpleMoleculeMolGraphFeaturizer()

    @property
    def ensemble_size(self) -> int:
        return len(self.members)

    # -- persistence --------------------------------------------------------
    @classmethod
    def load(
        cls,
        split_seed: int = 42,
        config: dict[str, Any] | None = None,
        device: str = "auto",
        model_tag: str | None = None,
    ) -> "DockingSurrogate":
        cfg = config if config is not None else load_config()
        sur_cfg = cfg["docking_surrogate"]
        model_dir = surrogate_model_dir(split_seed, cfg, model_tag)
        manifest_path = model_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"No trained docking surrogate at {model_dir}. Run Step 6 "
                "(`uv run python -m src.models.docking_surrogate`) first."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if device == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)

        members = [
            _load_member_checkpoint(model_dir / name, device=dev)
            for name in manifest["member_files"]
        ]
        curve_cfg = manifest.get("desirability_curve")
        curve = (
            DesirabilityCurve(
                at_10pct=float(curve_cfg["at_10pct"]), at_90pct=float(curve_cfg["at_90pct"])
            )
            if curve_cfg
            else None
        )
        return cls(
            members=members,
            split_seed=int(manifest["split_seed"]),
            score_kind=str(manifest["score_kind"]),
            desirability_curve=curve,
            batch_size=int(sur_cfg["batch_size"]) * 2,
            device=dev,
            report=manifest.get("report"),
        )

    # -- inference ----------------------------------------------------------
    def predict(self, smiles: Sequence[str]) -> DockingPredictionBatch:
        smiles = list(smiles)
        n_total = len(smiles)
        k = len(self.members)
        if n_total == 0:
            return DockingPredictionBatch(
                mean_score=np.zeros(0),
                std_score=np.zeros(0),
                member_predictions=np.zeros((0, k)),
                valid_mask=np.zeros(0, dtype=bool),
            )

        valid_indices: list[int] = []
        dps: list[cp_data.MoleculeDatapoint] = []
        for idx, smi in enumerate(smiles):
            mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi.strip() else None
            if mol is not None and mol.GetNumHeavyAtoms() >= 1:
                valid_indices.append(idx)
                dps.append(cp_data.MoleculeDatapoint(mol=mol, name=smi))

        member_matrix = np.zeros((n_total, k), dtype=np.float64)
        valid_mask = np.zeros(n_total, dtype=bool)
        if dps:
            dset = cp_data.MoleculeDataset(dps, self._featurizer)
            dset.cache = True
            idx_arr = np.asarray(valid_indices, dtype=int)
            valid_mask[idx_arr] = True
            for m_idx, member in enumerate(self.members):
                member_matrix[idx_arr, m_idx] = _predict_dataset_with_model(
                    member, dset, batch_size=self.batch_size, device=self.device
                )

        mean_arr = np.zeros(n_total, dtype=np.float64)
        std_arr = np.full(n_total, 9.99, dtype=np.float64)
        if dps:
            mean_arr[valid_mask] = member_matrix[valid_mask].mean(axis=1)
            std_arr[valid_mask] = member_matrix[valid_mask].std(axis=1, ddof=0)
        return DockingPredictionBatch(
            mean_score=mean_arr,
            std_score=std_arr,
            member_predictions=member_matrix,
            valid_mask=valid_mask,
        )

    def release_gpu(self) -> None:
        """Move every member to CPU and free VRAM for the next sequential stage."""
        for member in self.members:
            member.to("cpu")
        self.device = torch.device("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _build_dataset(df: pd.DataFrame, featurizer: Any) -> cp_data.MoleculeDataset:
    dps: list[cp_data.MoleculeDatapoint] = []
    for smi, y_val in zip(df["smiles"].astype(str), df["docking_score"].astype(float)):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES reached surrogate training: {smi!r}")
        dps.append(
            cp_data.MoleculeDatapoint(mol=mol, y=np.array([float(y_val)], dtype=np.float32), name=smi)
        )
    dset = cp_data.MoleculeDataset(dps, featurizer)
    dset.cache = True
    return dset


def train_docking_surrogate(
    split_seed: int = 42,
    campaign: str | None = None,
    config: dict[str, Any] | None = None,
    force_retrain: bool = True,
    verbose: bool = True,
    ledger_path: Path | None = None,
    model_tag: str | None = None,
) -> tuple[DockingSurrogate, DockingSurrogateReport]:
    """Fit the surrogate ensemble on every successful docking result in the ledger.

    `ledger_path` and `model_tag` exist for Step 10: each B4 replicate owns a
    separate ledger and must train from it alone, writing to its own directory.
    Defaulting both to `None` keeps the canonical Step 6/8 behaviour exactly.
    """
    cfg = config if config is not None else load_config()
    sur_cfg = cfg["docking_surrogate"]
    model_dir = surrogate_model_dir(split_seed, cfg, model_tag)
    model_dir.mkdir(parents=True, exist_ok=True)

    frame = load_campaign_frame(
        campaign=campaign, ledger_path=ledger_path, successful_only=True
    )
    if frame.empty:
        raise RuntimeError(
            "The docking ledger holds no successful results; run the Step 6 "
            "initial-pool campaign before training the surrogate."
        )

    scores, score_kind = docking_score_column(frame, cfg)
    data = pd.DataFrame(
        {
            "mol_id": frame["mol_id"].astype(str),
            "smiles": frame["canonical_smiles"].where(
                frame["canonical_smiles"].astype(str).str.len() > 0, frame["smiles"]
            ),
            "docking_score": scores.astype(float),
        }
    ).dropna(subset=["docking_score"])
    data = data[data["smiles"].astype(str).str.len() > 0].reset_index(drop=True)

    ratios = sur_cfg["split_ratios"]
    data["fold"] = [
        assign_fold(mid, split_seed, float(ratios["train"]), float(ratios["val"]))
        for mid in data["mol_id"]
    ]
    train_df = data[data["fold"] == "train"].reset_index(drop=True)
    val_df = data[data["fold"] == "val"].reset_index(drop=True)
    test_df = data[data["fold"] == "test"].reset_index(drop=True)
    if len(train_df) < 20 or len(val_df) < 3 or len(test_df) < 3:
        raise RuntimeError(
            f"Too few docking results to train a surrogate "
            f"(train={len(train_df)}, val={len(val_df)}, test={len(test_df)})."
        )

    featurizer = cp_featurizers.SimpleMoleculeMolGraphFeaturizer()
    train_dset = _build_dataset(train_df, featurizer)
    val_dset = _build_dataset(val_df, featurizer)
    test_dset = _build_dataset(test_df, featurizer)

    # The member's embedded `UnscaleTransform` maps network output from
    # standardized units back to raw CNNaffinity, so the training and validation
    # targets MUST be standardized here. Deriving mean/std from the dataframe
    # without calling `normalize_targets()` leaves the targets raw and makes the
    # transform add the mean a second time: predictions come out at
    # `mean * (1 + std)` (~12.2 instead of ~7.7). Rank metrics survive because
    # the transform is monotone, so the defect is invisible to Spearman and
    # shows up only in RMSE. Test targets stay raw: predictions are unscaled.
    scaler = train_dset.normalize_targets()
    scaler_mean = float(scaler.mean_[0])
    scaler_scale = float(scaler.scale_[0]) or 1.0
    val_dset.normalize_targets(scaler)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    batch_size = int(sur_cfg["batch_size"])
    max_epochs = int(sur_cfg["max_epochs"])
    patience = int(sur_cfg["early_stopping_patience"])
    precision = str(cfg["hardware"].get("precision", "bf16-mixed")) if use_cuda else "32-true"

    members: list[cp_models.MPNN] = []
    member_files: list[str] = []
    test_preds: list[np.ndarray] = []
    peak_vram = 0.0
    t0 = time.perf_counter()

    for m_idx, ens_seed in enumerate(sur_cfg["ensemble_seeds"][: int(sur_cfg["ensemble_size"])]):
        ckpt_path = model_dir / f"member_{m_idx}_s{ens_seed}.pt"
        if ckpt_path.exists() and not force_retrain:
            model = _load_member_checkpoint(ckpt_path, device=device)
        else:
            pl.seed_everything(int(ens_seed), workers=True, verbose=False)
            if use_cuda:
                torch.cuda.reset_peak_memory_stats()

            model = build_dmpnn_member(sur_cfg, scaler_mean=scaler_mean, scaler_scale=scaler_scale)
            train_loader = cp_data.build_dataloader(
                train_dset, batch_size=batch_size, num_workers=0, shuffle=True, seed=int(ens_seed)
            )
            # drop_last=False is mandatory: chemprop's default silently discards
            # the final batch when it holds a single molecule, which on a 400-row
            # dataset is a real and invisible data loss.
            val_loader = cp_data.build_dataloader(
                val_dset, batch_size=batch_size * 2, num_workers=0, shuffle=False, drop_last=False
            )

            best_cb = _BestValStateCallback()
            early_cb = EarlyStopping(monitor="val_loss", patience=patience, mode="min")
            trainer = pl.Trainer(
                accelerator="gpu" if use_cuda else "cpu",
                devices=1,
                precision=precision,  # type: ignore[arg-type]
                max_epochs=max_epochs,
                callbacks=[best_cb, early_cb],
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                logger=False,
                deterministic=False,
            )
            trainer.fit(model, train_loader, val_loader)
            if best_cb.best_state_dict is not None:
                model.load_state_dict(best_cb.best_state_dict, strict=True)
            if use_cuda:
                peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / 1024**3)

            _save_member_checkpoint(
                model=model,
                arch_cfg=sur_cfg,
                scaler_mean=scaler_mean,
                scaler_scale=scaler_scale,
                split_seed=split_seed,
                ensemble_seed=int(ens_seed),
                best_epoch=best_cb.best_epoch,
                best_val_loss=best_cb.best_val_loss,
                dest_path=ckpt_path,
            )

        model.eval()
        members.append(model)
        member_files.append(ckpt_path.name)
        test_preds.append(
            _predict_dataset_with_model(model, test_dset, batch_size=batch_size * 2, device=device)
        )
        if verbose:
            print(f"  uye {m_idx + 1}/{int(sur_cfg['ensemble_size'])} (seed {ens_seed}) egitildi")

        # Sequential VRAM discipline (CLAUDE.md section 2.3).
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    runtime = time.perf_counter() - t0
    y_test = test_df["docking_score"].to_numpy(dtype=np.float64)
    pred_matrix = np.vstack(test_preds)
    ens_pred = pred_matrix.mean(axis=0)

    trivial = float(np.sqrt(np.mean((y_test - scaler_mean) ** 2)))
    report = DockingSurrogateReport(
        split_seed=split_seed,
        score_kind=score_kind,
        n_train=len(train_df),
        n_val=len(val_df),
        n_test=len(test_df),
        ensemble_size=len(members),
        test_rmse=float(np.sqrt(mean_squared_error(y_test, ens_pred))),
        test_mae=float(mean_absolute_error(y_test, ens_pred)),
        test_r2=float(r2_score(y_test, ens_pred)),
        test_spearman=float(stats.spearmanr(y_test, ens_pred).statistic),
        test_pearson=float(stats.pearsonr(y_test, ens_pred).statistic),
        single_member_test_rmse=float(np.sqrt(mean_squared_error(y_test, pred_matrix[0]))),
        label_mean=scaler_mean,
        label_std=scaler_scale,
        trivial_rmse=trivial,
        train_runtime_sec=runtime,
        peak_vram_gb=peak_vram,
    )

    # Calibrate the desirability curve on the REAL docking scores we just saw.
    des_cfg = cfg["multi_objective_scoring"]["desirability"]["docking_calibration_percentiles"]
    all_scores = data["docking_score"].to_numpy(dtype=np.float64)
    curve = DesirabilityCurve(
        at_10pct=float(np.percentile(all_scores, float(des_cfg["at_10pct"]))),
        at_90pct=float(np.percentile(all_scores, float(des_cfg["at_90pct"]))),
    )

    manifest = {
        "split_seed": split_seed,
        "score_kind": score_kind,
        "member_files": member_files,
        "ensemble_seeds": [int(s) for s in sur_cfg["ensemble_seeds"][: len(members)]],
        "n_training_molecules": int(len(data)),
        "campaign_filter": campaign,
        "desirability_curve": curve.to_dict(),
        "report": report.to_dict(),
    }
    (model_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    surrogate = DockingSurrogate(
        members=members,
        split_seed=split_seed,
        score_kind=score_kind,
        desirability_curve=curve,
        batch_size=batch_size * 2,
        device=device,
        report=report.to_dict(),
    )
    return surrogate, report
