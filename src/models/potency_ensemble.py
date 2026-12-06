"""Step 5 (Phase 2A): 5-Member Chemprop v2 (D-MPNN) Potency Ensemble & LCB Oracle.

Scientific design
-----------------
1. Architecture: Directed Message Passing Neural Network (`Chemprop v2` `MPNN`:
   `BondMessagePassing` -> `MeanAggregation` -> `RegressionFFN` with standardized
   target `UnscaleTransform`) trained as a 5-member deep ensemble with distinct
   initialization and mini-batch ordering seeds (`potency_surrogate.ensemble_seeds`).
2. Heteroscedastic label-noise weighting (Step 4 -> Step 5 integration):
   Curated ChEMBL molecules carry inter-assay replicate spread `pic50_std`.
   Training weights each molecule by inverse total label variance:
       w_i = 1 / (sigma_0^2 + pic50_std_i^2), normalised to mean 1.0 on train,
   so clean measurements anchor the fit without discarding well-studied drugs
   like Erlotinib (`pic50_std = 0.77`).
3. Epistemic vs. Aleatoric uncertainty separation:
   Total predictive variance decomposes on held-out scaffolds into
       sigma_total^2(x) = alpha^2 * sigma_ens^2(x) + (sigma_0^2 + pic50_std^2),
   where `alpha` is fitted strictly on the validation fold via Gaussian NLL.
   During RL generation, the Lower Confidence Bound (`LCB`) penalises epistemic
   disagreement (`mu(x) - beta * sigma(x)`) to prevent reward hacking in
   out-of-distribution (OOD) chemical space.
4. Hardware discipline (RTX 4060 8 GB VRAM):
   Ensemble members train sequentially with cached `MolGraph`s, `bf16-mixed`
   precision, explicit `gc.collect(); torch.cuda.empty_cache()` between members,
   and `release_gpu()` for downstream sequential RL / docking stages.
"""

from __future__ import annotations

import copy
import gc
import json
import logging
import math
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import lightning.pytorch as pl
import matplotlib
import numpy as np
import pandas as pd
import torch
from chemprop import data as cp_data
from chemprop import featurizers as cp_featurizers
from chemprop import models as cp_models
from chemprop import nn as cp_nn
from lightning.pytorch.callbacks import Callback, EarlyStopping
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy import optimize, stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data.scaffold_split import load_split
from src.utils.config import load_config
from src.utils.paths import (
    PROJECT_ROOT,
    RESULTS_DIR,
    ensure_ascii_dir,
    stage_to_ascii,
    sync_from_ascii,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Keep Lightning's per-epoch console banners quiet during 5-member ensemble runs
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*does not have many workers.*")

# Diverse valid organic molecules completely outside EGFR kinase inhibitor space
# (sugars, steroids, terpenes, beta-lactams, cage hydrocarbons, macrocycles)
# used purely to test epistemic OOD uncertainty expansion.
OOD_NON_KINASE_PANEL: list[tuple[str, str]] = [
    ("D_glucose", "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O"),
    ("sucrose", "OC[C@H]1O[C@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O"),
    ("cholesterol", "CC(C)CCCC(C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@]12C"),
    ("adamantane_diol", "OC12CC3CC(CC(O)(C3)C1)C2"),
    ("camphor", "CC1(C)C2CCC1(C)C(=O)C2"),
    ("penicillin_G", "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O"),
    ("dodecane_diol", "OCCCCCCCCCCCCO"),
    ("crown_ether_18c6", "C1COCCOCCOCCOCCOCCO1"),
    ("citric_acid", "OC(=O)CC(O)(CC(=O)O)C(=O)O"),
    ("menthol", "CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O"),
    ("ascorbic_acid", "OC[C@H](O)[C@H]1OC(=O)C(O)=C1O"),
    ("squalene", "CC(C)=CCC/C(C)=C/CC/C(C)=C/CC/C=C(\\C)CC/C=C(\\C)CCC=C(C)C"),
]


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MemberMetrics:
    """Training and held-out evaluation summary for a single D-MPNN member."""

    member_index: int
    ensemble_seed: int
    best_epoch: int
    epochs_ran: int
    best_val_loss_scaled: float
    val_rmse: float
    test_rmse: float
    test_r2: float
    train_time_sec: float
    peak_vram_gb: float
    checkpoint_path: str


@dataclass(frozen=True)
class SplitEnsembleReport:
    """Comprehensive accuracy, calibration, and OOD report for one scaffold split seed."""

    split_seed: int
    n_train: int
    n_val: int
    n_test: int
    ensemble_size: int
    device_used: str
    total_train_time_sec: float
    peak_vram_gb: float
    single_member_rmse_mean: float
    single_member_rmse_std: float
    single_member_r2_mean: float
    ensemble_val_rmse: float
    ensemble_test_rmse: float
    ensemble_test_mae: float
    ensemble_test_r2: float
    ensemble_test_pearson_r: float
    ensemble_test_spearman_rho: float
    # Calibration & aleatoric/epistemic separation
    variance_scale_alpha: float
    val_nll_uncalibrated: float
    val_nll_calibrated: float
    test_nll_calibrated: float
    coverage_68_total_test: float
    coverage_95_total_test: float
    coverage_68_clean_subset: float
    coverage_95_clean_subset: float
    n_clean_subset: int
    error_sigma_spearman_clean: float
    error_sigma_spearman_all: float
    sparsification_rmse_by_keep_frac: dict[str, float]
    # OOD & LCB verification
    ood_bins: dict[str, dict[str, float]]
    lcb_beta_summary: dict[str, dict[str, float]]
    erlotinib_pred_mean: float
    erlotinib_pred_std: float
    erlotinib_true_pic50: float
    members: list[MemberMetrics]


@dataclass(frozen=True)
class PotencyPredictionBatch:
    """Batch inference output consumed by RL (`Step 7`), AL (`Step 8`), and UI (`Step 11`)."""

    mean_pic50: np.ndarray  # shape: (N,)
    std_pic50: np.ndarray  # raw ensemble epistemic std across K members, shape: (N,)
    calibrated_std_pic50: np.ndarray  # alpha * std_pic50, shape: (N,)
    lcb_pic50: np.ndarray  # mean_pic50 - beta * sigma, shape: (N,)
    member_predictions: np.ndarray  # shape: (N, K)
    valid_mask: np.ndarray  # shape: (N,) bool
    beta_used: float


# ---------------------------------------------------------------------------
# Sample Weighting & Dataset Construction
# ---------------------------------------------------------------------------
def compute_inverse_variance_weights(
    pic50_std: np.ndarray,
    noise_floor: float = 0.35,
) -> np.ndarray:
    """Compute mean-1.0 inverse-variance weights `w_i ~ 1 / (sigma_0^2 + pic50_std_i^2)`."""
    if noise_floor <= 0.0:
        raise ValueError(f"noise_floor must be positive, got {noise_floor}")
    std_arr = np.nan_to_num(np.asarray(pic50_std, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    std_arr = np.clip(std_arr, 0.0, None)
    inv_var = 1.0 / (float(noise_floor) ** 2 + std_arr**2)
    mean_w = float(inv_var.mean())
    if mean_w <= 0.0:
        return np.ones_like(inv_var, dtype=np.float32)
    return (inv_var / mean_w).astype(np.float32)


def _df_to_datapoints(
    df: pd.DataFrame,
    use_weights: bool,
    noise_floor: float,
) -> list[cp_data.MoleculeDatapoint]:
    smiles_list = df["smiles"].astype(str).tolist()
    targets = df["pic50"].to_numpy(dtype=np.float32)
    if use_weights and "pic50_std" in df.columns:
        weights = compute_inverse_variance_weights(
            df["pic50_std"].to_numpy(dtype=np.float64),
            noise_floor=noise_floor,
        )
    else:
        weights = np.ones(len(df), dtype=np.float32)

    datapoints: list[cp_data.MoleculeDatapoint] = []
    for smi, y_val, w_val in zip(smiles_list, targets, weights):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES in curated split dataframe: {smi!r}")
        datapoints.append(
            cp_data.MoleculeDatapoint(
                mol=mol,
                y=np.array([float(y_val)], dtype=np.float32),
                weight=float(w_val),
                name=smi,
            )
        )
    return datapoints


# ---------------------------------------------------------------------------
# Model Architecture & Pure-Tensor Checkpointing
# ---------------------------------------------------------------------------
class _BestValStateCallback(Callback):
    """Captures the in-memory `state_dict` achieving the lowest `val_loss`."""

    def __init__(self) -> None:
        super().__init__()
        self.best_val_loss: float = float("inf")
        self.best_epoch: int = 0
        self.epochs_ran: int = 0
        self.best_state_dict: dict[str, torch.Tensor] | None = None

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking:
            return
        self.epochs_ran = int(trainer.current_epoch) + 1
        metric = trainer.callback_metrics.get("val_loss")
        if metric is None:
            return
        val = float(metric.detach().cpu().item())
        if math.isfinite(val) and val < self.best_val_loss:
            self.best_val_loss = val
            self.best_epoch = int(trainer.current_epoch) + 1
            self.best_state_dict = {
                k: v.detach().cpu().clone() for k, v in pl_module.state_dict().items()
            }


def build_dmpnn_member(
    arch_cfg: dict[str, Any],
    scaler_mean: float,
    scaler_scale: float,
) -> cp_models.MPNN:
    """Construct a Chemprop v2 D-MPNN regression model with embedded `UnscaleTransform`."""
    msg_dim = int(arch_cfg.get("message_hidden_dim", 300))
    depth = int(arch_cfg.get("depth", 3))
    dropout = float(arch_cfg.get("dropout", 0.10))
    ffn_dim = int(arch_cfg.get("ffn_hidden_dim", 300))
    ffn_layers = int(arch_cfg.get("ffn_num_layers", 2))
    warmup = int(arch_cfg.get("warmup_epochs", 2))
    init_lr = float(arch_cfg.get("init_lr", 1e-4))
    max_lr = float(arch_cfg.get("max_lr", 1e-3))
    final_lr = float(arch_cfg.get("final_lr", 1e-4))

    mp = cp_nn.BondMessagePassing(d_h=msg_dim, depth=depth, dropout=dropout)
    agg = cp_nn.MeanAggregation()
    output_transform = cp_nn.UnscaleTransform([float(scaler_mean)], [float(scaler_scale)])
    ffn = cp_nn.RegressionFFN(
        n_tasks=1,
        input_dim=msg_dim,
        hidden_dim=ffn_dim,
        n_layers=ffn_layers,
        dropout=dropout,
        output_transform=output_transform,
    )
    return cp_models.MPNN(
        message_passing=mp,
        agg=agg,
        predictor=ffn,
        batch_norm=True,
        warmup_epochs=warmup,
        init_lr=init_lr,
        max_lr=max_lr,
        final_lr=final_lr,
    )


def _save_member_checkpoint(
    model: cp_models.MPNN,
    arch_cfg: dict[str, Any],
    scaler_mean: float,
    scaler_scale: float,
    split_seed: int,
    ensemble_seed: int,
    best_epoch: int,
    best_val_loss: float,
    dest_path: Path,
) -> Path:
    """Save a `weights_only=True`-safe tensor bundle via `ASCII_WORK_DIR`."""
    work = ensure_ascii_dir("potency_ckpt_stage")
    staged = work / f"s{split_seed}_m{ensemble_seed}.pt"
    payload = {
        "format_version": 1,
        "split_seed": int(split_seed),
        "ensemble_seed": int(ensemble_seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "scaler_mean": float(scaler_mean),
        "scaler_scale": float(scaler_scale),
        "arch": {
            "message_hidden_dim": int(arch_cfg.get("message_hidden_dim", 300)),
            "depth": int(arch_cfg.get("depth", 3)),
            "dropout": float(arch_cfg.get("dropout", 0.10)),
            "ffn_hidden_dim": int(arch_cfg.get("ffn_hidden_dim", 300)),
            "ffn_num_layers": int(arch_cfg.get("ffn_num_layers", 2)),
            "warmup_epochs": int(arch_cfg.get("warmup_epochs", 2)),
            "init_lr": float(arch_cfg.get("init_lr", 1e-4)),
            "max_lr": float(arch_cfg.get("max_lr", 1e-3)),
            "final_lr": float(arch_cfg.get("final_lr", 1e-4)),
        },
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, str(staged))
    return sync_from_ascii(staged, dest_path)


def _load_member_checkpoint(ckpt_path: Path, device: torch.device) -> cp_models.MPNN:
    """Load a saved D-MPNN member strictly with `weights_only=True`."""
    staged = stage_to_ascii(
        ckpt_path,
        subdir="potency_ckpt_load",
        filename=f"load_{ckpt_path.parent.name}_{ckpt_path.name}",
    )
    payload = torch.load(str(staged), map_location="cpu", weights_only=True)
    model = build_dmpnn_member(
        arch_cfg=payload["arch"],
        scaler_mean=float(payload["scaler_mean"]),
        scaler_scale=float(payload["scaler_scale"]),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    model.to(device)
    return model


def _predict_dataset_with_model(
    model: cp_models.MPNN,
    dataset: cp_data.MoleculeDataset,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Fast direct forward pass (`torch.inference_mode`) returning unscaled `pIC50`."""
    model.eval()
    model.to(device)
    loader = cp_data.build_dataloader(
        dataset, batch_size=batch_size, num_workers=0, shuffle=False, drop_last=False
    )
    preds: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            bmg = batch.bmg
            bmg.to(device)
            out = model(bmg).squeeze(-1).detach().cpu().numpy()
            preds.append(np.atleast_1d(out))
    if not preds:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(preds, axis=0).astype(np.float64)


# ---------------------------------------------------------------------------
# Uncertainty Calibration & OOD Diagnostics
# ---------------------------------------------------------------------------
def _heteroscedastic_gaussian_nll(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma_ens: np.ndarray,
    aleatoric_var: np.ndarray,
    alpha: float,
) -> float:
    total_var = np.maximum((float(alpha) ** 2) * (sigma_ens**2) + aleatoric_var, 1e-6)
    nll = 0.5 * np.log(2.0 * math.pi * total_var) + 0.5 * ((y_true - mu) ** 2) / total_var
    return float(np.mean(nll))


def fit_variance_scale_on_val(
    y_val: np.ndarray,
    mu_val: np.ndarray,
    sigma_ens_val: np.ndarray,
    pic50_std_val: np.ndarray,
    noise_floor: float = 0.35,
) -> tuple[float, float, float]:
    """Fit epistemic variance multiplier `alpha > 0` on validation fold via NLL.

    Separates epistemic ensemble variance (`alpha^2 * sigma_ens^2`) from known
    assay heterogeneity (`noise_floor^2 + pic50_std^2`) so calibration never
    conflates ChEMBL inter-assay spread with model epistemic error.
    """
    aleatoric_var = (float(noise_floor) ** 2) + np.clip(pic50_std_val, 0.0, None) ** 2
    nll_uncal = _heteroscedastic_gaussian_nll(y_val, mu_val, sigma_ens_val, aleatoric_var, alpha=1.0)

    res = optimize.minimize_scalar(
        lambda a: _heteroscedastic_gaussian_nll(y_val, mu_val, sigma_ens_val, aleatoric_var, alpha=a),
        bounds=(0.10, 10.0),
        method="bounded",
    )
    alpha_opt = float(res.x) if res.success else 1.0
    nll_cal = _heteroscedastic_gaussian_nll(y_val, mu_val, sigma_ens_val, aleatoric_var, alpha=alpha_opt)
    return round(alpha_opt, 4), round(nll_uncal, 4), round(nll_cal, 4)


def compute_sparsification_curve(
    y_true: np.ndarray,
    mu: np.ndarray,
    uncertainty: np.ndarray,
    keep_fractions: Sequence[float] = (1.0, 0.8, 0.6, 0.4, 0.2),
) -> dict[str, float]:
    """Compute RMSE when retaining only the `keep_frac` lowest-uncertainty predictions."""
    order = np.argsort(uncertainty)
    n = len(y_true)
    curve: dict[str, float] = {}
    for frac in keep_fractions:
        k = max(5, int(round(frac * n)))
        keep_idx = order[:k]
        rmse = float(math.sqrt(mean_squared_error(y_true[keep_idx], mu[keep_idx])))
        curve[f"{int(round(frac * 100))}%"] = round(rmse, 4)
    return curve


def compute_max_train_tanimoto(
    query_smiles: Sequence[str],
    train_smiles: Sequence[str],
    radius: int = 2,
    nbits: int = 2048,
) -> np.ndarray:
    """Compute maximum Morgan fingerprint Tanimoto similarity of each query to `train_smiles`."""
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=int(radius), fpSize=int(nbits))
    train_fps = [
        fpgen.GetFingerprint(m)
        for s in train_smiles
        if (m := Chem.MolFromSmiles(s)) is not None
    ]
    max_sims = np.zeros(len(query_smiles), dtype=np.float64)
    for idx, smi in enumerate(query_smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not train_fps:
            max_sims[idx] = 0.0
            continue
        q_fp = fpgen.GetFingerprint(mol)
        sims = DataStructs.BulkTanimotoSimilarity(q_fp, train_fps)
        max_sims[idx] = float(max(sims))
    return max_sims


# ---------------------------------------------------------------------------
# Fast Production Inference Wrapper (`PotencyEnsemble`)
# ---------------------------------------------------------------------------
class PotencyEnsemble:
    """5-Member Chemprop v2 D-MPNN Ensemble for fast batch potency & LCB scoring."""

    def __init__(
        self,
        members: list[cp_models.MPNN],
        split_seed: int,
        variance_scale_alpha: float = 1.0,
        default_beta: float = 1.0,
        batch_size: int = 128,
        device: torch.device | None = None,
    ) -> None:
        if not members:
            raise ValueError("PotencyEnsemble requires at least one MPNN member")
        self.members = members
        self.split_seed = int(split_seed)
        self.variance_scale_alpha = float(variance_scale_alpha)
        self.default_beta = float(default_beta)
        self.batch_size = int(batch_size)
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._featurizer = cp_featurizers.SimpleMoleculeMolGraphFeaturizer()
        for m in self.members:
            m.eval()
            m.to(self.device)

    @property
    def ensemble_size(self) -> int:
        return len(self.members)

    @classmethod
    def load(
        cls,
        split_seed: int | None = None,
        config: dict[str, Any] | None = None,
        model_root: Path | None = None,
        device: str = "auto",
    ) -> "PotencyEnsemble":
        """Load a trained 5-member ensemble for `split_seed` from disk."""
        cfg = config if config is not None else load_config()
        sur_cfg = cfg["potency_surrogate"]
        seed = int(split_seed if split_seed is not None else cfg["reproducibility"]["primary_seed"])
        root = (
            Path(model_root)
            if model_root is not None
            else PROJECT_ROOT / str(sur_cfg.get("model_dir", "models/potency_ensemble"))
        )
        seed_dir = root / f"seed_{seed}"
        manifest_path = seed_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"PotencyEnsemble manifest not found at {manifest_path}. "
                "Run `uv run python -m src.models.potency_ensemble` first."
            )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if device == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)

        members: list[cp_models.MPNN] = []
        for entry in manifest["members"]:
            ckpt_rel = entry["checkpoint_relpath"]
            ckpt_path = PROJECT_ROOT / ckpt_rel if not Path(ckpt_rel).is_absolute() else Path(ckpt_rel)
            if not ckpt_path.exists():
                ckpt_path = seed_dir / Path(ckpt_rel).name
            members.append(_load_member_checkpoint(ckpt_path, device=dev))

        return cls(
            members=members,
            split_seed=seed,
            variance_scale_alpha=float(manifest.get("variance_scale_alpha", 1.0)),
            default_beta=float(sur_cfg.get("lcb_default_beta", 1.0)),
            batch_size=max(64, int(sur_cfg.get("batch_size", 64)) * 2),
            device=dev,
        )

    def to(self, device: str | torch.device) -> "PotencyEnsemble":
        self.device = torch.device(device)
        for m in self.members:
            m.to(self.device)
        return self

    def release_gpu(self) -> None:
        """Move ensemble off GPU and flush CUDA cache for sequential VRAM discipline."""
        self.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def predict(
        self,
        smiles: Sequence[str],
        beta: float | None = None,
        use_calibrated_std: bool = False,
    ) -> PotencyPredictionBatch:
        """Score a batch of SMILES, returning `mean`, `std`, and `LCB = mu - beta * sigma`."""
        n_total = len(smiles)
        k_members = len(self.members)
        beta_val = float(self.default_beta if beta is None else beta)

        if n_total == 0:
            empty = np.zeros(0, dtype=np.float64)
            return PotencyPredictionBatch(
                mean_pic50=empty,
                std_pic50=empty,
                calibrated_std_pic50=empty,
                lcb_pic50=empty,
                member_predictions=np.zeros((0, k_members), dtype=np.float64),
                valid_mask=np.zeros(0, dtype=bool),
                beta_used=beta_val,
            )

        valid_indices: list[int] = []
        valid_dps: list[cp_data.MoleculeDatapoint] = []
        for idx, smi in enumerate(smiles):
            mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi.strip() else None
            if mol is not None and mol.GetNumHeavyAtoms() >= 1:
                valid_indices.append(idx)
                valid_dps.append(cp_data.MoleculeDatapoint(mol=mol, name=smi))

        member_matrix = np.zeros((n_total, k_members), dtype=np.float64)
        valid_mask = np.zeros(n_total, dtype=bool)

        if valid_dps:
            dset = cp_data.MoleculeDataset(valid_dps, self._featurizer)
            dset.cache = True
            valid_idx_arr = np.asarray(valid_indices, dtype=int)
            valid_mask[valid_idx_arr] = True
            for m_idx, member in enumerate(self.members):
                preds = _predict_dataset_with_model(
                    member, dset, batch_size=self.batch_size, device=self.device
                )
                member_matrix[valid_idx_arr, m_idx] = preds

        mean_arr = np.zeros(n_total, dtype=np.float64)
        raw_std_arr = np.full(n_total, 9.99, dtype=np.float64)
        if valid_dps:
            mean_arr[valid_mask] = member_matrix[valid_mask].mean(axis=1)
            raw_std_arr[valid_mask] = member_matrix[valid_mask].std(axis=1, ddof=0)

        cal_std_arr = raw_std_arr * self.variance_scale_alpha
        cal_std_arr[~valid_mask] = 9.99

        sigma_for_lcb = cal_std_arr if use_calibrated_std else raw_std_arr
        lcb_arr = np.zeros(n_total, dtype=np.float64)
        lcb_arr[valid_mask] = mean_arr[valid_mask] - beta_val * sigma_for_lcb[valid_mask]

        return PotencyPredictionBatch(
            mean_pic50=mean_arr,
            std_pic50=raw_std_arr,
            calibrated_std_pic50=cal_std_arr,
            lcb_pic50=lcb_arr,
            member_predictions=member_matrix,
            valid_mask=valid_mask,
            beta_used=beta_val,
        )

    def predict_single_member(
        self,
        smiles: Sequence[str],
        member_index: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Single-model `mu(x)` predictor specifically for naive baseline `B1`."""
        if not (0 <= member_index < len(self.members)):
            raise IndexError(f"member_index {member_index} out of range [0, {len(self.members)-1}]")
        single = PotencyEnsemble(
            members=[self.members[member_index]],
            split_seed=self.split_seed,
            variance_scale_alpha=self.variance_scale_alpha,
            default_beta=0.0,
            batch_size=self.batch_size,
            device=self.device,
        )
        batch = single.predict(smiles, beta=0.0)
        return batch.mean_pic50, batch.valid_mask


# ---------------------------------------------------------------------------
# Training, Evaluation & Plotting Pipeline
# ---------------------------------------------------------------------------
def train_potency_ensemble_for_seed(
    split_seed: int,
    config: dict[str, Any] | None = None,
    splits_override: dict[str, pd.DataFrame] | None = None,
    model_root: Path | None = None,
    force_retrain: bool = False,
) -> tuple[PotencyEnsemble, SplitEnsembleReport]:
    """Train (or reload) the 5-member D-MPNN ensemble for one scaffold split seed."""
    cfg = config if config is not None else load_config()
    sur_cfg = cfg["potency_surrogate"]
    hw_cfg = cfg["hardware"]
    val_cfg = cfg["validation"]

    ens_seeds = [int(s) for s in sur_cfg["ensemble_seeds"]]
    ens_size = int(sur_cfg["ensemble_size"])
    if len(ens_seeds) != ens_size:
        raise ValueError(
            f"ensemble_seeds length ({len(ens_seeds)}) != ensemble_size ({ens_size})"
        )

    max_epochs = int(sur_cfg["max_epochs"])
    patience = int(sur_cfg.get("early_stopping_patience", 10))
    batch_size = int(sur_cfg["batch_size"])
    use_weights = bool(sur_cfg.get("use_inverse_variance_sample_weights", True))
    noise_floor = float(sur_cfg.get("label_noise_floor_pic50", 0.35))
    clean_max_std = float(sur_cfg.get("low_noise_eval_max_std_pic50", 0.25))
    beta_sweep = [float(b) for b in sur_cfg.get("lcb_beta_sweep", [0.0, 0.5, 1.0, 2.0])]
    default_beta = float(sur_cfg.get("lcb_default_beta", 1.0))

    folds = splits_override if splits_override is not None else load_split(int(split_seed))
    train_df = folds["train"]
    val_df = folds["val"]
    test_df = folds["test"]

    root = (
        Path(model_root)
        if model_root is not None
        else PROJECT_ROOT / str(sur_cfg.get("model_dir", "models/potency_ensemble"))
    )
    seed_dir = root / f"seed_{split_seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    precision = str(hw_cfg.get("precision", "bf16-mixed")) if use_cuda else "32-true"
    vram_ceiling_gb = float(hw_cfg.get("vram_ceiling_gb", 3.5))

    # Build and cache MolGraphs once for all 5 ensemble members
    featurizer = cp_featurizers.SimpleMoleculeMolGraphFeaturizer()
    train_dps = _df_to_datapoints(train_df, use_weights=use_weights, noise_floor=noise_floor)
    val_dps = _df_to_datapoints(val_df, use_weights=False, noise_floor=noise_floor)
    test_dps = _df_to_datapoints(test_df, use_weights=False, noise_floor=noise_floor)

    train_dset = cp_data.MoleculeDataset(train_dps, featurizer)
    scaler = train_dset.normalize_targets()
    scaler_mean = float(scaler.mean_[0])
    scaler_scale = float(scaler.scale_[0])

    val_dset = cp_data.MoleculeDataset(val_dps, featurizer)
    val_dset.normalize_targets(scaler)
    test_dset = cp_data.MoleculeDataset(test_dps, featurizer)

    train_dset.cache = True
    val_dset.cache = True
    test_dset.cache = True

    y_val = val_df["pic50"].to_numpy(dtype=np.float64)
    y_test = test_df["pic50"].to_numpy(dtype=np.float64)
    std_val_label = (
        val_df["pic50_std"].to_numpy(dtype=np.float64)
        if "pic50_std" in val_df.columns
        else np.zeros_like(y_val)
    )
    std_test_label = (
        test_df["pic50_std"].to_numpy(dtype=np.float64)
        if "pic50_std" in test_df.columns
        else np.zeros_like(y_test)
    )

    member_metrics: list[MemberMetrics] = []
    trained_members: list[cp_models.MPNN] = []
    val_preds_list: list[np.ndarray] = []
    test_preds_list: list[np.ndarray] = []

    t_start_all = time.perf_counter()
    max_peak_vram_gb = 0.0

    for m_idx, ens_seed in enumerate(ens_seeds):
        ckpt_path = seed_dir / f"member_{m_idx}_s{ens_seed}.pt"
        t0 = time.perf_counter()

        if ckpt_path.exists() and not force_retrain:
            staged_meta = stage_to_ascii(
                ckpt_path, subdir="potency_ckpt_load", filename=f"meta_s{split_seed}_m{ens_seed}.pt"
            )
            meta = torch.load(str(staged_meta), map_location="cpu", weights_only=True)
            model = _load_member_checkpoint(ckpt_path, device=device)
            best_ep = int(meta.get("best_epoch", 0))
            epochs_ran = best_ep
            best_val_scaled = float(meta.get("best_val_loss", 0.0))
            peak_gb = 0.0
            dt = round(time.perf_counter() - t0, 3)
        else:
            pl.seed_everything(ens_seed, workers=True, verbose=False)
            if use_cuda:
                torch.cuda.reset_peak_memory_stats()

            model = build_dmpnn_member(sur_cfg, scaler_mean=scaler_mean, scaler_scale=scaler_scale)
            train_loader = cp_data.build_dataloader(
                train_dset, batch_size=batch_size, num_workers=0, shuffle=True, seed=ens_seed
            )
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
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                callbacks=[best_cb, early_cb],
            )
            trainer.fit(model, train_loader, val_loader)

            if best_cb.best_state_dict is not None:
                model.load_state_dict(best_cb.best_state_dict, strict=True)

            best_ep = best_cb.best_epoch
            epochs_ran = best_cb.epochs_ran
            best_val_scaled = round(best_cb.best_val_loss, 5)
            peak_gb = (
                round(float(torch.cuda.max_memory_allocated()) / (1024.0**3), 4)
                if use_cuda
                else 0.0
            )
            if peak_gb > vram_ceiling_gb:
                raise RuntimeError(
                    f"VRAM ceiling exceeded during D-MPNN training: {peak_gb:.3f} GB > {vram_ceiling_gb:.3f} GB"
                )

            _save_member_checkpoint(
                model=model,
                arch_cfg=sur_cfg,
                scaler_mean=scaler_mean,
                scaler_scale=scaler_scale,
                split_seed=split_seed,
                ensemble_seed=ens_seed,
                best_epoch=best_ep,
                best_val_loss=best_val_scaled,
                dest_path=ckpt_path,
            )

            del trainer
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

            dt = round(time.perf_counter() - t0, 3)

        max_peak_vram_gb = max(max_peak_vram_gb, peak_gb)

        p_val = _predict_dataset_with_model(model, val_dset, batch_size=batch_size * 2, device=device)
        p_test = _predict_dataset_with_model(model, test_dset, batch_size=batch_size * 2, device=device)
        val_preds_list.append(p_val)
        test_preds_list.append(p_test)

        m_val_rmse = round(float(math.sqrt(mean_squared_error(y_val, p_val))), 4)
        m_test_rmse = round(float(math.sqrt(mean_squared_error(y_test, p_test))), 4)
        m_test_r2 = round(float(r2_score(y_test, p_test)), 4)

        # Keep member on CPU while subsequent members train so VRAM never accumulates
        model.to("cpu")
        if use_cuda:
            torch.cuda.empty_cache()
        trained_members.append(model)

        rel_ckpt = (
            str(ckpt_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if ckpt_path.is_relative_to(PROJECT_ROOT)
            else str(ckpt_path)
        )
        member_metrics.append(
            MemberMetrics(
                member_index=m_idx,
                ensemble_seed=ens_seed,
                best_epoch=best_ep,
                epochs_ran=epochs_ran,
                best_val_loss_scaled=best_val_scaled,
                val_rmse=m_val_rmse,
                test_rmse=m_test_rmse,
                test_r2=m_test_r2,
                train_time_sec=dt,
                peak_vram_gb=peak_gb,
                checkpoint_path=rel_ckpt,
            )
        )
        if len(train_df) >= 100:
            print(
                f"  [Split {split_seed} | Member {m_idx+1}/{ens_size} (s={ens_seed})] "
                f"ep={best_ep}/{epochs_ran} val_RMSE={m_val_rmse:.4f} test_RMSE={m_test_rmse:.4f} "
                f"R2={m_test_r2:.4f} VRAM={peak_gb:.3f}GB time={dt:.1f}s",
                flush=True,
            )

    total_time = round(time.perf_counter() - t_start_all, 3)

    # Aggregate ensemble predictions on Val & Test
    val_mat = np.stack(val_preds_list, axis=1)  # (N_val, K)
    test_mat = np.stack(test_preds_list, axis=1)  # (N_test, K)

    mu_val = val_mat.mean(axis=1)
    sigma_val = val_mat.std(axis=1, ddof=0)
    mu_test = test_mat.mean(axis=1)
    sigma_test = test_mat.std(axis=1, ddof=0)

    ens_val_rmse = round(float(math.sqrt(mean_squared_error(y_val, mu_val))), 4)
    ens_test_rmse = round(float(math.sqrt(mean_squared_error(y_test, mu_test))), 4)
    ens_test_mae = round(float(mean_absolute_error(y_test, mu_test)), 4)
    ens_test_r2 = round(float(r2_score(y_test, mu_test)), 4)
    pearson_r = round(float(stats.pearsonr(y_test, mu_test).statistic), 4)
    spearman_rho = round(float(stats.spearmanr(y_test, mu_test).statistic), 4)

    # Fit epistemic variance multiplier alpha strictly on Val fold
    alpha_opt, val_nll_uncal, val_nll_cal = fit_variance_scale_on_val(
        y_val=y_val,
        mu_val=mu_val,
        sigma_ens_val=sigma_val,
        pic50_std_val=std_val_label,
        noise_floor=noise_floor,
    )
    aleatoric_test_var = (noise_floor**2) + np.clip(std_test_label, 0.0, None) ** 2
    test_nll_cal = round(
        _heteroscedastic_gaussian_nll(y_test, mu_test, sigma_test, aleatoric_test_var, alpha=alpha_opt),
        4,
    )

    sigma_total_test = np.sqrt((alpha_opt**2) * (sigma_test**2) + aleatoric_test_var)
    abs_err_test = np.abs(y_test - mu_test)

    cov68_all = round(float(np.mean(abs_err_test <= 1.0 * sigma_total_test)), 4)
    cov95_all = round(float(np.mean(abs_err_test <= 1.96 * sigma_total_test)), 4)

    clean_mask = std_test_label <= clean_max_std
    n_clean = int(clean_mask.sum())
    if n_clean >= 5:
        cov68_clean = round(
            float(np.mean(abs_err_test[clean_mask] <= 1.0 * sigma_total_test[clean_mask])), 4
        )
        cov95_clean = round(
            float(np.mean(abs_err_test[clean_mask] <= 1.96 * sigma_total_test[clean_mask])), 4
        )
        err_sig_clean = round(
            float(stats.spearmanr(abs_err_test[clean_mask], sigma_test[clean_mask]).statistic), 4
        )
        sparsification = compute_sparsification_curve(
            y_test[clean_mask], mu_test[clean_mask], sigma_test[clean_mask]
        )
    else:
        cov68_clean = cov68_all
        cov95_clean = cov95_all
        err_sig_clean = 0.0
        sparsification = compute_sparsification_curve(y_test, mu_test, sigma_test)

    err_sig_all = round(float(stats.spearmanr(abs_err_test, sigma_test).statistic), 4)

    # Assemble live PotencyEnsemble object
    ensemble = PotencyEnsemble(
        members=trained_members,
        split_seed=split_seed,
        variance_scale_alpha=alpha_opt,
        default_beta=default_beta,
        batch_size=batch_size * 2,
        device=device,
    )

    # OOD chemical distance monotonicity check
    morgan_r = int(val_cfg.get("morgan_radius", 2))
    morgan_bits = int(val_cfg.get("morgan_nbits", 2048))
    train_smiles = train_df["smiles"].astype(str).tolist()
    test_smiles = test_df["smiles"].astype(str).tolist()

    rng = np.random.default_rng(split_seed)
    train_sample_idx = rng.choice(len(train_smiles), size=min(400, len(train_smiles)), replace=False)
    train_sample_smi = [train_smiles[int(i)] for i in train_sample_idx]
    train_sample_pred = ensemble.predict(train_sample_smi, beta=default_beta)

    test_max_sim = compute_max_train_tanimoto(
        test_smiles, train_smiles, radius=morgan_r, nbits=morgan_bits
    )
    test_dist = 1.0 - test_max_sim

    ood_smiles = [smi for _, smi in OOD_NON_KINASE_PANEL]
    ood_max_sim = compute_max_train_tanimoto(
        ood_smiles, train_smiles, radius=morgan_r, nbits=morgan_bits
    )
    ood_pred = ensemble.predict(ood_smiles, beta=default_beta)

    near_mask = test_dist < 0.40
    mid_mask = (test_dist >= 0.40) & (test_dist < 0.60)
    far_mask = test_dist >= 0.60

    def _bin_stats(sigmas: np.ndarray, mus: np.ndarray, dists: np.ndarray) -> dict[str, float]:
        if len(sigmas) == 0:
            return {"n": 0, "mean_sigma": 0.0, "median_sigma": 0.0, "mean_mu": 0.0, "mean_tanimoto_dist": 0.0}
        return {
            "n": int(len(sigmas)),
            "mean_sigma": round(float(np.mean(sigmas)), 4),
            "median_sigma": round(float(np.median(sigmas)), 4),
            "mean_mu": round(float(np.mean(mus)), 4),
            "mean_tanimoto_dist": round(float(np.mean(dists)), 4),
        }

    ood_bins: dict[str, dict[str, float]] = {
        "in_domain_train_sample": _bin_stats(
            train_sample_pred.std_pic50, train_sample_pred.mean_pic50, np.zeros(len(train_sample_smi))
        ),
        "novel_scaffold_near_lt_0.40": _bin_stats(
            sigma_test[near_mask], mu_test[near_mask], test_dist[near_mask]
        ),
        "novel_scaffold_mid_0.40_0.60": _bin_stats(
            sigma_test[mid_mask], mu_test[mid_mask], test_dist[mid_mask]
        ),
        "novel_scaffold_far_ge_0.60": _bin_stats(
            sigma_test[far_mask], mu_test[far_mask], test_dist[far_mask]
        ),
        "external_non_kinase_ood_panel": _bin_stats(
            ood_pred.std_pic50, ood_pred.mean_pic50, 1.0 - ood_max_sim
        ),
    }

    # Evaluate LCB across configured beta sweep [0.0, 0.5, 1.0, 2.0]
    strong_thresh = float(cfg["dataset"].get("potency_threshold_strong_pic50", 8.0))
    lcb_beta_summary: dict[str, dict[str, float]] = {}
    for b_val in beta_sweep:
        lcb_test = mu_test - b_val * sigma_test
        lcb_ood = ood_pred.mean_pic50 - b_val * ood_pred.std_pic50
        top20_idx = np.argsort(-lcb_test)[: min(20, len(lcb_test))]
        lcb_beta_summary[str(b_val)] = {
            "beta": b_val,
            "test_top20_true_pic50_mean": round(float(np.mean(y_test[top20_idx])), 4),
            "test_top20_true_strong_frac": round(float(np.mean(y_test[top20_idx] >= strong_thresh)), 4),
            "test_top20_mean_sigma": round(float(np.mean(sigma_test[top20_idx])), 4),
            "ood_panel_mean_lcb": round(float(np.mean(lcb_ood)), 4),
            "ood_panel_max_lcb": round(float(np.max(lcb_ood)), 4),
        }

    # Reference drug check (Erlotinib)
    erlotinib_smi = Chem.MolToSmiles(Chem.MolFromSmiles(str(cfg["target"]["reference_drug_smiles"])))
    erl_pred = ensemble.predict([erlotinib_smi], beta=default_beta)
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    erl_rows = all_df[all_df["smiles"] == erlotinib_smi]
    erl_true = float(erl_rows["pic50"].iloc[0]) if not erl_rows.empty else float("nan")

    # Persist lightweight tracked manifest.json inside models/potency_ensemble/seed_<S>/
    manifest = {
        "split_seed": int(split_seed),
        "architecture": str(sur_cfg["architecture"]),
        "ensemble_size": ens_size,
        "ensemble_seeds": ens_seeds,
        "variance_scale_alpha": alpha_opt,
        "lcb_default_beta": default_beta,
        "ensemble_val_rmse": ens_val_rmse,
        "ensemble_test_rmse": ens_test_rmse,
        "ensemble_test_r2": ens_test_r2,
        "peak_vram_gb": max_peak_vram_gb,
        "members": [
            {
                "member_index": m.member_index,
                "ensemble_seed": m.ensemble_seed,
                "best_epoch": m.best_epoch,
                "val_rmse": m.val_rmse,
                "test_rmse": m.test_rmse,
                "checkpoint_relpath": m.checkpoint_path,
            }
            for m in member_metrics
        ],
    }
    (seed_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    report = SplitEnsembleReport(
        split_seed=int(split_seed),
        n_train=len(train_df),
        n_val=len(val_df),
        n_test=len(test_df),
        ensemble_size=ens_size,
        device_used=str(device),
        total_train_time_sec=total_time,
        peak_vram_gb=max_peak_vram_gb,
        single_member_rmse_mean=round(float(np.mean([m.test_rmse for m in member_metrics])), 4),
        single_member_rmse_std=round(float(np.std([m.test_rmse for m in member_metrics])), 4),
        single_member_r2_mean=round(float(np.mean([m.test_r2 for m in member_metrics])), 4),
        ensemble_val_rmse=ens_val_rmse,
        ensemble_test_rmse=ens_test_rmse,
        ensemble_test_mae=ens_test_mae,
        ensemble_test_r2=ens_test_r2,
        ensemble_test_pearson_r=pearson_r,
        ensemble_test_spearman_rho=spearman_rho,
        variance_scale_alpha=alpha_opt,
        val_nll_uncalibrated=val_nll_uncal,
        val_nll_calibrated=val_nll_cal,
        test_nll_calibrated=test_nll_cal,
        coverage_68_total_test=cov68_all,
        coverage_95_total_test=cov95_all,
        coverage_68_clean_subset=cov68_clean,
        coverage_95_clean_subset=cov95_clean,
        n_clean_subset=n_clean,
        error_sigma_spearman_clean=err_sig_clean,
        error_sigma_spearman_all=err_sig_all,
        sparsification_rmse_by_keep_frac=sparsification,
        ood_bins=ood_bins,
        lcb_beta_summary=lcb_beta_summary,
        erlotinib_pred_mean=round(float(erl_pred.mean_pic50[0]), 4),
        erlotinib_pred_std=round(float(erl_pred.std_pic50[0]), 4),
        erlotinib_true_pic50=round(erl_true, 4),
        members=member_metrics,
    )
    return ensemble, report


def save_calibration_figure(
    reports: list[SplitEnsembleReport],
    dest_png: Path | None = None,
) -> Path:
    """Render a 3-panel thesis-ready diagnostic plot for Step 5 uncertainty calibration."""
    out_path = (
        Path(dest_png)
        if dest_png is not None
        else RESULTS_DIR / "figures" / "step5_uncertainty_calibration.png"
    )
    work = ensure_ascii_dir("figures")
    staged_png = work / "step5_uncertainty_calibration.png"

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=160)

    # Panel A: Sparsification / Oracle Rejection Curve
    ax0 = axes[0]
    for rep in reports:
        fracs = [int(k.rstrip("%")) for k in rep.sparsification_rmse_by_keep_frac]
        rmses = list(rep.sparsification_rmse_by_keep_frac.values())
        ax0.plot(fracs, rmses, marker="o", linewidth=2.0, label=f"Seed {rep.split_seed}")
    ax0.invert_xaxis()
    ax0.set_xlabel("Retained Fraction (Most Certain %)")
    ax0.set_ylabel("Clean-Subset Test RMSE (pIC50)")
    ax0.set_title("A. Uncertainty Sparsification Curve")
    ax0.grid(True, alpha=0.3)
    ax0.legend(frameon=False)

    # Panel B: Epistemic Sigma vs Chemical Domain Shift
    ax1 = axes[1]
    bin_keys = [
        ("in_domain_train_sample", "Train\n(In-Dist)"),
        ("novel_scaffold_near_lt_0.40", "Test\nDist<0.4"),
        ("novel_scaffold_mid_0.40_0.60", "Test\n0.4-0.6"),
        ("novel_scaffold_far_ge_0.60", "Test\nDist>=0.6"),
        ("external_non_kinase_ood_panel", "Non-Kinase\nOOD"),
    ]
    labels = [lbl for _, lbl in bin_keys]
    means = [
        float(np.mean([r.ood_bins[k]["mean_sigma"] for r in reports]))
        for k, _ in bin_keys
    ]
    stds = [
        float(np.std([r.ood_bins[k]["mean_sigma"] for r in reports]))
        for k, _ in bin_keys
    ]
    bars = ax1.bar(
        labels,
        means,
        yerr=stds if len(reports) > 1 else None,
        capsize=4,
        color=["#2b5c8f", "#388087", "#6fb3b8", "#e09f3e", "#c14953"],
    )
    for bar, val in zip(bars, means):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.01,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax1.set_ylabel("Mean Ensemble Std sigma(x) [pIC50]")
    ax1.set_title("B. Epistemic Uncertainty vs Domain Shift")
    ax1.grid(True, axis="y", alpha=0.3)

    # Panel C: LCB Beta Sweep — Test Top-20 Potency vs OOD Penalty
    ax2 = axes[2]
    betas = [float(k) for k in reports[0].lcb_beta_summary]
    top20_means = [
        float(np.mean([r.lcb_beta_summary[str(b)]["test_top20_true_pic50_mean"] for r in reports]))
        for b in betas
    ]
    ood_lcbs = [
        float(np.mean([r.lcb_beta_summary[str(b)]["ood_panel_mean_lcb"] for r in reports]))
        for b in betas
    ]
    ax2.plot(betas, top20_means, marker="s", linewidth=2.2, color="#1d6f42", label="Test Top-20 True pIC50")
    ax2.plot(betas, ood_lcbs, marker="^", linewidth=2.2, color="#c14953", label="OOD Decoy Mean LCB")
    ax2.set_xlabel("LCB Penalty Coefficient beta")
    ax2.set_ylabel("pIC50 / LCB Score")
    ax2.set_title("C. LCB Beta Sensitivity (Signal vs OOD)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(str(staged_png), bbox_inches="tight")
    plt.close(fig)
    return sync_from_ascii(staged_png, out_path)


def run_step5_training(
    seeds: Sequence[int] | None = None,
    config: dict[str, Any] | None = None,
    force_retrain: bool = False,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Train and evaluate the 5-member D-MPNN potency ensemble across configured split seeds."""
    cfg = config if config is not None else load_config()
    eval_seeds = [int(s) for s in (seeds if seeds is not None else cfg["reproducibility"]["seeds"])]

    reports: list[SplitEnsembleReport] = []
    for s in eval_seeds:
        ens, rep = train_potency_ensemble_for_seed(
            split_seed=s, config=cfg, force_retrain=force_retrain
        )
        ens.release_gpu()
        reports.append(rep)

    fig_path = save_calibration_figure(reports)

    summary = {
        "phase": "Step 5 (Phase 2A) - 5-Member Chemprop v2 D-MPNN Potency Ensemble & LCB Calibration",
        "architecture": cfg["potency_surrogate"]["architecture"],
        "ensemble_size": int(cfg["potency_surrogate"]["ensemble_size"]),
        "split_seeds_evaluated": eval_seeds,
        "aggregate_across_seeds": {
            "ensemble_test_rmse_mean": round(float(np.mean([r.ensemble_test_rmse for r in reports])), 4),
            "ensemble_test_rmse_std": round(float(np.std([r.ensemble_test_rmse for r in reports])), 4),
            "single_member_test_rmse_mean": round(
                float(np.mean([r.single_member_rmse_mean for r in reports])), 4
            ),
            "ensemble_rmse_gain_over_single": round(
                float(
                    np.mean([r.single_member_rmse_mean - r.ensemble_test_rmse for r in reports])
                ),
                4,
            ),
            "ensemble_test_r2_mean": round(float(np.mean([r.ensemble_test_r2 for r in reports])), 4),
            "ensemble_test_r2_std": round(float(np.std([r.ensemble_test_r2 for r in reports])), 4),
            "ensemble_test_spearman_mean": round(
                float(np.mean([r.ensemble_test_spearman_rho for r in reports])), 4
            ),
            "coverage_68_total_mean": round(
                float(np.mean([r.coverage_68_total_test for r in reports])), 4
            ),
            "coverage_95_total_mean": round(
                float(np.mean([r.coverage_95_total_test for r in reports])), 4
            ),
            "coverage_68_clean_mean": round(
                float(np.mean([r.coverage_68_clean_subset for r in reports])), 4
            ),
            "coverage_95_clean_mean": round(
                float(np.mean([r.coverage_95_clean_subset for r in reports])), 4
            ),
            "in_domain_sigma_mean": round(
                float(np.mean([r.ood_bins["in_domain_train_sample"]["mean_sigma"] for r in reports])), 4
            ),
            "far_scaffold_sigma_mean": round(
                float(np.mean([r.ood_bins["novel_scaffold_far_ge_0.60"]["mean_sigma"] for r in reports])), 4
            ),
            "non_kinase_ood_sigma_mean": round(
                float(np.mean([r.ood_bins["external_non_kinase_ood_panel"]["mean_sigma"] for r in reports])), 4
            ),
            "peak_vram_gb_max": round(float(max(r.peak_vram_gb for r in reports)), 4),
            "total_wall_time_sec": round(float(sum(r.total_train_time_sec for r in reports)), 2),
        },
        "calibration_figure": str(fig_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if fig_path.is_relative_to(PROJECT_ROOT)
        else str(fig_path),
        "per_seed": [asdict(r) for r in reports],
    }

    dest_json = (
        Path(output_json)
        if output_json is not None
        else RESULTS_DIR / "step5_potency_ensemble_metrics.json"
    )
    dest_json.parent.mkdir(parents=True, exist_ok=True)
    dest_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    summary = run_step5_training()
    agg = summary["aggregate_across_seeds"]
    print("=== Step 5: 5-Member Chemprop v2 D-MPNN Potency Ensemble Summary ===")
    print(f"Seeds evaluated        : {summary['split_seeds_evaluated']}")
    print(
        f"Test RMSE (Ensemble)   : {agg['ensemble_test_rmse_mean']:.4f} +/- {agg['ensemble_test_rmse_std']:.4f} "
        f"(vs Single-Model {agg['single_member_test_rmse_mean']:.4f}, gain={agg['ensemble_rmse_gain_over_single']:+.4f})"
    )
    print(
        f"Test R^2 / Spearman    : R^2={agg['ensemble_test_r2_mean']:.4f} +/- {agg['ensemble_test_r2_std']:.4f} | "
        f"Spearman={agg['ensemble_test_spearman_mean']:.4f}"
    )
    print(
        f"Empirical Coverage     : Clean 68%={agg['coverage_68_clean_mean']:.3f}, 95%={agg['coverage_95_clean_mean']:.3f} | "
        f"Total 68%={agg['coverage_68_total_mean']:.3f}, 95%={agg['coverage_95_total_mean']:.3f}"
    )
    print(
        f"OOD Sigma Expansion    : Train={agg['in_domain_sigma_mean']:.4f} -> "
        f"FarTest={agg['far_scaffold_sigma_mean']:.4f} -> "
        f"NonKinaseOOD={agg['non_kinase_ood_sigma_mean']:.4f}"
    )
    print(
        f"Hardware               : Peak VRAM = {agg['peak_vram_gb_max']:.4f} GB (<= 3.5 GB) | "
        f"Total Train Time = {agg['total_wall_time_sec']:.1f} s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
