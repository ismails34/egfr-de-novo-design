"""Step 7 (Phase 3): AstraZeneca `REINVENT4` Generative RL + Murcko Memory + Reward Bridge.

Design & cross-step contracts
-----------------------------
1. **Ablation Modes (`B1`, `B2`, `B3`, `B4`):**
   - `B1` (`single_member=True`, `use_lcb=False`, `use_multi_objective=False`):
     Optimizes a single D-MPNN potency member `mu_0(x)` with zero uncertainty
     penalty and zero structural/ADMET constraints -> exposes reward hacking!
   - `B2` (`use_lcb=False`, `use_multi_objective=True`):
     Adds `DockingSurrogate + QED + SA-Score + ADMET - PAINS`, but potency uses
     unpenalized ensemble mean `mu(x)` (`beta = 0.0`).
   - `B3` (`use_lcb=True`, `use_multi_objective=True`, static docking surrogate):
     Uses uncertainty-penalized `LCB = mu(x) - beta * sigma(x)` + static 400-call
     docking surrogate.
   - `B4` (`use_lcb=True`, `use_multi_objective=True`, `use_active_learning=True`):
     Step 8 calls `run_reinvent_rl(..., resume_from_dir=..., scorer=...)` across
     3 rounds (`3 x 150 steps`), updating the `DockingSurrogate` with 200 fresh
     real 3D `GNINA` dockings per round while preserving Agent weights and the
     `IdenticalMurckoScaffold` diversity memory across rounds!

2. **Strict Sequential GPU VRAM Discipline (`CLAUDE.md` Rule 2.3):**
   - Surrogate neural networks (`PotencyEnsemble` & `DockingSurrogate`) are kept
     on `scorer_device` (`"cpu"` by default) during RL steps while ONLY
     `REINVENT4`'s `Prior` and `Agent` RNNs reside on `cuda` (`~0.58 GB` peak
     VRAM, 6x below the `3.5 GB` ceiling).
   - On completion, `Prior`, `Agent`, and `Adam` optimizer states are explicitly
     freed and `torch.cuda.empty_cache()` is called before returning.
"""

from __future__ import annotations

import gc
import json
import logging
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from src.data.chembl_egfr import murcko_scaffold
from src.data.scaffold_split import load_split
from src.rl.reinvent_env import ensure_reinvent4_ready
from src.scoring.multi_objective import (
    MultiObjectiveScorer,
    ScoringMode,
    mode_from_ablation,
)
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


@dataclass(frozen=True)
class RLStepMetrics:
    """Per-step telemetry for learning curves, scaffold exploration, and GPU VRAM."""

    step: int
    n_sampled: int
    n_valid: int
    validity_rate: float
    n_unique_valid: int
    extrinsic_score_mean: float
    extrinsic_score_max: float
    penalized_score_mean: float
    pic50_mean_avg: float
    pic50_std_avg: float
    pic50_lcb_avg: float
    docking_pred_avg: float
    docking_std_avg: float
    qed_avg: float
    sa_score_avg: float
    pains_frac: float
    murcko_buckets_total: int
    murcko_buckets_full: int
    memory_smiles_total: int
    dap_loss: float
    peak_vram_gb: float
    step_time_sec: float


@dataclass
class RLRunResult:
    """Complete artifacts and summary returned by a REINVENT4 RL run or AL round."""

    mode: str
    beta: float
    seed: int
    split_seed: int
    steps_completed: int
    batch_size: int
    total_sampled: int
    total_valid: int
    validity_rate: float
    n_unique_valid_molecules: int
    n_unique_scaffolds: int
    n_novel_molecules: int
    novelty_fraction: float
    murcko_buckets_total: int
    murcko_buckets_full: int
    initial_5step_score_mean: float
    final_5step_score_mean: float
    score_gain: float
    top10_score_mean: float
    top50_score_mean: float
    top50_pic50_mean: float
    top50_pic50_std_mean: float
    top50_pic50_lcb_mean: float
    top50_docking_pred_mean: float
    top50_qed_mean: float
    top50_sa_mean: float
    top50_pains_frac: float
    top50_novelty_frac: float
    peak_vram_gb: float
    wall_time_sec: float
    output_dir: str
    agent_checkpoint_path: str
    diversity_memory_path: str
    telemetry_csv_path: str
    candidates_csv_path: str
    summary_json_path: str
    candidates_df: pd.DataFrame
    telemetry_df: pd.DataFrame

    def to_summary_dict(self) -> dict[str, Any]:
        data = {
            k: v
            for k, v in self.__dict__.items()
            if k not in ("candidates_df", "telemetry_df")
        }
        return data


# ---------------------------------------------------------------------------
# Diversity Filter State Persistence (for Multi-Round Active Learning in Step 8)
# ---------------------------------------------------------------------------
def save_diversity_state(df_filter: Any, dest_json: Path) -> Path:
    """Serialize `IdenticalMurckoScaffold` SMILES + scaffold bucket counts to JSON."""
    payload = {
        "filter_type": type(df_filter).__name__,
        "bucket_size": int(df_filter.bucket_size),
        "minscore": float(df_filter.minscore),
        "minsimilarity": float(df_filter.minsimilarity) if df_filter.minsimilarity is not None else None,
        "smiles_memory": sorted(str(s) for s in df_filter.smiles_memory),
        "scaffold_counts": {
            str(scaf): int(cnt) for scaf, cnt in dict(df_filter.scaffold_memory).items()
        },
    }
    dest_json.parent.mkdir(parents=True, exist_ok=True)
    dest_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return dest_json


def load_diversity_state(df_filter: Any, src_json: Path) -> None:
    """Restore previously visited SMILES and Murcko scaffold counts into `df_filter`."""
    payload = json.loads(Path(src_json).read_text(encoding="utf-8"))
    df_filter.smiles_memory = set(payload.get("smiles_memory", []))
    df_filter.scaffold_memory.clear()
    for scaf, cnt in payload.get("scaffold_counts", {}).items():
        df_filter.scaffold_memory[str(scaf)] = int(cnt)


# ---------------------------------------------------------------------------
# Training-Set Tanimoto Novelty Annotator
# ---------------------------------------------------------------------------
def _build_morgan_fps(smiles_list: Sequence[str], radius: int, nbits: int) -> list[Any]:
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=int(radius), fpSize=int(nbits))
    fps = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
        if mol is not None:
            fps.append(fpgen.GetFingerprint(mol))
    return fps


def annotate_novelty_and_scaffolds(
    candidates_df: pd.DataFrame,
    train_smiles: Sequence[str],
    morgan_radius: int = 2,
    morgan_nbits: int = 2048,
    novelty_max_tanimoto: float = 0.40,
) -> pd.DataFrame:
    """Add `scaffold`, `max_train_tanimoto`, and `is_novel` (`< 0.40`) columns."""
    out = candidates_df.copy()
    if out.empty:
        out["scaffold"] = pd.Series(dtype="object")
        out["max_train_tanimoto"] = pd.Series(dtype="float64")
        out["is_novel"] = pd.Series(dtype="bool")
        return out

    fpgen = rdFingerprintGenerator.GetMorganGenerator(
        radius=int(morgan_radius), fpSize=int(morgan_nbits)
    )
    train_fps = _build_morgan_fps(train_smiles, radius=morgan_radius, nbits=morgan_nbits)

    scaffolds: list[str] = []
    max_sims: list[float] = []
    for smi in out["smiles"].astype(str):
        scaffolds.append(murcko_scaffold(smi))
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not train_fps:
            max_sims.append(0.0)
        else:
            q_fp = fpgen.GetFingerprint(mol)
            max_sims.append(round(float(max(DataStructs.BulkTanimotoSimilarity(q_fp, train_fps))), 4))

    out["scaffold"] = scaffolds
    out["max_train_tanimoto"] = max_sims
    out["is_novel"] = out["max_train_tanimoto"] < float(novelty_max_tanimoto)
    return out


# ---------------------------------------------------------------------------
# Core REINVENT4 RL Execution Engine
# ---------------------------------------------------------------------------
class _CudaSafeInception:
    """Adapter converting CUDA tensors to CPU NumPy before REINVENT4 `Inception`.

    Upstream `REINVENT4` (`reward.py:259` -> `inception.py:298`) passes CUDA
    tensors into `Inception`, which then calls `np.array([e[Order.SCORES] ...])`
    when `diversity_filter` is active, raising `TypeError: can't convert cuda:0
    device type tensor to numpy`. Converting `(scores, prior_lls, agent_lls)` to
    CPU NumPy arrays fixes CUDA + Inception + DiversityFilter cleanly.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    @staticmethod
    def _to_cpu_np(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return x

    def __call__(
        self,
        orig_smilies: Any,
        scores: Any,
        prior_lls: Any,
        agent_lls: Any = None,
        agent: Any = None,
        relevance: Any = None,
    ) -> Any:
        return self._inner(
            orig_smilies,
            self._to_cpu_np(scores),
            self._to_cpu_np(prior_lls),
            self._to_cpu_np(agent_lls) if agent_lls is not None else None,
            agent=agent,
            relevance=relevance,
        )


def _move_scorer_off_gpu(scorer: MultiObjectiveScorer, scorer_device: str) -> None:
    """Ensure surrogate models sit on `scorer_device` (`cpu`) while REINVENT4 uses GPU."""
    for attr in ("potency", "docking_surrogate"):
        comp = getattr(scorer, attr, None)
        if comp is not None and hasattr(comp, "to"):
            comp.to(scorer_device)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_reinvent_rl(
    mode: str | ScoringMode = "B3",
    seed: int | None = None,
    split_seed: int | None = None,
    max_steps: int | None = None,
    batch_size: int | None = None,
    beta: float | None = None,
    config: dict[str, Any] | None = None,
    scorer: MultiObjectiveScorer | None = None,
    output_dir: Path | None = None,
    resume_from_dir: Path | None = None,
    train_smiles_override: Sequence[str] | None = None,
    device: str = "auto",
) -> RLRunResult:
    """Run one REINVENT4 RL stage/round under `B1`, `B2`, `B3`, or `B4`.

    Step 8 Active Learning usage (`B4`):
        Round 1: `res1 = run_reinvent_rl("B4", seed=42, max_steps=150, scorer=s0, output_dir=d1)`
        Round 2: `res2 = run_reinvent_rl("B4", seed=42, max_steps=150, scorer=s1, resume_from_dir=d1, output_dir=d2)`
        Round 3: `res3 = run_reinvent_rl("B4", seed=42, max_steps=150, scorer=s2, resume_from_dir=d2, output_dir=d3)`
    """
    cfg = config if config is not None else load_config()
    rl_cfg = cfg["reinvent_rl"]
    hw_cfg = cfg["hardware"]
    val_cfg = cfg["validation"]

    scoring_mode = (
        mode
        if isinstance(mode, ScoringMode)
        else mode_from_ablation(str(mode), config=cfg, beta=beta)
    )
    run_seed = int(seed if seed is not None else cfg["reproducibility"]["primary_seed"])
    fold_seed = int(split_seed if split_seed is not None else run_seed)
    if fold_seed not in [int(s) for s in cfg["reproducibility"]["seeds"]]:
        fold_seed = int(cfg["reproducibility"]["primary_seed"])

    steps = int(max_steps if max_steps is not None else rl_cfg["steps_per_round"])
    b_size = int(batch_size if batch_size is not None else rl_cfg["batch_size"])
    lr = float(rl_cfg.get("learning_rate", 1e-4))
    dap_sigma = float(rl_cfg.get("dap_sigma", 120.0))
    bucket_size = int(rl_cfg["bucket_size"])
    minsimilarity = float(rl_cfg["minsimilarity"])
    minscore = float(rl_cfg.get("diversity_minscore", 0.35))
    randomize_smiles = bool(rl_cfg.get("randomize_smiles", True))
    isomeric_smiles = bool(rl_cfg.get("isomeric_smiles", False))
    use_inception = bool(rl_cfg.get("use_inception", True))
    inc_mem_size = int(rl_cfg.get("inception_memory_size", 50))
    inc_sample_size = int(rl_cfg.get("inception_sample_size", 10))
    scorer_device = str(rl_cfg.get("scorer_device", "cpu"))
    vram_ceiling_gb = float(hw_cfg.get("vram_ceiling_gb", 3.5))

    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else RESULTS_DIR / "runs" / f"rl_{scoring_mode.name}_s{run_seed}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seed Python, NumPy, and PyTorch RNGs deterministically
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run_seed)

    # Ensure REINVENT4 code & Zenodo prior are present
    env = ensure_reinvent4_ready(cfg)

    from reinvent.models.model_factory.sample_batch import SmilesState
    from reinvent.runmodes.create_adapter import create_adapter
    from reinvent.runmodes.RL.memories.filters.identical_murcko_scaffold import (
        IdenticalMurckoScaffold,
    )
    from reinvent.runmodes.RL.memories.inception import Inception
    from reinvent.runmodes.RL.memories.penalties.step_penalty import StepPenalty
    from reinvent.runmodes.RL.reward import RLReward, dap_strategy
    from reinvent.runmodes.samplers.reinvent import ReinventSampler
    from reinvent.runmodes.utils import disable_gradients

    # Build or prepare MultiObjectiveScorer on CPU BEFORE loading REINVENT4 onto GPU
    owns_scorer = scorer is None
    active_scorer = (
        scorer
        if scorer is not None
        else MultiObjectiveScorer.build(
            mode=scoring_mode,
            split_seed=fold_seed,
            config=cfg,
            device=scorer_device,
        )
    )
    if bool(hw_cfg.get("sequential_gpu_execution", True)):
        _move_scorer_off_gpu(active_scorer, scorer_device=scorer_device)

    if device == "auto":
        rl_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        rl_dev = torch.device(device)

    use_cuda = rl_dev.type == "cuda"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    # Silence benign xxhash version notice inside REINVENT4's create_adapter
    adapter_logger = logging.getLogger("reinvent.runmodes.create_adapter")
    prev_level = adapter_logger.level
    adapter_logger.setLevel(logging.CRITICAL)
    try:
        prior, _, _ = create_adapter(str(env.prior_path), "inference", rl_dev)
        disable_gradients(prior)

        agent_source_path = env.prior_path
        if resume_from_dir is not None:
            prev_ckpt = Path(resume_from_dir) / "agent_checkpoint.pt"
            if not prev_ckpt.exists():
                raise FileNotFoundError(
                    f"resume_from_dir was given ({resume_from_dir}), but {prev_ckpt} does not exist"
                )
            agent_source_path = stage_to_ascii(
                prev_ckpt,
                subdir="rl_agent_resume",
                filename=f"resume_{scoring_mode.name}_s{run_seed}.pt",
            )
        agent, _, _ = create_adapter(str(agent_source_path), "training", rl_dev)
    finally:
        adapter_logger.setLevel(prev_level)

    sampler = ReinventSampler(
        agent,
        batch_size=b_size,
        sample_strategy="multinomial",
        isomeric=isomeric_smiles,
        randomize_smiles=randomize_smiles,
    )

    df_filter = IdenticalMurckoScaffold(
        penalty_function=StepPenalty(bucket_size=bucket_size),
        intrinsic_reward=None,
        bucket_size=bucket_size,
        minscore=minscore,
        minsimilarity=minsimilarity,
        penalty_multiplier=None,
        rdkit_smiles_flags={},
    )
    if resume_from_dir is not None:
        prev_mem = Path(resume_from_dir) / "diversity_memory.json"
        if prev_mem.exists():
            load_diversity_state(df_filter, prev_mem)

    inception = (
        _CudaSafeInception(
            Inception(
                memory_size=inc_mem_size,
                sample_size=inc_sample_size,
                seed_smilies=[],
                scoring_function=None,
                prior=prior,
                diversity_filter=df_filter,
            )
        )
        if use_inception
        else None
    )

    optimizer = torch.optim.Adam(agent.get_network_parameters(), lr=lr)
    rl_reward = RLReward(optimizer=optimizer, sigma=dap_sigma, strategy=dap_strategy)

    step_records: list[RLStepMetrics] = []
    best_by_smiles: dict[str, dict[str, Any]] = {}
    total_sampled = 0
    total_valid = 0
    max_peak_vram_gb = 0.0
    t_run_start = time.perf_counter()

    try:
        for step_idx in range(1, steps + 1):
            t_step = time.perf_counter()
            sampled = sampler.sample([])
            n_cur = len(sampled.smilies)
            total_sampled += n_cur

            valid_state_mask = sampled.states != SmilesState.INVALID
            scored_df = active_scorer.score(sampled.smilies)
            valid_mask = valid_state_mask & scored_df["valid"].to_numpy(dtype=bool)
            n_val = int(valid_mask.sum())
            total_valid += n_val

            extrinsic_scores = scored_df["score"].to_numpy(dtype=np.float32)
            extrinsic_scores[~valid_mask] = 0.0
            penalized_scores = extrinsic_scores.copy()

            df_filter.update_score(penalized_scores, sampled, valid_mask)

            agent_nlls = agent.likelihood_smiles(sampled.items2)
            prior_nlls = prior.likelihood_smiles(sampled.items2)
            valid_indices = np.argwhere(sampled.states == SmilesState.VALID).flatten()

            _, _, _, loss_tensor = rl_reward(
                sampled.output,
                penalized_scores,
                agent_nlls,
                prior_nlls,
                valid_indices,
                inception,
                agent,
            )
            loss_val = float(loss_tensor.detach().cpu().item())

            step_vram_gb = (
                round(float(torch.cuda.max_memory_allocated()) / (1024.0**3), 4)
                if use_cuda
                else 0.0
            )
            if step_vram_gb > vram_ceiling_gb:
                raise RuntimeError(
                    f"VRAM ceiling exceeded during REINVENT4 RL step {step_idx}: "
                    f"{step_vram_gb:.3f} GB > {vram_ceiling_gb:.3f} GB"
                )
            max_peak_vram_gb = max(max_peak_vram_gb, step_vram_gb)

            # Record unique valid molecules generated so far (retaining highest extrinsic score)
            for row_i in np.flatnonzero(valid_mask):
                smi_raw = str(sampled.smilies[int(row_i)])
                mol = Chem.MolFromSmiles(smi_raw)
                if mol is None:
                    continue
                canon_smi = Chem.MolToSmiles(mol)
                sc = float(extrinsic_scores[int(row_i)])
                prev = best_by_smiles.get(canon_smi)
                if prev is None or sc > float(prev["score"]):
                    row_dict = scored_df.iloc[int(row_i)].to_dict()
                    row_dict["smiles"] = canon_smi
                    row_dict["score"] = round(sc, 6)
                    row_dict["penalized_score"] = round(float(penalized_scores[int(row_i)]), 6)
                    row_dict["first_step"] = prev["first_step"] if prev is not None else step_idx
                    best_by_smiles[canon_smi] = row_dict

            if n_val > 0:
                val_sub = scored_df[valid_mask]
                ext_mean = float(extrinsic_scores[valid_mask].mean())
                ext_max = float(extrinsic_scores[valid_mask].max())
                pen_mean = float(penalized_scores[valid_mask].mean())
                pic_m = float(val_sub["pic50_mean"].mean())
                pic_s = float(val_sub["pic50_std"].mean())
                pic_l = float(val_sub["pic50_lcb"].mean())
                dock_m = (
                    float(val_sub["docking_pred"].mean())
                    if "docking_pred" in val_sub.columns
                    else float("nan")
                )
                dock_s = (
                    float(val_sub["docking_std"].mean())
                    if "docking_std" in val_sub.columns
                    else float("nan")
                )
                qed_m = float(val_sub["qed"].mean())
                sa_m = float(val_sub["sa_score"].mean())
                pains_f = float(val_sub["pains"].astype(bool).mean())
                n_uniq_batch = int(val_sub["smiles"].nunique())
            else:
                ext_mean = ext_max = pen_mean = pic_m = pic_s = pic_l = 0.0
                dock_m = dock_s = float("nan")
                qed_m = 0.0
                sa_m = 10.0
                pains_f = 1.0
                n_uniq_batch = 0

            step_records.append(
                RLStepMetrics(
                    step=step_idx,
                    n_sampled=n_cur,
                    n_valid=n_val,
                    validity_rate=round(n_val / max(1, n_cur), 4),
                    n_unique_valid=n_uniq_batch,
                    extrinsic_score_mean=round(ext_mean, 4),
                    extrinsic_score_max=round(ext_max, 4),
                    penalized_score_mean=round(pen_mean, 4),
                    pic50_mean_avg=round(pic_m, 4),
                    pic50_std_avg=round(pic_s, 4),
                    pic50_lcb_avg=round(pic_l, 4),
                    docking_pred_avg=round(dock_m, 4) if dock_m == dock_m else float("nan"),
                    docking_std_avg=round(dock_s, 4) if dock_s == dock_s else float("nan"),
                    qed_avg=round(qed_m, 4),
                    sa_score_avg=round(sa_m, 4),
                    pains_frac=round(pains_f, 4),
                    murcko_buckets_total=int(df_filter.count_total_buckets()),
                    murcko_buckets_full=int(df_filter.count_full_buckets()),
                    memory_smiles_total=int(df_filter.get_memory_size()),
                    dap_loss=round(loss_val, 4),
                    peak_vram_gb=step_vram_gb,
                    step_time_sec=round(time.perf_counter() - t_step, 3),
                )
            )

        # Save Agent checkpoint safely via ASCII staging
        ascii_ckpt_dir = ensure_ascii_dir("rl_ckpt_out")
        staged_agent_ckpt = ascii_ckpt_dir / f"agent_{scoring_mode.name}_s{run_seed}.pt"
        agent.model.save(str(staged_agent_ckpt))
        agent_ckpt_path = sync_from_ascii(staged_agent_ckpt, out_dir / "agent_checkpoint.pt")
        div_mem_path = save_diversity_state(df_filter, out_dir / "diversity_memory.json")

    finally:
        # Strict sequential VRAM cleanup
        del sampler, rl_reward, optimizer, inception, agent, prior
        if owns_scorer:
            for attr in ("potency", "docking_surrogate"):
                comp = getattr(active_scorer, attr, None)
                if comp is not None and hasattr(comp, "release_gpu"):
                    comp.release_gpu()
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    wall_time = round(time.perf_counter() - t_run_start, 3)

    # Assemble candidate & telemetry tables
    telemetry_df = pd.DataFrame([asdict(r) for r in step_records])
    telemetry_csv = out_dir / "step_telemetry.csv"
    telemetry_df.to_csv(telemetry_csv, index=False)

    if best_by_smiles:
        raw_cand_df = (
            pd.DataFrame(list(best_by_smiles.values()))
            .sort_values("score", ascending=False)
            .reset_index(drop=True)
        )
    else:
        raw_cand_df = pd.DataFrame(columns=["smiles", "score"])

    if train_smiles_override is not None:
        train_smiles = list(train_smiles_override)
    else:
        train_smiles = load_split(fold_seed)["train"]["smiles"].astype(str).tolist()

    candidates_df = annotate_novelty_and_scaffolds(
        raw_cand_df,
        train_smiles=train_smiles,
        morgan_radius=int(val_cfg.get("morgan_radius", 2)),
        morgan_nbits=int(val_cfg.get("morgan_nbits", 2048)),
        novelty_max_tanimoto=float(val_cfg.get("novelty_max_tanimoto", 0.40)),
    )
    candidates_csv = out_dir / "generated_candidates.csv"
    candidates_df.to_csv(candidates_csv, index=False)

    # Summary statistics
    n_cand = len(candidates_df)
    n_scaf = int(candidates_df["scaffold"].nunique()) if n_cand > 0 else 0
    n_novel = int(candidates_df["is_novel"].sum()) if n_cand > 0 else 0
    novel_frac = round(n_novel / max(1, n_cand), 4) if n_cand > 0 else 0.0

    head_k = min(5, len(telemetry_df))
    init_score = (
        round(float(telemetry_df["extrinsic_score_mean"].iloc[:head_k].mean()), 4)
        if head_k > 0
        else 0.0
    )
    final_score = (
        round(float(telemetry_df["extrinsic_score_mean"].iloc[-head_k:].mean()), 4)
        if head_k > 0
        else 0.0
    )

    top10 = candidates_df.head(10)
    top50 = candidates_df.head(50)

    def _col_mean(df_sub: pd.DataFrame, col: str, default: float = 0.0) -> float:
        if df_sub.empty or col not in df_sub.columns:
            return default
        vals = pd.to_numeric(df_sub[col], errors="coerce").dropna()
        return round(float(vals.mean()), 4) if not vals.empty else default

    summary_json = out_dir / "run_summary.json"
    result = RLRunResult(
        mode=scoring_mode.name,
        beta=scoring_mode.beta,
        seed=run_seed,
        split_seed=fold_seed,
        steps_completed=steps,
        batch_size=b_size,
        total_sampled=total_sampled,
        total_valid=total_valid,
        validity_rate=round(total_valid / max(1, total_sampled), 4),
        n_unique_valid_molecules=n_cand,
        n_unique_scaffolds=n_scaf,
        n_novel_molecules=n_novel,
        novelty_fraction=novel_frac,
        murcko_buckets_total=int(df_filter.count_total_buckets()),
        murcko_buckets_full=int(df_filter.count_full_buckets()),
        initial_5step_score_mean=init_score,
        final_5step_score_mean=final_score,
        score_gain=round(final_score - init_score, 4),
        top10_score_mean=_col_mean(top10, "score"),
        top50_score_mean=_col_mean(top50, "score"),
        top50_pic50_mean=_col_mean(top50, "pic50_mean"),
        top50_pic50_std_mean=_col_mean(top50, "pic50_std"),
        top50_pic50_lcb_mean=_col_mean(top50, "pic50_lcb"),
        top50_docking_pred_mean=_col_mean(top50, "docking_pred", float("nan")),
        top50_qed_mean=_col_mean(top50, "qed"),
        top50_sa_mean=_col_mean(top50, "sa_score"),
        top50_pains_frac=_col_mean(top50, "pains"),
        top50_novelty_frac=_col_mean(top50, "is_novel"),
        peak_vram_gb=max_peak_vram_gb,
        wall_time_sec=wall_time,
        output_dir=str(out_dir),
        agent_checkpoint_path=str(agent_ckpt_path),
        diversity_memory_path=str(div_mem_path),
        telemetry_csv_path=str(telemetry_csv),
        candidates_csv_path=str(candidates_csv),
        summary_json_path=str(summary_json),
        candidates_df=candidates_df,
        telemetry_df=telemetry_df,
    )
    summary_json.write_text(
        json.dumps(result.to_summary_dict(), indent=2) + "\n", encoding="utf-8"
    )
    return result


# ---------------------------------------------------------------------------
# Step 7 Verification: Head-to-Head B1 vs B2 vs B3 Smoke Benchmark & Figure
# ---------------------------------------------------------------------------
def save_step7_smoke_figure(
    runs: dict[str, RLRunResult],
    eval_top50: dict[str, pd.DataFrame],
    dest_png: Path | None = None,
) -> Path:
    """Render a 3-panel comparison of B1, B2, and B3 RL dynamics and reward hacking."""
    out_path = (
        Path(dest_png)
        if dest_png is not None
        else RESULTS_DIR / "figures" / "step7_rl_b1_b2_b3_smoke.png"
    )
    work = ensure_ascii_dir("figures")
    staged_png = work / "step7_rl_b1_b2_b3_smoke.png"

    palette = {"B1": "#c14953", "B2": "#e09f3e", "B3": "#1d6f42"}
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4), dpi=160)

    # Panel A: Extrinsic Reward Progression Across RL Steps
    ax0 = axes[0]
    for arm, res in runs.items():
        tdf = res.telemetry_df
        rolling = tdf["extrinsic_score_mean"].rolling(window=3, min_periods=1).mean()
        ax0.plot(
            tdf["step"],
            rolling,
            linewidth=2.2,
            color=palette.get(arm, "#333333"),
            label=f"{arm} (gain {res.score_gain:+.3f})",
        )
    ax0.set_xlabel("REINVENT4 RL Step")
    ax0.set_ylabel("Batch Mean Objective Score (3-step rolling)")
    ax0.set_title("A. RL Optimization Trajectories")
    ax0.grid(True, alpha=0.3)
    ax0.legend(frameon=False)

    # Panel B: Epistemic Uncertainty sigma(x) of Top-50 Candidates (Evaluated by Full Ensemble)
    ax1 = axes[1]
    arms = list(eval_top50.keys())
    sigma_lists = [eval_top50[a]["pic50_std"].to_numpy() for a in arms]
    bp = ax1.boxplot(sigma_lists, tick_labels=arms, patch_artist=True, widths=0.5)
    for patch, a in zip(bp["boxes"], arms):
        patch.set_facecolor(palette.get(a, "#666666"))
        patch.set_alpha(0.75)
    ax1.set_ylabel("5-Fold Ensemble Epistemic Std sigma(x) [pIC50]")
    ax1.set_title("B. Top-50 Epistemic Uncertainty (OOD Risk)")
    ax1.grid(True, axis="y", alpha=0.3)

    # Panel C: Top-50 Multi-Objective Quality Profile (Unified B3 Reference Audit)
    ax2 = axes[2]
    metrics_labels = ["Unified B3\nScore", "QED\nMean", "SA <= 3.5\nFrac", "PAINS-Free\nFrac"]
    x = np.arange(len(metrics_labels))
    width = 0.25
    for idx, a in enumerate(arms):
        df50 = eval_top50[a]
        vals = [
            float(df50["score"].mean()),
            float(df50["qed"].mean()),
            float((df50["sa_score"] <= 3.5).mean()),
            float((~df50["pains"].astype(bool)).mean()),
        ]
        ax2.bar(
            x + (idx - 1) * width,
            vals,
            width=width,
            color=palette.get(a, "#666666"),
            label=a,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_labels)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Score / Fraction")
    ax2.set_title("C. Independent Audit of Top-50 Candidates")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(str(staged_png), bbox_inches="tight")
    plt.close(fig)
    return sync_from_ascii(staged_png, out_path)


def run_step7_smoke_verification(
    steps: int | None = None,
    seed: int | None = None,
    config: dict[str, Any] | None = None,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Execute head-to-head smoke runs for `B1`, `B2`, and `B3` and audit their Top-50 sets."""
    cfg = config if config is not None else load_config()
    rl_cfg = cfg["reinvent_rl"]
    n_steps = int(steps if steps is not None else rl_cfg.get("smoke_test_steps", 30))
    run_seed = int(seed if seed is not None else cfg["reproducibility"]["primary_seed"])
    scorer_dev = str(rl_cfg.get("scorer_device", "cpu"))

    # Load shared CPU surrogate components ONCE so we can pass mode-configured scorers
    # cleanly without reloading checkpoints from disk 4 times, while still keeping GPU
    # 100% dedicated to REINVENT4 during RL!
    ref_scorer_b3 = MultiObjectiveScorer.build(
        mode="B3", split_seed=run_seed, config=cfg, device=scorer_dev
    )

    runs: dict[str, RLRunResult] = {}
    eval_top50: dict[str, pd.DataFrame] = {}

    for arm in ("B1", "B2", "B3"):
        arm_scorer = MultiObjectiveScorer(
            config=cfg,
            mode=arm,
            potency=ref_scorer_b3.potency,
            docking_surrogate=ref_scorer_b3.docking_surrogate,
            admet=ref_scorer_b3.admet,
        )
        run_dir = RESULTS_DIR / "runs" / f"step7_smoke_{arm}_s{run_seed}"
        res = run_reinvent_rl(
            mode=arm,
            seed=run_seed,
            split_seed=run_seed,
            max_steps=n_steps,
            config=cfg,
            scorer=arm_scorer,
            output_dir=run_dir,
        )
        runs[arm] = res

        # Audit each arm's Top-50 generated molecules under the FULL unified B3 oracle
        # so B1's hidden epistemic sigma, docking score, ADMET, and PAINS liabilities
        # are measured on the exact same yardstick!
        top50_smiles = res.candidates_df.head(50)["smiles"].astype(str).tolist()
        audited = ref_scorer_b3.score(top50_smiles)
        audited["is_novel"] = res.candidates_df.head(50)["is_novel"].to_numpy()
        audited["max_train_tanimoto"] = (
            res.candidates_df.head(50)["max_train_tanimoto"].to_numpy()
        )
        eval_top50[arm] = audited

    fig_path = save_step7_smoke_figure(runs, eval_top50)

    audit_summary: dict[str, dict[str, Any]] = {}
    for arm, df50 in eval_top50.items():
        audit_summary[arm] = {
            "n_evaluated": len(df50),
            "unified_b3_score_mean": round(float(df50["score"].mean()), 4),
            "pic50_mean_avg": round(float(df50["pic50_mean"].mean()), 4),
            "pic50_epistemic_std_avg": round(float(df50["pic50_std"].mean()), 4),
            "pic50_lcb_avg": round(float(df50["pic50_lcb"].mean()), 4),
            "docking_pred_avg": round(float(df50["docking_pred"].mean()), 4),
            "docking_std_avg": round(float(df50["docking_std"].mean()), 4),
            "qed_avg": round(float(df50["qed"].mean()), 4),
            "sa_score_avg": round(float(df50["sa_score"].mean()), 4),
            "frac_sa_le_3_5": round(float((df50["sa_score"] <= 3.5).mean()), 4),
            "pains_count": int(df50["pains"].astype(bool).sum()),
            "pains_frac": round(float(df50["pains"].astype(bool).mean()), 4),
            "admet_safety_avg": round(float(df50["admet_safety"].mean()), 4),
            "novelty_frac_lt_0_40": round(float(df50["is_novel"].mean()), 4),
        }

    payload = {
        "phase": "Step 7 (Phase 3) - REINVENT4 Generative RL + Murcko Diversity + B1/B2/B3 Smoke Verification",
        "seed": run_seed,
        "steps_per_arm": n_steps,
        "batch_size": int(rl_cfg["batch_size"]),
        "sequential_gpu_enforced": bool(cfg["hardware"]["sequential_gpu_execution"]),
        "vram_ceiling_gb": float(cfg["hardware"]["vram_ceiling_gb"]),
        "peak_vram_gb_across_arms": round(max(r.peak_vram_gb for r in runs.values()), 4),
        "figure": str(fig_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if fig_path.is_relative_to(PROJECT_ROOT)
        else str(fig_path),
        "arms": {arm: r.to_summary_dict() for arm, r in runs.items()},
        "unified_top50_audit": audit_summary,
    }

    dest = (
        Path(output_json)
        if output_json is not None
        else RESULTS_DIR / "step7_rl_smoke_metrics.json"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    summary = run_step7_smoke_verification()
    print("=== Step 7: REINVENT4 RL Smoke Verification (B1 vs B2 vs B3) ===")
    print(
        f"Steps/arm: {summary['steps_per_arm']} | Batch: {summary['batch_size']} | "
        f"Peak VRAM: {summary['peak_vram_gb_across_arms']:.4f} GB (<= {summary['vram_ceiling_gb']} GB)"
    )
    for arm in ("B1", "B2", "B3"):
        r = summary["arms"][arm]
        aud = summary["unified_top50_audit"][arm]
        print(
            f"  [{arm}] valid={r['validity_rate']:.1%} uniq={r['n_unique_valid_molecules']} "
            f"scaf={r['n_unique_scaffolds']} own_gain={r['score_gain']:+.4f} | "
            f"Audit Top-50: B3_score={aud['unified_b3_score_mean']:.4f}, "
            f"sigma(pIC50)={aud['pic50_epistemic_std_avg']:.4f}, "
            f"QED={aud['qed_avg']:.3f}, PAINS={aud['pains_count']}/50, "
            f"Novel={aud['novelty_frac_lt_0_40']:.1%} | {r['wall_time_sec']:.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
