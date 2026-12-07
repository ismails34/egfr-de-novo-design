"""Step 6/8: resumable 3D docking campaigns under a single global oracle budget.

The headline engineering claim of this project is that the whole campaign costs
exactly **N = 1000** real 3D docking calls (400 initial + 3 rounds x 200). That
claim is only credible if the count is kept in one auditable place rather than
re-derived per step, so every real engine invocation - Step 6's initial pool and
Step 8's three active-learning rounds alike - is appended to a single JSONL
ledger and the budget is enforced against that file.

Resumability is not a convenience here. On the Vina fallback 400 molecules take
roughly an hour, and on GNINA with CNN rescoring rather longer; a dropped WSL
session or a closed laptop mid-run must not cost oracle calls or force a restart.
Every molecule is flushed to disk the moment it finishes, and a re-run skips
whatever the ledger already contains.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from src.utils.config import load_config
from src.utils.paths import PROCESSED_DATA_DIR, RESULTS_DIR

__all__ = [
    "OracleLedger",
    "CampaignResult",
    "select_initial_pool",
    "run_docking_campaign",
    "load_campaign_frame",
]

LEDGER_PATH: Path = PROCESSED_DATA_DIR / "docking_oracle_calls.jsonl"

# A docking call that never reached the engine (RDKit could not embed a 3D
# conformer, Meeko could not write a PDBQT) consumed no oracle compute, so it
# must not be billed against N = 1000. `dock_smiles` marks exactly these with a
# `ligand_prep_error:` prefix.
_PRE_ENGINE_ERROR_PREFIX = "ligand_prep_error:"


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------
@dataclass
class OracleLedger:
    """Append-only record of every real 3D docking call made by the project."""

    path: Path = LEDGER_PATH
    records: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path | None = None) -> "OracleLedger":
        target = Path(path) if path is not None else LEDGER_PATH
        records: list[dict[str, Any]] = []
        if target.exists():
            with target.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        return cls(path=target, records=records)

    # -- accounting ---------------------------------------------------------
    @property
    def n_billed(self) -> int:
        """Calls that actually invoked the docking engine."""
        return sum(1 for r in self.records if r.get("counts_against_budget", False))

    def n_billed_for(self, campaign: str) -> int:
        return sum(
            1
            for r in self.records
            if r.get("campaign") == campaign and r.get("counts_against_budget", False)
        )

    def remaining_budget(self, config: dict[str, Any] | None = None) -> int:
        cfg = config if config is not None else load_config()
        return int(cfg["docking"]["total_oracle_budget"]) - self.n_billed

    def done_keys(self, campaign: str | None = None) -> set[str]:
        """Molecule keys already attempted (billed or not) - never dock twice."""
        return {
            str(r["mol_id"])
            for r in self.records
            if campaign is None or r.get("campaign") == campaign
        }

    # -- writing ------------------------------------------------------------
    def canonical_smiles_seen(self, campaign: str | None = None) -> set[str]:
        """Canonical SMILES of every molecule an oracle call has been paid for.

        Step 8 mints a fresh `mol_id` for each round, so `done_keys()` cannot
        stop the same molecule being billed twice; structural identity can.
        Failed records carry an empty `canonical_smiles`, so the submitted
        SMILES is canonicalized as a fallback - a molecule whose docking crashed
        was still charged, and paying for it again would inflate the budget.
        """
        from rdkit import Chem

        seen: set[str] = set()
        for rec in self.records:
            if campaign is not None and str(rec.get("campaign")) != campaign:
                continue
            canon = str(rec.get("canonical_smiles") or "")
            if not canon:
                mol = Chem.MolFromSmiles(str(rec.get("smiles") or ""))
                if mol is None:
                    continue
                canon = Chem.MolToSmiles(mol)
            seen.add(canon)
        return seen

    def append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
        self.records.append(record)

    def to_frame(self, campaign: str | None = None) -> pd.DataFrame:
        rows = [
            r for r in self.records if campaign is None or r.get("campaign") == campaign
        ]
        return pd.DataFrame(rows)

    def summary(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg = config if config is not None else load_config()
        by_campaign: dict[str, int] = {}
        for r in self.records:
            if r.get("counts_against_budget", False):
                by_campaign[str(r.get("campaign", "?"))] = (
                    by_campaign.get(str(r.get("campaign", "?")), 0) + 1
                )
        return {
            "ledger_path": str(self.path),
            "total_budget": int(cfg["docking"]["total_oracle_budget"]),
            "billed_calls": self.n_billed,
            "remaining": self.remaining_budget(cfg),
            "records_total": len(self.records),
            "unbilled_prep_failures": len(self.records) - self.n_billed,
            "billed_by_campaign": dict(sorted(by_campaign.items())),
        }


# ---------------------------------------------------------------------------
# Initial pool selection
# ---------------------------------------------------------------------------
def select_initial_pool(
    n: int | None = None,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Pick a scaffold-diverse, potency-stratified pool for the first docking round.

    Two requirements pull against each other and both are met here:

    *Scaffold diversity.* Step 4 found that 558 of 9035 molecules share
    erlotinib's 4-anilinoquinazoline scaffold. Sampling the training split at
    random would hand roughly a quarter of the initial pool to a handful of
    congeneric series, and the docking surrogate would learn those series
    instead of the pocket. Selection is therefore round-robin across scaffolds -
    every scaffold contributes its first representative before any scaffold
    contributes a second.

    *Dynamic range.* A surrogate trained only on potent molecules sees almost no
    variance in its target and cannot rank anything. Within each scaffold the
    representatives are spread across that scaffold's pIC50 range rather than
    taken from the top, so the pool spans strong and weak binders.
    """
    from src.data.scaffold_split import load_split

    cfg = config if config is not None else load_config()
    pool_cfg = cfg["multi_objective_scoring"]["initial_pool"]
    dock_cfg = cfg["docking"]

    n_target = int(n if n is not None else dock_cfg["initial_pool_size"])
    split_seed = int(pool_cfg["source_split_seed"])
    split_name = str(pool_cfg["source_split"])
    max_per_scaffold = int(pool_cfg["max_per_scaffold"])
    min_pic50 = float(pool_cfg["min_potency_pic50"])

    df = load_split(split_seed)[split_name].copy()
    df = df[df["pic50"] >= min_pic50].reset_index(drop=True)
    df["scaffold"] = df["scaffold"].fillna("").astype(str)

    # Deterministic scaffold order: seeded shuffle, never dict insertion order.
    rng = np.random.default_rng(split_seed)
    groups: dict[str, list[int]] = {}
    for idx, scf in enumerate(df["scaffold"]):
        groups.setdefault(scf if scf else f"__acyclic_{idx}", []).append(idx)
    scaffold_keys = list(groups.keys())
    rng.shuffle(scaffold_keys)

    # Within a scaffold, spread picks over its potency range, then ROTATE that
    # list by the scaffold's position in the shuffled order.
    #
    # The rotation is not cosmetic. There are ~2600 training scaffolds but only
    # 400 slots, so the round-robin below never gets past its first pass: every
    # scaffold contributes exactly one molecule. Without the rotation that one
    # molecule would always be `positions[0]`, the *weakest* member of its
    # series, and the entire initial pool would be systematically biased toward
    # poor binders - precisely the wrong training distribution for a surrogate
    # whose job is to rank the potent region the RL will push into. Rotating by
    # scaffold index makes the first pass cycle weakest / median / strongest
    # across scaffolds, which is reproducible and balanced by construction.
    ranked: dict[str, list[int]] = {}
    for j, key in enumerate(scaffold_keys):
        members = sorted(groups[key], key=lambda i: float(df.at[i, "pic50"]))
        k = min(max_per_scaffold, len(members))
        if k == 1:
            picks = [members[-1]]  # a lone representative should be the real one
        else:
            positions = list(
                dict.fromkeys(int(round(p)) for p in np.linspace(0, len(members) - 1, num=k))
            )
            shift = j % len(positions)
            positions = positions[shift:] + positions[:shift]
            picks = [members[p] for p in positions]
        ranked[key] = picks

    chosen: list[int] = []
    for round_idx in range(max_per_scaffold):
        for key in scaffold_keys:
            if len(chosen) >= n_target:
                break
            if round_idx < len(ranked[key]):
                chosen.append(ranked[key][round_idx])
        if len(chosen) >= n_target:
            break

    pool = df.iloc[chosen[:n_target]].copy().reset_index(drop=True)
    pool["mol_id"] = [
        f"pool_{i:04d}_{str(mid)}" for i, mid in enumerate(pool["molecule_chembl_id"])
    ]
    return pool


# ---------------------------------------------------------------------------
# Campaign execution
# ---------------------------------------------------------------------------
@dataclass
class CampaignResult:
    """Outcome of one resumable docking campaign."""

    campaign: str
    frame: pd.DataFrame
    n_requested: int
    n_reused: int
    n_newly_docked: int
    n_billed: int
    n_failed: int
    runtime_sec: float
    ledger_summary: dict[str, Any]


def _result_to_record(
    result: Any,
    campaign: str,
    mol_id: str,
    smiles: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    err = result.error or ""
    billed = not err.startswith(_PRE_ENGINE_ERROR_PREFIX)
    record: dict[str, Any] = {
        "campaign": campaign,
        "mol_id": mol_id,
        "smiles": smiles,
        "canonical_smiles": result.canonical_smiles,
        "engine": result.engine_used,
        "engine_version": result.engine_version,
        "seed": result.seed,
        "success": bool(result.success),
        "error": result.error,
        "counts_against_budget": billed,
        "best_vina_affinity_kcal": result.best_vina_affinity_kcal,
        "best_hinge_affinity_kcal": result.best_hinge_affinity_kcal,
        "best_cnn_score": result.best_cnn_score,
        "best_cnn_affinity": result.best_cnn_affinity,
        "any_hinge_hbond": bool(result.any_hinge_hbond),
        "n_poses": int(result.n_poses),
        "output_sdf": result.output_sdf,
        "runtime_sec": float(result.runtime_sec),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if extra:
        record.update(extra)
    return record


def run_docking_campaign(
    items: Sequence[tuple[str, str]],
    campaign: str,
    seed: int | None = None,
    config: dict[str, Any] | None = None,
    max_calls: int | None = None,
    ledger_path: Path | None = None,
    output_dir: Path | None = None,
    extras: dict[str, dict[str, Any]] | None = None,
    progress_every: int = 10,
    verbose: bool = True,
) -> CampaignResult:
    """Dock `(mol_id, smiles)` pairs, resuming from the ledger and respecting the budget.

    Safe to interrupt at any point: each molecule is flushed before the next one
    starts, so re-invoking with the same arguments continues where it stopped and
    never re-spends an oracle call.
    """
    from src.docking.gnina_runner import dock_smiles

    cfg = config if config is not None else load_config()
    run_seed = int(seed if seed is not None else cfg["reproducibility"]["primary_seed"])
    ledger = OracleLedger.load(ledger_path)

    already = ledger.done_keys()
    pending = [(mid, smi) for mid, smi in items if mid not in already]
    n_reused = len(items) - len(pending)

    remaining = ledger.remaining_budget(cfg)
    cap = remaining if max_calls is None else min(int(max_calls), remaining)
    if cap < len(pending):
        if cap <= 0:
            raise RuntimeError(
                f"Oracle budget exhausted: {ledger.n_billed} of "
                f"{cfg['docking']['total_oracle_budget']} calls already spent. "
                "Refusing to dock further; the N=1000 claim depends on this."
            )
        raise RuntimeError(
            f"Campaign '{campaign}' needs {len(pending)} new docking calls but only "
            f"{cap} remain in the budget ({ledger.n_billed}/"
            f"{cfg['docking']['total_oracle_budget']} spent). Reduce the request or "
            "raise `docking.total_oracle_budget` deliberately."
        )

    if verbose:
        print(
            f"[{campaign}] istenen={len(items)} zaten_var={n_reused} "
            f"yeni={len(pending)} kalan_butce={remaining}"
        )

    t0 = time.perf_counter()
    n_failed = 0
    n_billed_new = 0
    for i, (mol_id, smi) in enumerate(pending, start=1):
        out_sdf = (Path(output_dir) / f"{mol_id}_poses.sdf") if output_dir else None
        try:
            result = dock_smiles(
                smiles=smi, mol_id=mol_id, seed=run_seed, config=cfg, output_sdf=out_sdf
            )
        except Exception as exc:  # noqa: BLE001
            # An engine crash is still a consumed call; record it so a resume does
            # not quietly retry the same molecule forever.
            record = {
                "campaign": campaign,
                "mol_id": mol_id,
                "smiles": smi,
                "canonical_smiles": "",
                "engine": str(cfg["docking"]["primary_engine"]),
                "seed": run_seed,
                "success": False,
                "error": f"runner_exception: {exc}",
                "counts_against_budget": True,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            ledger.append(record)
            n_failed += 1
            n_billed_new += 1
            continue

        record = _result_to_record(
            result, campaign, mol_id, smi, (extras or {}).get(mol_id)
        )
        ledger.append(record)
        if record["counts_against_budget"]:
            n_billed_new += 1
        if not record["success"]:
            n_failed += 1

        if verbose and progress_every and i % progress_every == 0:
            elapsed = time.perf_counter() - t0
            rate = elapsed / i
            eta = rate * (len(pending) - i)
            print(
                f"  {i}/{len(pending)}  "
                f"{elapsed/60:.1f} dk gecti, ~{eta/60:.1f} dk kaldi  "
                f"(basarisiz={n_failed})"
            )

    runtime = time.perf_counter() - t0
    frame = ledger.to_frame(campaign)
    return CampaignResult(
        campaign=campaign,
        frame=frame,
        n_requested=len(items),
        n_reused=n_reused,
        n_newly_docked=len(pending),
        n_billed=n_billed_new,
        n_failed=n_failed,
        runtime_sec=round(runtime, 2),
        ledger_summary=ledger.summary(cfg),
    )


def load_campaign_frame(
    campaign: str | None = None,
    ledger_path: Path | None = None,
    successful_only: bool = True,
) -> pd.DataFrame:
    """Read docked results back out of the ledger, for surrogate training."""
    frame = OracleLedger.load(ledger_path).to_frame(campaign)
    if frame.empty:
        return frame
    if successful_only:
        frame = frame[frame["success"].astype(bool)].reset_index(drop=True)
    return frame


def docking_score_column(frame: pd.DataFrame, config: dict[str, Any] | None = None) -> tuple[pd.Series, str]:
    """Return the engine-appropriate docking score, oriented so HIGHER IS BETTER.

    This single function is the only place the two engines' sign conventions are
    reconciled. GNINA's `CNNaffinity` is a pK-like quantity where larger is
    better; Vina's affinity is kcal/mol where *more negative* is better. Mixing
    them silently - or forgetting the negation - would invert the entire reward.
    """
    cfg = config if config is not None else load_config()
    if frame.empty:
        return pd.Series(dtype=float), "none"

    # Refuse a ledger that mixes engines. GNINA's CNNaffinity and Vina's
    # affinity are not interconvertible - they do not share a scale, a unit or
    # even a direction - so a surrogate trained across both would be fitting two
    # different functions at once, and the N=1000 budget would no longer describe
    # one oracle. This must fail loudly; averaged together the numbers still look
    # entirely reasonable.
    if "engine" in frame.columns:
        engines = sorted({str(e) for e in frame["engine"].dropna().unique()})
        if len(engines) > 1:
            raise ValueError(
                f"Docking ledger mixes engines {engines}. CNNaffinity (pK-like, higher "
                "is better) and Vina affinity (kcal/mol, lower is better) cannot be "
                "pooled. Re-dock one campaign with a single engine, or filter the "
                "ledger before training."
            )

    cnn = frame.get("best_cnn_affinity")
    if cnn is not None and cnn.notna().any():
        usable = float(cnn.notna().mean())
        if usable < 1.0:
            raise ValueError(
                f"Only {usable:.1%} of successful GNINA results carry a CNNaffinity. "
                "Dropping the rest would silently shrink the training set; "
                "investigate the failed rescoring runs instead."
            )
        return cnn.astype(float), "gnina_cnn_affinity"

    affinity = frame["best_vina_affinity_kcal"].astype(float)
    return -affinity, "neg_vina_affinity_kcal"
