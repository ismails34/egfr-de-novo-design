"""The ablation matrix, enumerated from config rather than written out by hand.

One `Arm` is one experimental condition: an ablation variant (`B0`-`B4`), a seed,
and - for the LCB sensitivity sweep - a beta. Enumerating from
`configs/experiment.yaml` is what keeps Step 10 honest: adding an arm or a seed
is a YAML edit, and no number in this module can drift away from the config the
rest of the pipeline reads.

Two identities matter and they are deliberately different:

* `arm_id` is the directory and ledger name. It must be unique per condition.
* `comparison_key` is what a table groups by. `B3` at its default beta and the
  sweep point `beta = 1.0` are the SAME RUN, listed under both headings, because
  running them twice would spend oracle calls to re-measure a known quantity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.utils.config import load_config


@dataclass(frozen=True)
class Arm:
    """One cell of the ablation matrix."""

    ablation: str
    seed: int
    beta: float | None = None
    in_beta_sweep: bool = False

    @property
    def arm_id(self) -> str:
        if self.beta is None:
            return f"{self.ablation}_s{self.seed}"
        return f"{self.ablation}_s{self.seed}_b{self.beta:g}"

    @property
    def is_generative(self) -> bool:
        return self.ablation != "B0"

    @property
    def uses_active_learning(self) -> bool:
        return self.ablation == "B4"

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "ablation": self.ablation,
            "seed": self.seed,
            "beta": self.beta,
            "in_beta_sweep": self.in_beta_sweep,
        }


def _lcb_arms(config: dict[str, Any]) -> set[str]:
    """Ablation names whose reward actually consumes beta."""
    return {
        name for name, arm in config["ablations"].items() if bool(arm.get("use_lcb", False))
    }


def enumerate_arms(config: dict[str, Any] | None = None) -> list[Arm]:
    """Every arm Step 10 must run, deduplicated.

    The beta sweep is defined on `B3` - the arm that isolates the LCB penalty
    with a static docking surrogate, so a change in outcome is attributable to
    beta alone and not to active learning simultaneously moving the surrogate.
    `B4` is not swept: it would cost a full 1000-call campaign per beta per seed.
    """
    cfg = config if config is not None else load_config()
    seeds = [int(s) for s in cfg["reproducibility"]["seeds"]]
    default_beta = float(cfg["potency_surrogate"]["lcb_default_beta"])
    sweep = [float(b) for b in cfg["potency_surrogate"]["lcb_beta_sweep"]]
    lcb_arms = _lcb_arms(cfg)
    ablations = [a for a in ("B0", "B1", "B2", "B3", "B4") if a in cfg["ablations"]]

    arms: dict[str, Arm] = {}

    for ablation in ablations:
        for seed in seeds:
            # Only an LCB arm carries a beta; pinning one on B0/B1/B2 would
            # imply the reward reads it, and it does not.
            beta = default_beta if ablation in lcb_arms else None
            arm = Arm(
                ablation=ablation,
                seed=seed,
                beta=beta,
                in_beta_sweep=(ablation == "B3" and beta in sweep),
            )
            arms[arm.arm_id] = arm

    # Sweep points other than the default reuse the same B3 machinery. The
    # default point is already present above and is NOT duplicated here.
    for beta in sweep:
        for seed in seeds:
            arm = Arm(ablation="B3", seed=seed, beta=float(beta), in_beta_sweep=True)
            arms.setdefault(arm.arm_id, arm)

    return sorted(arms.values(), key=lambda a: (a.ablation, a.seed, a.beta or 0.0))


def beta_sweep_arms(config: dict[str, Any] | None = None) -> list[Arm]:
    """Just the arms that make up the beta sensitivity analysis."""
    return [a for a in enumerate_arms(config) if a.in_beta_sweep]


def matrix_arms(config: dict[str, Any] | None = None) -> list[Arm]:
    """The B0-B4 x seed matrix, with each LCB arm at its default beta only."""
    cfg = config if config is not None else load_config()
    default_beta = float(cfg["potency_surrogate"]["lcb_default_beta"])
    out = []
    for a in enumerate_arms(cfg):
        if a.beta is None or a.beta == default_beta:
            out.append(a)
    return out
