# Uncertainty-penalised de novo design of EGFR inhibitors

A complete generative drug-discovery pipeline for the EGFR kinase ATP site
(PDB `1M17`), built and validated end to end on a single 8 GB laptop GPU.

The project asks one question: **when a generative model is rewarded by a
learned potency predictor, how do you stop it from inventing molecules that
only the predictor likes?** The answer tested here is an uncertainty penalty —
reward the lower confidence bound `μ(x) − β·σ(x)` of a deep ensemble rather
than its mean — and the evidence is a 24-arm ablation matrix in which every
arm's Top-100 molecules were really docked, not just scored.

**Headline result.** Reward hacking falls monotonically as the penalty
strengthens: **34.1% → 24.3% → 23.0% → 7.3%** for `β ∈ {0, 0.5, 1, 2}`. At
`β = 2` it is **0.0%** under the stricter best-pose criterion, and the penalty
costs no binding affinity — GNINA CNNaffinity *rises* 6.45 → 7.00 and the
Met769 hinge hydrogen-bond rate more than doubles, 19% → 48%. The cost appears
in novelty: 99% → 73%.

All 29 checks of the independent reproducibility audit pass
([`results/step12_reproducibility_audit.md`](results/step12_reproducibility_audit.md)).

---

## Contents

- [What is in here](#what-is-in-here)
- [Install](#install)
- [Quick start](#quick-start)
- [The pipeline, step by step](#the-pipeline-step-by-step)
- [Results](#results)
- [Reproducing the audit](#reproducing-the-audit)
- [Hardware notes](#hardware-notes)
- [Known limitations](#known-limitations)
- [Repository layout](#repository-layout)

---

## What is in here

Three contributions, each with its own evidence:

1. **An uncertainty-penalised reward.** A five-member Chemprop v2 D-MPNN deep
   ensemble predicts pIC50 with a calibrated epistemic σ. The RL reward uses
   `μ − β·σ`. The ablation matrix measures what β buys and what it costs.

2. **Active learning under a hard oracle budget.** 3D docking is the expensive
   signal, so a docking surrogate is trained on it and refreshed over three
   rounds. The budget is fixed at **exactly 1,000 real GNINA calls per run**
   (400 initial + 3 × 200) and enforced by a ledger that refuses to pay twice
   for the same molecule.

3. **Physical and biological validation, not just scores.** Every proposed
   pose passes through PoseBusters (22 physical checks) and ProLIF (does it
   actually form the Met769 hinge hydrogen bond?), with crystal Erlotinib as
   the reference anchor and a Morgan-Tanimoto novelty gate at 0.40.

Plus an interactive 3D decision-support interface for inspecting the leads,
and an independent audit that recomputes every published number from source.

---

## Install

Requires **Python 3.12** and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

GPU docking additionally needs **WSL2 + CUDA** with GNINA 1.3.2; see
[`scripts/setup_wsl_gnina.sh`](scripts/setup_wsl_gnina.sh). Without it the
pipeline falls back to AutoDock Vina 1.2.7 on CPU, which is what the sealed
redocking validation used.

Everything is configured from one file, [`configs/experiment.yaml`](configs/experiment.yaml).
No seed, threshold, target residue or budget is hardcoded in Python.

---

## Quick start

The results are already in `results/`, so the fastest way in is to look at
them rather than regenerate them.

**Inspect the validated leads in 3D:**

```bash
uv run python scripts/run_ui.py
```

Opens on <http://localhost:8501>. Crystal Erlotinib and one of the ten
validated de novo leads, side by side in the 1M17 pocket, with the hinge
hydrogen bond measured from the structure and a multi-objective radar card.
Pass `--lan` to serve on the network; it is localhost-only by default.

**Re-run the independent audit:**

```bash
uv run python -m src.audit.reproducibility
```

Exits non-zero if any published number fails to reproduce.

**Run the test suite:**

```bash
uv run pytest
```

---

## The pipeline, step by step

Each step writes its metrics to `results/stepN_*.json` and is independently
runnable. They are listed in dependency order.

| # | Phase | Entry point | Produces |
| :-- | :--- | :--- | :--- |
| 2 | Target preparation | `python -m src.data.pdb_prep` | Cleaned `1M17` receptor, AQ4 crystal ligand, docking box |
| 3 | Docking validation | `python -m src.docking.gnina_runner` | Erlotinib redocking RMSD vs the crystal pose |
| 4 | Dataset | `python -m src.data.chembl_egfr` then `python -m src.data.scaffold_split` | 9,035 curated molecules, Bemis-Murcko 80/10/10 splits |
| 4 | Screening baseline | `python -m src.data.b0_baseline` | `B0` virtual-screening reference |
| 5 | Potency ensemble | `python -m src.models.potency_ensemble` | 5-member D-MPNN ensemble + calibrated σ + LCB oracle |
| 6 | Scoring & surrogate | `python -m src.scoring.step6` | Multi-objective scorer, initial 400-molecule docking pool, docking surrogate |
| 7 | Generative RL | `python -m src.rl.reinvent_driver` | REINVENT4 agent with Murcko diversity memory |
| 8 | Active learning | `python -m src.active_learning.al_loop` | 3 rounds × 200 real docks; budget closed at 1,000 |
| 9 | Validation | `python -m src.validation.pose_and_interactions` | PoseBusters + ProLIF + novelty; Top-10 leads |
| 10 | Ablation matrix | `python -m src.ablation.runner` | 24 arms: `B0–B4` × 3 seeds + β sweep × 3 seeds |
| 11 | Decision interface | `python scripts/run_ui.py` | Streamlit + py3Dmol 3D review tool |
| 12 | Audit | `python -m src.audit.reproducibility` | 29 independent reproducibility checks |

Prefix each with `uv run`. The ablation matrix in step 10 takes roughly
11 hours of recorded compute and is resumable — it skips arms that already
have results.

### The ablation arms

| Arm | What it adds |
| :--- | :--- |
| `B0` | Virtual screening of the real ChEMBL library (no generation) |
| `B1` | Naive RL against the potency model alone |
| `B2` | `B1` + multi-objective scoring (QED, SA, ADMET, PAINS) |
| `B3` | `B2` + the LCB uncertainty penalty, swept over `β ∈ {0, 0.5, 1, 2}` |
| `B4` | `B3` + active-learning docking surrogate (the full system) |

---

## Results

### Ablation ladder

Top-100 per arm, really docked. Mean ± sample standard deviation over seeds
`{42, 1337, 2026}`.

| Arm | CNNaffinity | 3D-embeddable | PoseBusters | Met769 H-bond | Novelty | Reward hacking |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `B0` virtual screen | **7.637 ± 0.121** | 1.000 | **1.000** | **0.880** | 0.000 | **0.043** |
| `B1` naive RL | 5.499 ± 0.469 | 0.637 ± 0.347 | 0.573 | 0.243 | **1.000** | 0.657 |
| `B2` + multi-objective | 6.452 ± 0.193 | 0.997 | 0.973 | 0.193 | 0.987 | 0.341 |
| `B3` + LCB (β=1) | 6.517 ± 0.350 | 1.000 | 0.967 | 0.247 | 0.970 | 0.230 |
| `B4` + active learning | 6.356 ± 0.784 | 1.000 | 0.827 | 0.550 | 1.000 | 0.790 |

Each rung does something specific. Multi-objective scoring fixes the
"molecule that cannot exist in 3D" problem (0.637 → 0.997 embeddable) and
halves reward hacking. The LCB penalty halves it again.

### β sensitivity — the central claim

| β | Reward hacking | Best-pose | Predicted pIC50 | CNNaffinity | Met769 | Novelty |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0.0 | 0.341 ± 0.077 | 0.040 | 9.187 | 6.452 | 0.193 | 0.987 |
| 0.5 | 0.243 ± 0.045 | 0.013 | 9.631 | 6.478 | 0.160 | 0.983 |
| 1.0 | 0.230 ± 0.125 | 0.023 | 9.632 | 6.517 | 0.247 | 0.970 |
| 2.0 | **0.073 ± 0.040** | **0.000** | **8.223** | **6.995** | **0.480** | 0.730 ± 0.225 |

The sharpest evidence is in the prediction itself. At every β below 2 the
ensemble calls **100%** of its own Top-100 above pIC50 8. At β = 2 that drops
to 63% and the mean prediction returns to **8.22** — inside the band where
real measured EGFR actives sit (`B0` reads 9.01). The penalty pulls the
generator out of the region where the ensemble is confidently wrong. For
contrast, naive RL on seed 42 reports a mean predicted pIC50 of **11.62**,
a value no real EGFR inhibitor reaches.

**Recommended configuration: `B3` with `β = 2`.**

### A negative result, reported as found

`B4`, the full system, does **not** beat `B3` on reward-hacking resistance —
0.790 ± 0.217 against 0.230 — and the gap survives the best-pose criterion
(0.563), so it is not an artefact of pose ranking. The mechanism is that `B4`
selects with a *docking surrogate that carries no uncertainty penalty*. The
LCB guards only the potency ensemble; adding a second exploitable model to the
loop reopens the hole the first one closed.

That is the paper's own thesis arriving by negative example: the penalty is
needed on **every** surrogate in the loop, not just the first one.

### Validated leads

Of 600 de novo molecules docked in the `B4` campaign, **351** pass every gate
(PoseBusters, Met769 hinge bond, novelty < 0.40), and **68** of those are also
physics-consistent (Vina ≤ −6.5 kcal/mol). Ten chemotype-diverse leads are
exported with 3D poses in `data/structures/top10_validated_poses/`.

All ten hold the hinge, pass 22/22 PoseBusters checks, and are structurally
unrelated to both the training library (max Tanimoto 0.18–0.21) and Erlotinib
itself (0.08–0.11).

### Supporting validation

| Claim | Value |
| :--- | :--- |
| Erlotinib redocking RMSD (3 seeds) | 1.491 Å mean, all < 2.0 Å threshold |
| Potency ensemble test RMSE | 0.7914 ± 0.0395 (R² 0.631, Spearman 0.798) |
| Ensemble σ by domain | in-domain 0.168 < far-scaffold 0.301 < non-kinase OOD 0.598 |
| Docking surrogate test RMSE | 0.438 (Spearman 0.782) |
| Peak VRAM | 0.107 GB |

The σ ordering matters: σ is the quantity the penalty acts on, so it has to
grow where the ensemble knows less, or the penalty would be noise.

---

## Reproducing the audit

The audit's value is that it does **not** trust the pipeline's own code. Each
check recomputes a published number from the source artefact using independent
logic:

- scaffolds re-derived from SMILES with RDKit, not read from the split file
- novelty rebuilt as Morgan fingerprints and Tanimoto against all 9,035 library molecules
- redocking RMSD recomputed from the pose SDFs with a symmetry-aware metric
- the oracle budget recounted from raw ledger lines
- arm aggregates re-reduced from per-arm records, bypassing the reporting module
- the saved ensemble weights reloaded and re-scored on the test fold

```bash
uv run python -m src.audit.leakage_impact      # bounds the scaffold-overlap effect
uv run python -m src.audit.reproducibility     # 29 checks; non-zero exit on failure
```

Output: [`results/step12_reproducibility_audit.md`](results/step12_reproducibility_audit.md)
and [`results/step12_statistical_summary.csv`](results/step12_statistical_summary.csv).

---

## Hardware notes

Developed on an RTX 4060 Laptop GPU (8 GB VRAM) with 16 GB system RAM. Three
rules keep it inside that envelope, and the code enforces them:

- **Heavy models run sequentially.** Chemprop, REINVENT4 and GNINA never share
  the GPU. Each stage calls `del model; gc.collect(); torch.cuda.empty_cache()`
  before the next one loads.
- **Peak VRAM stays ≤ 3.5 GB.** Measured peak across the pipeline: 0.107 GB for
  the potency ensemble.
- **ASCII path bridge.** The project directory contains Turkish characters and
  spaces (`C:\Users\VİCTUS\Desktop\ilaç keşfi projesi`), which breaks C/C++
  chemistry tools. Anything handed to Vina, GNINA, Open Babel or RDKit's file
  readers goes through `src/utils/paths.py` (`stage_to_ascii`,
  `sync_from_ascii`, `to_wsl_path`). The UI avoids the problem differently, by
  parsing structures from memory so no path reaches a C++ reader at all.

---

## Known limitations

Stated plainly, because they bound what the results mean.

1. **Docking is not affinity.** GNINA CNNaffinity and Vina kcal/mol are
   scoring functions, not measurements. The Met769 hinge bond is *necessary*
   evidence of plausible binding, not *sufficient* — `B4` seed 42 holds the
   hinge in 97% of poses while scoring only −5.94 kcal/mol in Vina.

2. **The two engines disagree, measurably.** GNINA CNNaffinity correlates with
   nitrile count (r = +0.604) while Vina correlates with buried back-pocket
   contacts (r = −0.398). Optimising hard against one drifts from the other.
   This is why both are reported everywhere.

3. **Mild stereochemical chemotype overlap in the split.** Step 4 defined
   Bemis-Murcko scaffolds with stereochemistry retained, and the split is
   leak-free under that definition. Under the conventional
   stereochemistry-agnostic definition, 7.2–13.9% of each test fold shares a
   flattened scaffold with a training molecule. Measured effect on the reported
   test RMSE: **+0.015 on average, +0.020 at worst** — well inside the 0.0395
   seed-to-seed spread. Quantified in `results/step12_leakage_impact.json`.

4. **No wet-lab validation.** Every result is computational. The leads are
   hypotheses for synthesis and assay, nothing more.

5. **One target, one crystal structure.** Results are for EGFR / `1M17` and do
   not transfer without re-validation.

6. **`B4` replicates are asymmetric.** Seed 42 reuses the sealed Step 8 ledger
   (1,000 calls, zero new); seeds 1337 and 2026 ran fresh active learning,
   billing 960 and 913 after provenance-tracked reuse.

---

## Repository layout

```
configs/experiment.yaml     single source of every constant
src/
  data/        ChEMBL curation, scaffold split, PDB preparation, B0 baseline
  docking/     receptor prep, GNINA/Vina runner, oracle ledger
  models/      Chemprop v2 potency ensemble, docking surrogate
  scoring/     multi-objective desirability scorer, ADMET
  rl/          REINVENT4 driver with Murcko diversity memory
  active_learning/  the 3-round B4 bridge
  validation/  PoseBusters, ProLIF, novelty and chemotype analysis
  ablation/    the 24-arm matrix runner, tables and figure
  ui/          Streamlit + py3Dmol decision-support interface
  audit/       independent reproducibility audit
  utils/       config loading, ASCII path bridge
scripts/       environment setup, UI launcher
tests/         196+ tests
results/       metrics, tables and figures for every step
data/          structures, curated dataset, oracle ledgers
PROGRESS.md    per-step development log
```

`data/processed/docking_oracle_calls.jsonl` is the canonical oracle ledger:
1,001 records, 1,000 billed, sealed. It is the budget's audit trail and is
never appended to outside the campaign that owns it.

---

## Development

Built by two AI agents working in alternating steps under the protocol in
[`CLAUDE.md`](CLAUDE.md) / [`AGENTS.md`](AGENTS.md), with per-step handoffs
logged in [`PROGRESS.md`](PROGRESS.md).
