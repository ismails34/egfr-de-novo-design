# Step 12 — Independent reproducibility audit

**29 of 29 checks pass.** 25 recompute a published number from its source artefact; the remainder check that artefacts agree with one another.

| Check | Phase | Published | Recomputed | Status |
| :--- | :--- | :--- | :--- | :--- |
| `dataset_size` | Step 4 | 9035 | 9035 | **ok (consistency)** |
| `no_duplicate_molecules` | Step 4 | 9035 | 9035 | **PASS** |
| `scaffold_split_is_leak_free_under_its_own_definition` | Step 4 | no scaffold spans two splits, for any seed | 0 spanning scaffolds (worst of 3 seeds) | **PASS** |
| `stereochemical_chemotype_overlap_is_bounded` | Step 4 | removing the overlap shifts test RMSE by < 0.05 | max shift 0.0201 | **PASS** |
| `split_ratios_match_config` | Step 4 | {'train': 0.8, 'val': 0.1, 'test': 0.1} | {'train': 0.8, 'test': 0.1, 'val': 0.1} | **PASS** |
| `potency_values_are_physically_plausible` | Step 4 | 4 <= pIC50 <= 12 | [4.00, 11.00] | **PASS** |
| `canonical_budget_equals_config` | Steps 6/8 | 1000 = 400 + 3x200 | 1000 | **PASS** |
| `no_molecule_was_billed_twice` | Steps 6/8 | every billed mol_id unique | 0 duplicated | **PASS** |
| `every_arm_stayed_inside_its_own_budget` | Step 10 | each arm <= 1000 | max 1000 | **PASS** |
| `redocking_rmsd_seed_42` | Step 3 | 1.345 | 1.345 | **PASS** |
| `redocking_rmsd_seed_1337` | Step 3 | 1.714 | 1.714 | **PASS** |
| `redocking_rmsd_seed_2026` | Step 3 | 1.415 | 1.415 | **PASS** |
| `redocking_passes_threshold` | Step 3 | all seeds < 2.0 A | mean 1.491 A, max 1.714 A | **PASS** |
| `novelty_recomputed_from_smiles` | Step 9 | [0.2, 0.1957, 0.211, 0.1957, 0.2056, 0.1975, 0.21, 0.19... | largest deviation 0.0000 | **PASS** |
| `all_top10_clear_the_novelty_gate` | Step 9 | 10 of 10 below Tanimoto 0.4 | 10 of 10 | **PASS** |
| `erlotinib_similarity_recomputed` | Step 9 | [0.093, 0.1, 0.0978, 0.1124, 0.098, 0.1053, 0.0787, 0.1... | largest deviation 0.0000 | **PASS** |
| `posebusters_totals_match_their_own_checks` | Step 9 | [22, 22, 22, 22, 22, 22, 22, 22, 22, 22] | 0 mismatches | **PASS** |
| `scaffolds_recomputed_from_smiles` | Step 9 | recorded Murcko scaffolds | 0 differ | **PASS** |
| `hinge_distance_remeasured_from_structures` | Step 9 | [2.013, 2.385, 2.087, 2.221, 2.116, 1.929, 2.179, 2.291... | largest deviation 0.0004 A, 10/10 verdicts match | **PASS** |
| `potency_metrics_reproduce_from_saved_weights` | Step 5 | [0.7379, 0.8043, 0.832] | largest RMSE deviation 0.00004, largest R2 deviation 0.... | **PASS** |
| `ensemble_beats_its_average_single_member` | Step 5 | ensemble 0.7914 < single 0.8282 | gain 0.0368 | **ok (consistency)** |
| `uncertainty_grows_with_distance_from_training_data` | Step 5 | in-domain < far-scaffold < non-kinase OOD | 0.1676 < 0.3009 < 0.5978 | **ok (consistency)** |
| `matrix_is_complete` | Step 10 | 5 arms x 3 seeds + beta sweep | 24 arms | **ok (consistency)** |
| `ablation_means_re_reduce_from_the_arm_records` | Step 10 | published Reward hacking means | largest deviation 0.0003 | **PASS** |
| `beta_zero_reproduces_the_no_lcb_arm` | Step 10 | B3(beta=0) identical to B2 on the same seed | 45/45 numeric metrics identical | **PASS** |
| `lcb_collapses_onto_the_mean_when_beta_is_zero` | Step 10 | mu - 0*sigma == mu for every beta=0 arm | 3/3 arms satisfy it | **PASS** |
| `lcb_penalises_whenever_beta_is_positive` | Step 10 | LCB strictly below the mean for every beta>0 arm | 12/12 arms satisfy it | **PASS** |
| `reward_hacking_falls_monotonically_with_beta` | Step 10 | monotonic decrease | 0.341 -> 0.243 -> 0.230 -> 0.073 | **PASS** |
| `strongest_penalty_pulls_predictions_back_into_the_measured_band` | Step 10 | beta=2 mean prediction below the measured 99th percenti... | 8.223 | **PASS** |

## How each number was recomputed

- **`dataset_size`** — row count of the curated CSV
- **`no_duplicate_molecules`** — unique canonical SMILES vs row count
- **`scaffold_split_is_leak_free_under_its_own_definition`** — scaffolds re-derived from SMILES with Step 4's definition (MolToSmiles(GetScaffoldForMol(mol)), stereochemistry retained), then intersected across splits for every seed
- **`stereochemical_chemotype_overlap_is_bounded`** — scaffolds re-derived with stereochemistry removed; the saved ensembles re-scored on the test fold with and without the overlapping molecules (src/audit/leakage_impact.py) (tolerance 0.05)
  - flattening collapses 3307 scaffold identities to 3201; spanning scaffolds per seed {'split_seed42': 25, 'split_seed1337': 39, 'split_seed2026': 37}; 7.2-13.9% of each test fold affected
- **`split_ratios_match_config`** — split proportions recounted from the split file against configs/experiment.yaml (tolerance 0.02)
  - largest deviation 0.0001
- **`potency_values_are_physically_plausible`** — range of the curated pIC50 column
- **`canonical_budget_equals_config`** — raw JSONL lines recounted; budget recomputed from configs/experiment.yaml
- **`no_molecule_was_billed_twice`** — Counter over billed mol_ids in the raw ledger
- **`every_arm_stayed_inside_its_own_budget`** — billed lines recounted in each of 24 per-arm ledgers
- **`redocking_rmsd_seed_42`** — RMSD recomputed from the pose SDF against the crystal with RDKit CalcRMS (symmetry-aware) (tolerance 0.35)
- **`redocking_rmsd_seed_1337`** — RMSD recomputed from the pose SDF against the crystal with RDKit CalcRMS (symmetry-aware) (tolerance 0.35)
- **`redocking_rmsd_seed_2026`** — RMSD recomputed from the pose SDF against the crystal with RDKit CalcRMS (symmetry-aware) (tolerance 0.35)
- **`redocking_passes_threshold`** — independently recomputed per-seed RMSD compared to the configured threshold
- **`novelty_recomputed_from_smiles`** — Morgan r=2/2048b fingerprints rebuilt from SMILES, BulkTanimoto against all 9035 library molecules (tolerance 0.01)
- **`all_top10_clear_the_novelty_gate`** — novelty gate re-applied to the independently recomputed similarities
- **`erlotinib_similarity_recomputed`** — Tanimoto to the reference SMILES in configs/experiment.yaml, recomputed (tolerance 0.01)
- **`posebusters_totals_match_their_own_checks`** — recounted the 22 per-check boolean columns per lead
- **`scaffolds_recomputed_from_smiles`** — MurckoScaffoldSmiles re-derived from each lead's SMILES
- **`hinge_distance_remeasured_from_structures`** — MET769 backbone amide located in the receptor PDB; nearest ligand acceptor re-measured per pose (tolerance 0.01)
- **`potency_metrics_reproduce_from_saved_weights`** — the five saved ensemble members per seed were reloaded and re-scored on the test fold, independently of the Step 5 training path (tolerance 0.001)
  - seed 42: RMSE 0.7379 vs 0.7379; seed 1337: RMSE 0.8043 vs 0.8043; seed 2026: RMSE 0.8320 vs 0.8320
- **`ensemble_beats_its_average_single_member`** — published ensemble vs mean single-member test RMSE; re-scored ensemble mean is 0.7914
- **`uncertainty_grows_with_distance_from_training_data`** — ordering of the published mean sigma across the three domain bins
  - sigma is the quantity the LCB reward penalises, so it has to be larger where the ensemble knows less, or the penalty is noise
- **`matrix_is_complete`** — arm records counted in the metrics JSON
- **`ablation_means_re_reduce_from_the_arm_records`** — per-arm values re-averaged directly from the metrics JSON, bypassing report.py (tolerance 0.0011)
  - B0: table 0.043 vs recomputed 0.043; B1: table 0.657 vs recomputed 0.657; B2: table 0.341 vs recomputed 0.341; B3: table 0.230 vs recomputed 0.230; B4: table 0.790 vs recomputed 0.790
- **`beta_zero_reproduces_the_no_lcb_arm`** — field-by-field comparison of two independently executed arms, timing fields excluded; beta=0 makes mu-0*sigma = mu, so the reward is B2's
- **`lcb_collapses_onto_the_mean_when_beta_is_zero`** — recorded LCB compared against the recorded mean prediction for each beta=0 arm (tolerance 1e-06)
- **`lcb_penalises_whenever_beta_is_positive`** — recorded LCB compared against the recorded mean prediction for each beta>0 arm
- **`reward_hacking_falls_monotonically_with_beta`** — beta-sorted reward-hacking means read from the sensitivity table and tested for monotonicity
- **`strongest_penalty_pulls_predictions_back_into_the_measured_band`** — 99th percentile recomputed from the curated ChEMBL measurements and compared to the arm's mean prediction
  - beta=0: 9.19; beta=0.5: 9.63; beta=1: 9.63; beta=2: 8.22

## Statistical summary (mean ± sample std across seeds)

| arm           |   n_seeds | GNINA CNNaffinity   | Vina (kcal/mol)   | 3D-embeddable   | PoseBusters (of Top-K)   | MET769 H-bond (of Top-K)   | Novelty       | Reward hacking   | Reward hacking (best pose)   | Predicted pIC50   | QED           | SA score      |
|:--------------|----------:|:--------------------|:------------------|:----------------|:-------------------------|:---------------------------|:--------------|:-----------------|:-----------------------------|:------------------|:--------------|:--------------|
| B0            |         3 | 7.637 ± 0.121       | -8.121 ± 0.103    | 1.000 ± 0.000   | 1.000 ± 0.000            | 0.880 ± 0.010              | 0.000 ± 0.000 | 0.043 ± 0.015    | 0.000 ± 0.000                | 9.012 ± 0.093     | 0.573 ± 0.023 | 2.819 ± 0.078 |
| B1            |         3 | 5.499 ± 0.469       | -6.028 ± 0.708    | 0.637 ± 0.347   | 0.573 ± 0.380            | 0.243 ± 0.363              | 1.000 ± 0.000 | 0.657 ± 0.164    | 0.373 ± 0.334                | 10.148 ± 1.285    | 0.519 ± 0.173 | 5.142 ± 1.273 |
| B2            |         3 | 6.452 ± 0.193       | -6.851 ± 0.251    | 0.997 ± 0.006   | 0.973 ± 0.015            | 0.193 ± 0.162              | 0.987 ± 0.023 | 0.341 ± 0.077    | 0.040 ± 0.035                | 9.187 ± 0.271     | 0.718 ± 0.063 | 3.240 ± 0.391 |
| B3 (beta=0)   |         3 | 6.452 ± 0.193       | -6.851 ± 0.251    | 0.997 ± 0.006   | 0.973 ± 0.015            | 0.193 ± 0.162              | 0.987 ± 0.023 | 0.341 ± 0.077    | 0.040 ± 0.035                | 9.187 ± 0.271     | 0.718 ± 0.063 | 3.240 ± 0.391 |
| B3 (beta=0.5) |         3 | 6.478 ± 0.088       | -7.150 ± 0.145    | 1.000 ± 0.000   | 0.987 ± 0.006            | 0.160 ± 0.010              | 0.983 ± 0.015 | 0.243 ± 0.045    | 0.013 ± 0.023                | 9.631 ± 0.774     | 0.706 ± 0.014 | 3.096 ± 0.339 |
| B3 (beta=1)   |         3 | 6.517 ± 0.350       | -7.049 ± 0.350    | 1.000 ± 0.000   | 0.967 ± 0.042            | 0.247 ± 0.175              | 0.970 ± 0.052 | 0.230 ± 0.125    | 0.023 ± 0.021                | 9.632 ± 0.659     | 0.768 ± 0.037 | 3.443 ± 0.164 |
| B3 (beta=2)   |         3 | 6.995 ± 0.215       | -7.507 ± 0.140    | 1.000 ± 0.000   | 0.990 ± 0.010            | 0.480 ± 0.070              | 0.730 ± 0.225 | 0.073 ± 0.040    | 0.000 ± 0.000                | 8.223 ± 0.274     | 0.733 ± 0.051 | 2.685 ± 0.259 |
| B4            |         3 | 6.356 ± 0.784       | -5.916 ± 0.403    | 1.000 ± 0.000   | 0.827 ± 0.150            | 0.550 ± 0.415              | 1.000 ± 0.000 | 0.790 ± 0.217    | 0.563 ± 0.341                | 9.677 ± 0.172     | 0.723 ± 0.017 | 3.492 ± 0.169 |
