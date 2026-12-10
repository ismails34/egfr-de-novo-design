"""Step 12 - independent reproducibility audit.

The audit's value depends entirely on its independence. Re-running the
pipeline and confirming it agrees with itself proves only that the code is
deterministic, which the ablation matrix already showed. So every check here
recomputes a published number from the *source* artefact using logic that
does not call the function that produced it:

* scaffolds are re-derived from SMILES with RDKit, not read from the split file
* novelty is recomputed as Morgan/Tanimoto against the training set from scratch
* redocking RMSD is recomputed from the pose SDFs with a symmetry-aware metric
* arm aggregates are re-reduced from the per-arm records, not from the tables
* the oracle budget is recounted from the raw ledger lines

A check that cannot be made independent is marked as such rather than
quietly presented as verification.
"""

from __future__ import annotations

__all__ = ["reproducibility"]
