"""Step 11 - interactive 3D decision-support interface (Phase 6B).

The package is deliberately split so that everything except the Streamlit
layout itself is importable and testable without a running server:

    data_access  - read-only loaders for the Step 3/9/10 artefacts
    pocket_view  - py3Dmol scene construction (receptor, ligands, H-bonds)
    radar        - multi-objective desirability card data
    app          - the Streamlit page that assembles the three

Nothing in this package writes to `data/` or `results/`. The interface is a
reader of the sealed evidence, not a producer of new evidence.
"""

from __future__ import annotations

__all__ = ["data_access", "pocket_view", "radar"]
