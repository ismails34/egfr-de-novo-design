#!/usr/bin/env python
"""Launch the Step 11 decision-support interface.

    uv run python scripts/run_ui.py            # http://localhost:8501
    uv run python scripts/run_ui.py --port 8600
    uv run python scripts/run_ui.py --lan      # reachable from the network

Why this wrapper exists rather than a bare `streamlit run`:

* **It binds to localhost.** Streamlit's own default listens on every
  interface, which puts unpublished screening results on the local network
  without the user asking for it. `--lan` opts back in deliberately.
* **It checks the artefacts first** and names the step that produces any that
  are missing, instead of letting the page open and fail inside a callback.
* **It puts the repository root on `PYTHONPATH`** so `src.*` imports resolve
  the same way they do under pytest.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APP = ROOT / "src" / "ui" / "app.py"

#: (path relative to the repo root, the step that writes it)
REQUIRED: tuple[tuple[str, str], ...] = (
    ("results/step9_validated_top10.csv", "Step 9"),
    ("results/step9_validation_all_poses.csv", "Step 9"),
    ("results/step9_validation_metrics.json", "Step 9"),
    ("data/structures/top10_validated_poses", "Step 9"),
    ("data/structures/AQ4_crystal_ref.sdf", "Step 2"),
    ("data/processed/egfr_ic50_curated.csv", "Step 4"),
)


def check_artifacts() -> list[str]:
    """Return a human-readable problem list; empty means ready to serve."""
    problems: list[str] = []
    for rel, step in REQUIRED:
        path = ROOT / rel
        if not path.exists():
            problems.append(f"  missing: {rel}  (produced by {step})")
    receptor = ROOT / "data/structures/1M17_receptor_clean.pdb"
    alt = ROOT / "data/structures/1M17_receptor_pH74.pdb"
    if not receptor.exists() and not alt.exists():
        problems.append("  missing: data/structures/1M17_receptor*.pdb  (produced by Step 2)")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument(
        "--lan",
        action="store_true",
        help="listen on all interfaces; without it the server is localhost-only",
    )
    parser.add_argument("--check-only", action="store_true", help="verify artefacts and exit")
    args = parser.parse_args()

    problems = check_artifacts()
    if problems:
        print("The interface cannot start; required evidence is missing:\n", file=sys.stderr)
        print("\n".join(problems), file=sys.stderr)
        return 2

    if args.check_only:
        print("All required artefacts are present.")
        return 0

    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{existing}" if existing else str(ROOT)

    cmd = [
        sys.executable, "-m", "streamlit", "run", str(APP),
        "--server.port", str(args.port),
        "--server.address", "0.0.0.0" if args.lan else "localhost",
        "--browser.gatherUsageStats", "false",
    ]
    if args.lan:
        print("Serving on every interface: these results will be reachable from the network.")
    return subprocess.call(cmd, env=env, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
