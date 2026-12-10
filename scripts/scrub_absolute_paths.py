"""Rewrite absolute machine paths in tracked data files to repo-relative paths.

Two reasons, not one:

1. Privacy. The absolute paths embed the Windows account name, so publishing the
   repository would publish that name along with it.
2. Portability. `src/ablation/runner.py` reads `output_sdf` back out of the
   ledgers and calls `Path(sdf).exists()`. An absolute path from one machine can
   never resolve on another, so that branch silently skips every pose. A
   repo-relative path resolves whenever the pipeline is run from the repo root,
   which is how every documented command runs it.

Only the path-valued fields are touched. Every other field is compared
byte-for-byte before and after, and the run aborts if any of them differs, so a
scientific value can never change here. Pass --check to report without writing.

    uv run python scripts/scrub_absolute_paths.py --check
    uv run python scripts/scrub_absolute_paths.py --apply
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Fields known to hold a filesystem path. Anything else is left alone.
PATH_FIELDS = frozenset(
    {
        "output_sdf",
        "reused_from",
        "ledger_path",
        "output_dir",
        "candidates_csv_path",
        "telemetry_csv_path",
        "agent_checkpoint_path",
        "diversity_memory_path",
        "summary_json_path",
        "receptor_pdbqt",
        "receptor_path",
        "ligand_path",
        "sdf_path",
        "pose_sdf",
    }
)

# The ASCII staging bridge lives outside the repo on purpose (see
# src/utils/paths.py); those paths carry no account name and stay as they are.
ASCII_WORK = re.compile(r"^[A-Za-z]:[\\/]Users[\\/]Public[\\/]", re.IGNORECASE)

ROOT_PREFIX = re.compile(
    r"^[A-Za-z]:[\\/](?:.*?[\\/])??" + re.escape(ROOT.name) + r"[\\/]",
    re.IGNORECASE,
)


def relativise(value: str) -> str | None:
    """Return the repo-relative form of an absolute path, or None to keep it."""
    if not isinstance(value, str) or len(value) < 4 or value[1] != ":":
        return None
    if ASCII_WORK.match(value):
        return None
    m = ROOT_PREFIX.match(value)
    if not m:
        return None
    rest = value[m.end() :]
    return rest.replace("\\", "/")


def walk(node: object, path_field: bool = False) -> tuple[object, int]:
    """Rewrite path-valued strings in a nested structure; count the changes."""
    n = 0
    if isinstance(node, dict):
        out: dict[str, object] = {}
        for k, v in node.items():
            sub, c = walk(v, path_field=(k in PATH_FIELDS))
            out[k] = sub
            n += c
        return out, n
    if isinstance(node, list):
        items = []
        for v in node:
            sub, c = walk(v, path_field=path_field)
            items.append(sub)
            n += c
        return items, n
    if path_field and isinstance(node, str):
        rel = relativise(node)
        if rel is not None:
            return rel, 1
    return node, n


def strip_paths(node: object) -> object:
    """Drop every path-valued field, so the rest can be compared exactly."""
    if isinstance(node, dict):
        return {k: strip_paths(v) for k, v in node.items() if k not in PATH_FIELDS}
    if isinstance(node, list):
        return [strip_paths(v) for v in node]
    return node


def process_jsonl(p: Path, apply: bool) -> int:
    lines = p.read_text(encoding="utf-8").splitlines()
    out, total = [], 0
    for i, line in enumerate(lines, 1):
        if not line.strip():
            out.append(line)
            continue
        before = json.loads(line)
        after, n = walk(before)
        if strip_paths(before) != strip_paths(after):
            raise SystemExit(f"ABORT {p}:{i}: a non-path field would change")
        total += n
        out.append(json.dumps(after, ensure_ascii=False, separators=(",", ":")))
    if apply and total:
        p.write_text("\n".join(out) + "\n", encoding="utf-8")
    return total


def process_json(p: Path, apply: bool) -> int:
    before = json.loads(p.read_text(encoding="utf-8"))
    after, n = walk(before)
    if strip_paths(before) != strip_paths(after):
        raise SystemExit(f"ABORT {p}: a non-path field would change")
    if apply and n:
        p.write_text(
            json.dumps(after, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="report only")
    g.add_argument("--apply", action="store_true", help="rewrite in place")
    ap.add_argument(
        "--skip-sealed",
        action="store_true",
        help="leave data/processed/docking_oracle_calls.jsonl untouched",
    )
    args = ap.parse_args()

    sealed = ROOT / "data" / "processed" / "docking_oracle_calls.jsonl"
    targets: list[Path] = []
    for pat in ("data/**/*.jsonl", "data/**/*.json", "results/**/*.json"):
        targets.extend(sorted(ROOT.glob(pat)))

    grand, touched = 0, 0
    for p in targets:
        if args.skip_sealed and p == sealed:
            continue
        try:
            n = (
                process_jsonl(p, args.apply)
                if p.suffix == ".jsonl"
                else process_json(p, args.apply)
            )
        except json.JSONDecodeError:
            print(f"  skip (not JSON): {p.relative_to(ROOT)}")
            continue
        if n:
            touched += 1
            grand += n
            mark = "sealed " if p == sealed else ""
            print(f"  {mark}{p.relative_to(ROOT).as_posix():<62} {n:>5} yol")

    verb = "yazildi" if args.apply else "bulundu"
    print(f"\n{touched} dosyada {grand} mutlak yol {verb}.")
    if args.skip_sealed:
        print("Muhurlu defter atlandi: icindeki yollar oldugu gibi kaldi.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
