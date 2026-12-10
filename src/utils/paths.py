"""Unicode-safe & WSL2-compatible path utilities for C++ chemoinformatics tools.

Why this exists:
The Windows project directory (`C:\\Users\\<user>\\Desktop\\ilaç keşfi projesi`)
contains Turkish Unicode characters (`İ`, `ç`, `ş`) and spaces. Native C/C++
executables and bindings (RDKit C++ file readers/writers, Open Babel, AutoDock
Vina, GNINA) frequently fail when given non-ASCII or space-containing paths on
Windows. Always stage inputs/outputs through `ASCII_WORK_DIR` when calling C++
chemoinformatics file APIs or CLI binaries, then copy results back with Python's
Unicode-safe `shutil.copy2`.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
STRUCTURES_DIR: Path = DATA_DIR / "structures"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

_DEFAULT_ASCII_DIR = (
    "C:/Users/Public/egfr_de_novo_work"
    if os.name == "nt"
    else "/tmp/egfr_de_novo_work"
)
ASCII_WORK_DIR: Path = Path(os.environ.get("EGFR_ASCII_WORK_DIR", _DEFAULT_ASCII_DIR))


def is_pure_ascii_no_space(path: Path | str) -> bool:
    """Return True iff the string representation is pure printable ASCII without spaces."""
    s = str(path)
    return s.isascii() and (" " not in s)


def ensure_ascii_dir(subdir: str = "") -> Path:
    """Create and return a pure-ASCII, space-free working directory."""
    target = ASCII_WORK_DIR / subdir if subdir else ASCII_WORK_DIR
    if not is_pure_ascii_no_space(target):
        raise ValueError(
            f"ASCII working directory must not contain spaces or non-ASCII chars: {target}"
        )
    target.mkdir(parents=True, exist_ok=True)
    return target


def stage_to_ascii(src_path: Path, subdir: str = "staging", filename: str | None = None) -> Path:
    """Copy a file from the Unicode workspace into the safe ASCII working directory."""
    src = Path(src_path)
    if not src.exists():
        raise FileNotFoundError(f"Source file does not exist: {src}")
    safe_dir = ensure_ascii_dir(subdir)
    safe_name = filename if filename is not None else src.name
    if not is_pure_ascii_no_space(safe_name):
        raise ValueError(f"Staged filename must be pure ASCII without spaces: {safe_name}")
    dst = safe_dir / safe_name
    shutil.copy2(src, dst)
    return dst


def sync_from_ascii(ascii_src: Path, workspace_dst: Path) -> Path:
    """Copy an output file produced in the ASCII working directory back to the workspace."""
    src = Path(ascii_src)
    if not src.exists():
        raise FileNotFoundError(f"ASCII output file does not exist: {src}")
    dst = Path(workspace_dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def to_wsl_path(path: Path | str) -> str:
    """Convert a Windows drive path (e.g. `C:\\Users\\Public\\x`) to `/mnt/c/Users/Public/x`."""
    raw = str(path).replace("\\", "/")
    match = re.match(r"^([A-Za-z]):/(.*)$", raw)
    if match:
        drive = match.group(1).lower()
        rest = match.group(2)
        return f"/mnt/{drive}/{rest}"
    return raw


def ensure_ascii_rdkit_datadir() -> Path:
    """Mirror `rdkit/Data` into `ASCII_WORK_DIR/rdbase/Data` and repoint `RDConfig.RDDataDir`.

    Required before importing libraries such as `posebusters` whose import-time
    initialisation invokes RDKit C++ `BuildFeatureFactory` on `BaseFeatures.fdef`,
    which throws `OSError` when `.venv` resides under a Unicode Windows path.
    """
    import rdkit
    from rdkit import RDConfig

    current = Path(RDConfig.RDDataDir)
    if is_pure_ascii_no_space(current) and (current / "BaseFeatures.fdef").exists():
        os.environ.setdefault("RDBASE", str(current.parent))
        return current

    src_data = Path(rdkit.__file__).resolve().parent / "Data"
    if not src_data.exists():
        raise FileNotFoundError(f"RDKit Data directory not found at {src_data}")

    ascii_rdbase = ensure_ascii_dir("rdbase")
    ascii_data = ensure_ascii_dir("rdbase/Data")
    if not (ascii_data / "BaseFeatures.fdef").exists():
        shutil.copytree(src_data, ascii_data, dirs_exist_ok=True)

    os.environ["RDBASE"] = str(ascii_rdbase)
    RDConfig.RDDataDir = str(ascii_data)
    return ascii_data

