"""Bootstrap and environment verification for AstraZeneca `REINVENT4`.

Why REINVENT4 lives under `ASCII_WORK_DIR`
------------------------------------------
1. `REINVENT4` uses PEP 420 namespace packages (`reinvent` + `reinvent_plugins`)
   and pins an older exact `torch` version in its `pyproject.toml`, whereas our
   workspace runs `torch 2.11+cu128` + `chemprop 2.3.1`. Sparse-checking out its
   pure-Python source tree into `ASCII_WORK_DIR/third_party/REINVENT4` and
   putting it on `sys.path` lets us run the official AstraZeneca `Reinvent` RNN,
   `IdenticalMurckoScaffold` diversity filter, `Inception` replay buffer, and
   `DAP` loss in-process on CUDA without dependency conflicts or repo bloat.
2. Placing both the source checkout and Zenodo's `reinvent_pubchem.prior`
   (`23,528,840` bytes) under `ASCII_WORK_DIR` guarantees pure-ASCII paths on
   Turkish Windows hosts (`CLAUDE.md` Rule 2.2).
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from src.utils.config import load_config
from src.utils.paths import ensure_ascii_dir

REINVENT4_GIT_URL = "https://github.com/MolecularAI/REINVENT4.git"
ZENODO_RECORD_API = "https://zenodo.org/api/records/{record_id}"


@dataclass(frozen=True)
class ReinventEnvironment:
    """Resolved paths for the local REINVENT4 checkout and pretrained prior."""

    repo_dir: Path
    prior_path: Path
    prior_bytes: int


def _ensure_reinvent_repo() -> Path:
    tp_dir = ensure_ascii_dir("third_party")
    repo_dir = tp_dir / "REINVENT4"
    pkg_init = repo_dir / "reinvent" / "__init__.py"
    plugins_dir = repo_dir / "reinvent_plugins"

    if not (pkg_init.exists() and plugins_dir.exists()):
        if repo_dir.exists():
            lock = repo_dir / ".git" / "index.lock"
            if lock.exists():
                lock.unlink()
        else:
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    "--sparse",
                    REINVENT4_GIT_URL,
                    str(repo_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=180,
            )
        subprocess.run(
            ["git", "-C", str(repo_dir), "sparse-checkout", "init", "--no-cone"],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(repo_dir),
                "sparse-checkout",
                "set",
                "/reinvent/",
                "/reinvent_plugins/",
                "/pyproject.toml",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )

    repo_str = str(repo_dir)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return repo_dir


def _ensure_prior_file(
    prior_filename: str,
    record_id: str,
    expected_bytes: int,
) -> Path:
    priors_dir = ensure_ascii_dir("priors")
    prior_path = priors_dir / prior_filename
    if prior_path.exists() and prior_path.stat().st_size == expected_bytes:
        return prior_path

    meta = requests.get(ZENODO_RECORD_API.format(record_id=record_id), timeout=60)
    meta.raise_for_status()
    files = meta.json().get("files", [])
    match = next((f for f in files if f.get("key") == prior_filename), None)
    if match is None:
        raise RuntimeError(
            f"Prior '{prior_filename}' not found in Zenodo record {record_id}"
        )
    content_url = match["links"]["self"]

    tmp_path = priors_dir / f"{prior_filename}.part"
    with requests.get(content_url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    fh.write(chunk)

    actual = tmp_path.stat().st_size
    if expected_bytes > 0 and actual != expected_bytes:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded prior byte-size mismatch: got {actual}, expected {expected_bytes}"
        )
    tmp_path.replace(prior_path)
    return prior_path


def ensure_reinvent4_ready(config: dict[str, Any] | None = None) -> ReinventEnvironment:
    """Verify REINVENT4 Python modules and pretrained prior file are ready."""
    cfg = config if config is not None else load_config()
    rl_cfg = cfg["reinvent_rl"]

    repo_dir = _ensure_reinvent_repo()
    prior_path = _ensure_prior_file(
        prior_filename=str(rl_cfg.get("prior_filename", "reinvent_pubchem.prior")),
        record_id=str(rl_cfg.get("prior_zenodo_record_id", "15641296")),
        expected_bytes=int(rl_cfg.get("prior_expected_bytes", 23528840)),
    )
    return ReinventEnvironment(
        repo_dir=repo_dir,
        prior_path=prior_path,
        prior_bytes=prior_path.stat().st_size,
    )
