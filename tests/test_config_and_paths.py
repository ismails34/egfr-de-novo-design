"""Unit tests for ASCII path staging and central configuration."""

from __future__ import annotations

from pathlib import Path

from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.paths import (
    ASCII_WORK_DIR,
    PROJECT_ROOT,
    ensure_ascii_dir,
    is_pure_ascii_no_space,
    stage_to_ascii,
    sync_from_ascii,
    to_wsl_path,
)


def test_ascii_work_dir_is_safe() -> None:
    assert is_pure_ascii_no_space(ASCII_WORK_DIR)
    work = ensure_ascii_dir("unit_test")
    assert work.exists()
    assert is_pure_ascii_no_space(work)


def test_stage_and_sync_roundtrip(tmp_path: Path) -> None:
    src_file = tmp_path / "sample.smi"
    src_file.write_text("COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC AQ4\n", encoding="utf-8")

    staged = stage_to_ascii(src_file, subdir="unit_test", filename="erlotinib.smi")
    assert is_pure_ascii_no_space(staged)
    assert staged.read_text(encoding="utf-8").startswith("COCCOc1")

    restored = sync_from_ascii(staged, tmp_path / "restored_türkçe_klasör" / "erlotinib.smi")
    assert restored.exists()
    assert restored.read_text(encoding="utf-8") == src_file.read_text(encoding="utf-8")


def test_to_wsl_path() -> None:
    assert to_wsl_path("C:\\Users\\Public\\egfr_de_novo_work\\1M17.pdb") == (
        "/mnt/c/Users/Public/egfr_de_novo_work/1M17.pdb"
    )
    assert PROJECT_ROOT.exists()
    assert DEFAULT_CONFIG_PATH.exists()


def test_load_config_constants() -> None:
    cfg = load_config()
    assert cfg["target"]["pdb_id"] == "1M17"
    assert cfg["target"]["reference_ligand_code"] == "AQ4"
    assert cfg["docking"]["total_oracle_budget"] == 1000
    assert cfg["reproducibility"]["seeds"] == [42, 1337, 2026]

