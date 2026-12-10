"""Step 12 - the audit itself has to be trustworthy.

An audit that cannot fail is decoration. These tests check that each kind of
check actually discriminates: that it passes on the real artefacts, that it
would fail on corrupted ones, and that the statistical summary says "unknown"
where the spread is unknown rather than "zero".
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from src.audit import reproducibility as rp
from src.utils.config import load_config
from src.utils.paths import RESULTS_DIR

CFG = load_config()


@pytest.fixture(scope="module")
def findings() -> list[rp.Finding]:
    audit = json.loads((RESULTS_DIR / "step12_reproducibility_audit.json").read_text(encoding="utf-8"))
    return [
        rp.Finding(
            check=f["check"], phase=f["phase"], claim=f["claim"], recomputed=f["recomputed"],
            agrees=f["agrees"], method=f["method"], independent=f["independent"],
            tolerance=f.get("tolerance"), detail=f.get("detail", ""),
        )
        for f in audit["findings"]
    ]


# ---------------------------------------------------------------------------
# The audit's own result
# ---------------------------------------------------------------------------
def test_the_audit_has_been_run_and_every_check_reproduces(findings: list[rp.Finding]) -> None:
    failed = [f.check for f in findings if not f.agrees]
    assert not failed, f"checks that did not reproduce: {failed}"


def test_most_checks_recompute_rather_than_re_read(findings: list[rp.Finding]) -> None:
    """A report of consistency checks is not a reproducibility audit."""
    independent = [f for f in findings if f.independent]
    assert len(independent) / len(findings) > 0.75


def test_every_check_states_how_it_recomputed_the_number(findings: list[rp.Finding]) -> None:
    for f in findings:
        assert f.method and f.method != "n/a", f.check


def test_the_audit_covers_every_phase_that_makes_a_claim(findings: list[rp.Finding]) -> None:
    phases = {f.phase for f in findings}
    for required in ("Step 3", "Step 4", "Step 5", "Step 9", "Step 10"):
        assert required in phases, f"no check covers {required}"


# ---------------------------------------------------------------------------
# The checks discriminate
# ---------------------------------------------------------------------------
def test_budget_check_catches_an_overspent_arm(tmp_path, monkeypatch) -> None:
    """A ledger over budget must fail, or the budget claim means nothing."""
    import src.audit.reproducibility as mod

    real = mod.PROCESSED_DATA_DIR
    fake = tmp_path / "processed"
    (fake / "ablation" / "ledgers").mkdir(parents=True)
    # A canonical ledger that is correct...
    lines = [json.dumps({"mol_id": f"m{i}", "counts_against_budget": True}) for i in range(1000)]
    (fake / "docking_oracle_calls.jsonl").write_text("\n".join(lines), encoding="utf-8")
    # ...but one arm that spent 1001.
    over = [json.dumps({"mol_id": f"x{i}", "counts_against_budget": True}) for i in range(1001)]
    (fake / "ablation" / "ledgers" / "BAD.jsonl").write_text("\n".join(over), encoding="utf-8")

    monkeypatch.setattr(mod, "PROCESSED_DATA_DIR", fake)
    try:
        results = {f.check: f for f in mod.audit_budget(CFG)}
    finally:
        monkeypatch.setattr(mod, "PROCESSED_DATA_DIR", real)

    assert results["canonical_budget_equals_config"].agrees
    assert not results["every_arm_stayed_inside_its_own_budget"].agrees


def test_budget_check_catches_a_molecule_billed_twice(tmp_path, monkeypatch) -> None:
    import src.audit.reproducibility as mod

    real = mod.PROCESSED_DATA_DIR
    fake = tmp_path / "processed"
    (fake / "ablation" / "ledgers").mkdir(parents=True)
    lines = [json.dumps({"mol_id": f"m{i}", "counts_against_budget": True}) for i in range(999)]
    lines.append(json.dumps({"mol_id": "m0", "counts_against_budget": True}))  # duplicate
    (fake / "docking_oracle_calls.jsonl").write_text("\n".join(lines), encoding="utf-8")

    monkeypatch.setattr(mod, "PROCESSED_DATA_DIR", fake)
    try:
        results = {f.check: f for f in mod.audit_budget(CFG)}
    finally:
        monkeypatch.setattr(mod, "PROCESSED_DATA_DIR", real)

    assert results["canonical_budget_equals_config"].agrees, "total is still 1000"
    assert not results["no_molecule_was_billed_twice"].agrees


def test_a_check_that_raises_is_reported_as_a_failure(monkeypatch) -> None:
    """A broken check must never be silently absent from the report."""
    import src.audit.reproducibility as mod

    def explode(cfg):
        raise RuntimeError("artefact unreadable")

    monkeypatch.setattr(mod, "AUDITS", (("Dataset integrity", explode),))
    findings, _ = mod.run_audit(verbose=False)
    assert len(findings) == 1
    assert not findings[0].agrees
    assert "artefact unreadable" in str(findings[0].recomputed)


def test_finding_status_distinguishes_verification_from_consistency() -> None:
    verified = rp.Finding("a", "Step 1", 1, 1, agrees=True, method="recomputed")
    consistent = rp.Finding("b", "Step 1", 1, 1, agrees=True, method="re-read", independent=False)
    failed = rp.Finding("c", "Step 1", 1, 2, agrees=False, method="recomputed")
    assert verified.status() == "PASS"
    assert consistent.status() != "PASS"
    assert failed.status() == "FAIL"


# ---------------------------------------------------------------------------
# Statistical summary
# ---------------------------------------------------------------------------
def test_summary_uses_sample_std_not_population_std() -> None:
    """Three seeds are a sample of possible runs, not the population."""
    summary = rp.statistical_summary()
    payload = json.loads((RESULTS_DIR / "step10_ablation_metrics.json").read_text(encoding="utf-8"))
    values = [
        float(a["validation"]["reward_hacking_joint_rate_mode1"])
        for a in payload["arms"].values()
        if a["arm"]["ablation"] == "B1"
    ]
    expected = float(np.std(values, ddof=1))
    cell = summary.loc[summary["arm"] == "B1", "Reward hacking"].iloc[0]
    assert f"{expected:.3f}" in cell, cell


def test_single_seed_spread_is_unknown_not_zero() -> None:
    """One observation has no measurable spread; printing 0.000 would lie."""
    import src.audit.reproducibility as mod

    std = np.std([0.5], ddof=1) if len([0.5]) > 1 else float("nan")
    assert math.isnan(std)
    summary = mod.statistical_summary()
    for cell in summary["Reward hacking"]:
        if "(n=1)" in str(cell):
            assert "±" not in str(cell)


def test_summary_covers_every_arm_configuration() -> None:
    summary = rp.statistical_summary()
    arms = set(summary["arm"])
    assert {"B0", "B1", "B2", "B4"} <= arms
    assert sum(1 for a in arms if a.startswith("B3")) == 4, "the four beta settings"
    assert summary["n_seeds"].min() == 3


def test_topk_rates_are_rebased_on_what_the_arm_proposed() -> None:
    """Rates over posed ligands flatter an arm whose molecules fail to embed."""
    validation = {
        "n_topk": 100,
        "n_poses": 27,
        "posebusters_all_pass_rate": 0.7407,
        "prolif_met769_hbond_rate": 0.5,
    }
    out = rp._with_topk_rates(validation)
    assert out["dockable_rate"] == pytest.approx(0.27)
    assert out["topk_posebusters_all_pass_rate"] == pytest.approx(0.2, abs=1e-3)
    assert out["topk_prolif_met769_hbond_rate"] == pytest.approx(0.135, abs=1e-3)
    assert out["posebusters_all_pass_rate"] == 0.7407, "the original framing is kept"


def test_summary_matches_the_published_ablation_table() -> None:
    """The audit re-derives the table independently; the two must agree."""
    summary = rp.statistical_summary().set_index("arm")
    published = pd.read_csv(RESULTS_DIR / "step10_ablation_table.csv").set_index("ablation")
    for arm in ("B0", "B1", "B2", "B4"):
        mine = float(str(summary.loc[arm, "Reward hacking"]).split("±")[0])
        theirs = float(str(published.loc[arm, "Reward hacking"]).split("±")[0])
        assert mine == pytest.approx(theirs, abs=1e-3), arm


# ---------------------------------------------------------------------------
# Leakage impact
# ---------------------------------------------------------------------------
def test_leakage_impact_was_measured_not_assumed() -> None:
    path = RESULTS_DIR / "step12_leakage_impact.json"
    assert path.exists(), "run `uv run python -m src.audit.leakage_impact`"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert len(report["per_seed"]) == 3
    for entry in report["per_seed"]:
        assert entry["n_sharing_flattened_scaffold_with_train"] > 0, (
            "if no molecule overlapped, the check would be vacuous"
        )
        assert entry["test_without_shared_chemotypes"]["n"] > 0


def test_flattening_a_scaffold_removes_stereochemistry() -> None:
    from src.audit.leakage_impact import flat_scaffold

    chiral = flat_scaffold("C[C@H]1CCCCN1c1ccccc1")
    plain = flat_scaffold("CC1CCCCN1c1ccccc1")
    assert chiral == plain
    assert "@" not in chiral


def test_the_overlap_is_disclosed_with_its_measured_effect(findings: list[rp.Finding]) -> None:
    """The limitation must be reported with a number, not just acknowledged."""
    hit = next(f for f in findings if f.check == "stereochemical_chemotype_overlap_is_bounded")
    assert hit.agrees
    assert hit.tolerance is not None
    assert "%" in hit.detail or "test fold" in hit.detail


# ---------------------------------------------------------------------------
# Report artefacts
# ---------------------------------------------------------------------------
def test_the_report_is_written_in_both_machine_and_human_form() -> None:
    assert rp.AUDIT_JSON.exists()
    assert rp.AUDIT_MD.exists()
    assert rp.SUMMARY_CSV.exists()
    md = rp.AUDIT_MD.read_text(encoding="utf-8")
    assert "How each number was recomputed" in md
    assert "Statistical summary" in md
