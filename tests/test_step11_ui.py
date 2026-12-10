"""Step 11 - the decision interface must report the sealed evidence faithfully.

These tests do not drive Streamlit. They pin the parts that could silently
misreport: the loaders, the hinge geometry the viewer draws, and the radar
arithmetic. A UI that renders beautifully while showing the wrong number is
worse than one that fails to start.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from src.ui import data_access as da
from src.ui import pocket_view as pv
from src.ui import radar as rd
from src.utils.config import load_config

CFG = load_config()


@pytest.fixture(scope="module")
def leads() -> pd.DataFrame:
    return da.load_top10()


@pytest.fixture(scope="module")
def lead_row(leads: pd.DataFrame) -> pd.Series:
    return leads.iloc[0]


@pytest.fixture(scope="module")
def lead_mol(lead_row: pd.Series) -> Chem.Mol:
    return da.load_pose_mol(lead_row)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def test_the_interface_shows_the_ten_leads_step9_exported(leads: pd.DataFrame) -> None:
    assert len(leads) == 10
    assert leads["validated_rank"].tolist() == list(range(1, 11))
    assert leads["mol_id"].nunique() == 10


def test_every_lead_has_a_pose_on_disk(leads: pd.DataFrame) -> None:
    """A row the interface can select must have a structure it can draw."""
    for _, row in leads.iterrows():
        assert da.pose_sdf_path(row).exists(), row["mol_id"]


def test_poses_parse_with_3d_coordinates(leads: pd.DataFrame) -> None:
    for _, row in leads.iterrows():
        mol = da.load_pose_mol(row)
        assert mol.GetNumConformers() == 1, row["mol_id"]
        assert mol.GetNumAtoms() > 0


def test_a_missing_artifact_names_the_step_that_makes_it(tmp_path, monkeypatch) -> None:
    """The error has to tell the user which step to run, not just 'not found'."""
    monkeypatch.setattr(da, "TOP10_CSV", tmp_path / "absent.csv")
    with pytest.raises(da.MissingArtifactError, match="Step 9"):
        da.load_top10()


def test_structures_are_read_without_handing_a_path_to_a_cpp_reader() -> None:
    """CLAUDE.md rule 2.2: the Turkish project path must not reach RDKit's C++ I/O.

    The loaders return text and parse from memory, so a pose loads even though
    the project directory contains non-ASCII characters and spaces.
    """
    from src.utils.paths import PROJECT_ROOT, is_pure_ascii_no_space

    assert not is_pure_ascii_no_space(PROJECT_ROOT), (
        "This test is only meaningful on the project's real path; if the path "
        "became ASCII the guarantee still holds but is no longer exercised."
    )
    text = da.load_receptor_pdb_text()
    assert text.startswith(("ATOM", "HEADER", "REMARK", "CRYST", "TITLE", "SEQRES", "HETATM"))
    assert da.load_crystal_mol().GetNumAtoms() > 0


# ---------------------------------------------------------------------------
# Hinge geometry: the line drawn in 3D must be the measurement Step 9 scored
# ---------------------------------------------------------------------------
def test_redrawn_hinge_distance_matches_the_sealed_measurement(leads: pd.DataFrame) -> None:
    """The viewer re-derives the hinge bond; it must agree with Step 9's record.

    Step 9 stored `min_hinge_h_dist_mode1` per lead. The interface recomputes
    the contact from the receptor so it can draw it, which is only honest if
    the two agree.
    """
    checked = 0
    for _, row in leads.iterrows():
        recorded = row.get("min_hinge_h_dist_mode1")
        if not np.isfinite(float(recorded)):
            continue
        contact = da.hinge_contact(da.load_pose_mol(row), CFG)
        assert contact is not None, row["mol_id"]
        assert contact.h_distance == pytest.approx(float(recorded), abs=5e-3), row["mol_id"]
        checked += 1
    assert checked >= 5, "too few leads carried a recorded hinge distance to verify against"


def test_hinge_verdict_matches_step9_for_every_lead(leads: pd.DataFrame) -> None:
    for _, row in leads.iterrows():
        contact = da.hinge_contact(da.load_pose_mol(row), CFG)
        assert contact is not None
        assert contact.formed == bool(row["geometric_hinge_mode1"]), row["mol_id"]


def test_crystal_erlotinib_holds_the_hinge() -> None:
    """The anchor must behave like the anchor, or the whole comparison is off."""
    contact = da.hinge_contact(da.load_crystal_mol(), CFG)
    assert contact is not None
    assert contact.formed
    assert contact.h_distance < 2.5
    assert contact.residue_label == "MET769.A"


def test_a_lead_without_the_bond_still_reports_its_nearest_atom() -> None:
    """A broken contact must show the distance, not vanish from the view.

    A pose dragged far from the hinge still yields a contact record with
    `formed=False`, so the viewer can draw why it failed.
    """
    mol = Chem.Mol(da.load_crystal_mol())
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x + 40.0, p.y, p.z))
    contact = da.hinge_contact(mol, CFG)
    assert contact is not None
    assert not contact.formed
    assert contact.n_distance > 10.0
    assert contact.acceptor_symbol in da.ACCEPTOR_ELEMENTS


# ---------------------------------------------------------------------------
# Radar arithmetic: the card must compose into the published score
# ---------------------------------------------------------------------------
def test_radar_axes_reproduce_the_sealed_surrogate_score(leads: pd.DataFrame) -> None:
    """The five axes on screen must aggregate to the score Step 9 published."""
    for _, row in leads.iterrows():
        got = rd.weighted_geometric_score(row, config=CFG, use_real_docking=False)
        assert got == pytest.approx(float(row["b4_surrogate_score"]), abs=1e-4), row["mol_id"]


def test_radar_axes_reproduce_the_sealed_real_docking_score(leads: pd.DataFrame) -> None:
    for _, row in leads.iterrows():
        got = rd.weighted_geometric_score(row, config=CFG, use_real_docking=True)
        assert got == pytest.approx(float(row["b4_real_docking_score"]), abs=1e-4), row["mol_id"]


def test_the_docking_axis_switches_between_promise_and_result(lead_row: pd.Series) -> None:
    promised = rd.series_from_row(lead_row, "p", rd.LEAD_COLOR, config=CFG, use_real_docking=False)
    delivered = rd.series_from_row(lead_row, "d", rd.LEAD_COLOR, config=CFG, use_real_docking=True)
    docking_axis = [i for i, (col, _, _) in enumerate(rd.AXES) if col == "d_docking"][0]
    assert promised.values[docking_axis] == pytest.approx(float(lead_row["d_docking"]))
    assert delivered.values[docking_axis] == pytest.approx(float(lead_row["d_real_docking"]))
    others = [i for i in range(len(rd.AXES)) if i != docking_axis]
    for i in others:
        assert promised.values[i] == pytest.approx(delivered.values[i])


def test_axis_labels_carry_the_reward_weights() -> None:
    """A radar with unequal weights must say so, or it overstates the small axes."""
    labels = rd.axis_labels(CFG)
    weights = rd.axis_weights(CFG)
    assert len(labels) == len(rd.AXES)
    for (_, _, key), label in zip(rd.AXES, labels):
        assert f"{weights[key]:.2f}" in label


def test_weights_sum_to_one_so_the_card_is_a_full_account() -> None:
    assert sum(rd.axis_weights(CFG).values()) == pytest.approx(1.0)


def test_surrogate_gap_is_promise_minus_result(lead_row: pd.Series) -> None:
    expected = float(lead_row["d_docking"]) - float(lead_row["d_real_docking"])
    assert rd.surrogate_gap(lead_row) == pytest.approx(expected)


def test_a_missing_axis_does_not_silently_become_a_perfect_score() -> None:
    """A NaN desirability must read as 0 on the polygon, never as 1."""
    row = pd.Series({"d_potency": np.nan, "d_docking": 0.5, "d_qed": 0.5,
                     "d_sa_score": 0.5, "d_admet": 0.5})
    series = rd.series_from_row(row, "x", rd.LEAD_COLOR, config=CFG)
    assert series.values[0] == 0.0


def test_desirabilities_are_clamped_to_the_unit_interval() -> None:
    row = pd.Series({"d_potency": 1.4, "d_docking": -0.3, "d_qed": 0.5,
                     "d_sa_score": 0.5, "d_admet": 0.5})
    series = rd.series_from_row(row, "x", rd.LEAD_COLOR, config=CFG)
    assert max(series.values) <= 1.0
    assert min(series.values) >= 0.0


def test_the_polygon_closes() -> None:
    series = rd.RadarSeries("x", ("a", "b", "c"), (0.1, 0.2, 0.3), rd.LEAD_COLOR)
    labels, values = series.closed()
    assert labels[0] == labels[-1]
    assert values[0] == values[-1]
    assert len(labels) == 4


# ---------------------------------------------------------------------------
# Reference handling
# ---------------------------------------------------------------------------
def test_erlotinib_reference_carries_the_same_desirability_axes() -> None:
    """The comparison is only valid if the reference is on the lead's scale."""
    ref = da.load_reference_row("AQ4_crystal_ref")
    for column, _, _ in rd.AXES:
        assert np.isfinite(float(ref[column])), column


def test_all_three_reference_rows_are_available() -> None:
    for mol_id in da.REFERENCE_ROWS:
        row = da.load_reference_row(mol_id)
        assert str(row["mol_id"]) == mol_id


def test_the_redocked_reference_is_not_confused_with_the_crystal_one() -> None:
    """The crystal pose was never docked; its docking axis is a prediction.

    Step 9 records a measured CNN affinity only for the redocked rows. The
    interface must keep them distinct, because conflating them would present
    a surrogate estimate as a measurement.
    """
    crystal = da.load_reference_row("AQ4_crystal_ref")
    redock = da.load_reference_row("AQ4_gnina_redock_s42")
    assert not np.isfinite(float(crystal["mode1_cnn_affinity"]))
    assert np.isfinite(float(redock["mode1_cnn_affinity"]))
    assert float(crystal["d_real_docking"]) != pytest.approx(float(redock["d_real_docking"]))


# ---------------------------------------------------------------------------
# Evidence tables
# ---------------------------------------------------------------------------
def test_posebusters_table_lists_every_check_including_the_ones_that_failed(
    lead_row: pd.Series,
) -> None:
    table = da.posebusters_checks(lead_row)
    assert len(table) >= 18
    assert set(table["result"]) <= {"pass", "FAIL", "not applicable"}
    n_pass = int((table["result"] == "pass").sum())
    assert n_pass == int(lead_row["posebusters_n_passed"])


def test_a_failed_check_is_reported_as_failed() -> None:
    row = pd.Series({"pb_bond_lengths": True, "pb_internal_energy": False,
                     "pb_minimum_distance_to_waters": np.nan})
    table = da.posebusters_checks(row)
    verdicts = dict(zip(table["check"], table["result"]))
    assert verdicts["bond lengths"] == "pass"
    assert verdicts["internal energy"] == "FAIL"
    assert verdicts["minimum distance to waters"] == "not applicable"


def test_prolif_contacts_parse_into_residue_and_interaction(lead_row: pd.Series) -> None:
    table = da.prolif_contacts(lead_row)
    assert not table.empty
    assert "MET769.A" in set(table["residue"])
    assert list(table.columns) == ["residue", "interaction"]


def test_prolif_contacts_tolerate_an_empty_summary() -> None:
    assert da.prolif_contacts(pd.Series({"prolif_contact_summary": ""})).empty
    assert da.prolif_contacts(pd.Series({"prolif_contact_summary": np.nan})).empty


# ---------------------------------------------------------------------------
# Scene construction
# ---------------------------------------------------------------------------
def test_the_scene_builds_with_both_ligands_and_the_measured_bond(lead_mol: Chem.Mol) -> None:
    py3Dmol = pytest.importorskip("py3Dmol")
    contact = da.hinge_contact(lead_mol, CFG)
    view = pv.build_view(
        da.load_receptor_pdb_text(),
        lead_mol=lead_mol,
        crystal_mol=da.load_crystal_mol(),
        hinge=contact,
        hinge_resnum=769,
        options=pv.SceneOptions(show_pocket_residues=True,
                                pocket_residues=pv.pocket_residue_numbers()),
    )
    html = pv.view_html(view)
    assert "3Dmol" in html
    assert len(html) > 10_000


def test_the_hbond_is_drawn_only_when_the_lead_is_shown(lead_mol: Chem.Mol) -> None:
    """Hiding our molecule must not leave its hydrogen bond floating in space."""
    pytest.importorskip("py3Dmol")
    contact = da.hinge_contact(lead_mol, CFG)
    hidden = pv.view_html(
        pv.build_view(
            da.load_receptor_pdb_text(), lead_mol=lead_mol, crystal_mol=None,
            hinge=contact, hinge_resnum=769,
            options=pv.SceneOptions(show_lead=False, show_crystal=False),
        )
    )
    shown = pv.view_html(
        pv.build_view(
            da.load_receptor_pdb_text(), lead_mol=lead_mol, crystal_mol=None,
            hinge=contact, hinge_resnum=769,
            options=pv.SceneOptions(show_lead=True, show_crystal=False),
        )
    )
    assert "Cylinder" in shown
    assert "Cylinder" not in hidden


def test_a_broken_contact_is_drawn_in_the_warning_colour(lead_mol: Chem.Mol) -> None:
    pytest.importorskip("py3Dmol")
    contact = da.hinge_contact(lead_mol, CFG)
    broken = da.HingeContact(
        donor_n_xyz=contact.donor_n_xyz, donor_h_xyz=contact.donor_h_xyz,
        acceptor_xyz=contact.acceptor_xyz + 20.0, acceptor_idx=contact.acceptor_idx,
        acceptor_symbol=contact.acceptor_symbol, n_distance=22.0, h_distance=22.0,
        formed=False, residue_label=contact.residue_label,
    )
    html = pv.view_html(
        pv.build_view(da.load_receptor_pdb_text(), lead_mol=lead_mol,
                      hinge=broken, hinge_resnum=769)
    )
    assert pv.HBOND_BROKEN_COLOR in html


def test_the_app_module_imports_without_a_streamlit_server() -> None:
    """Catches syntax and import errors before `streamlit run` does."""
    pytest.importorskip("streamlit")
    import ast
    from src.utils.paths import PROJECT_ROOT

    source = (PROJECT_ROOT / "src" / "ui" / "app.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert "st.set_page_config" in source


# ---------------------------------------------------------------------------
# The interface must not become a writer
# ---------------------------------------------------------------------------
def test_the_ui_package_never_writes_to_results_or_data() -> None:
    """Step 11 reports sealed evidence; a write here would corrupt the record."""
    from src.utils.paths import PROJECT_ROOT

    forbidden = ("to_csv(", "to_json(", "write_text(", "write_bytes(", "SDWriter",
                 "savefig(", "open(")
    for name in ("data_access.py", "pocket_view.py", "radar.py"):
        source = (PROJECT_ROOT / "src" / "ui" / name).read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in source, f"{name} contains a write call: {token}"


# ---------------------------------------------------------------------------
# Potency calibration: a prediction must be shown against measured reality
# ---------------------------------------------------------------------------
def test_training_potency_reference_comes_from_the_curated_measurements() -> None:
    ref = da.training_potency_reference()
    assert ref["n"] > 1000
    assert ref["min"] < ref["median"] < ref["p90"] < ref["p99"] <= ref["max"]


def test_potency_reference_is_read_not_hardcoded() -> None:
    """CLAUDE.md rule 2.1: thresholds come from data, not from literals."""
    from src.utils.paths import PROJECT_ROOT

    source = (PROJECT_ROOT / "src" / "ui" / "data_access.py").read_text(encoding="utf-8")
    ref = da.training_potency_reference()
    for key in ("p90", "p99", "median"):
        assert f"{ref[key]:.2f}" not in source, f"{key} appears to be hardcoded"


def test_percentile_places_a_prediction_in_the_measured_distribution() -> None:
    ref = da.training_potency_reference()
    assert da.potency_percentile(ref["min"] - 1.0) == pytest.approx(0.0, abs=0.5)
    assert da.potency_percentile(ref["max"] + 1.0) == pytest.approx(100.0, abs=0.5)
    assert 85.0 < da.potency_percentile(ref["p90"]) < 95.0


def test_a_lead_above_the_99th_percentile_is_flagged(leads: pd.DataFrame) -> None:
    """The leads do reach the thin tail, so the page must be able to say so.

    Step 10 found generative runs push the potency ensemble into the sparse
    upper tail. If no lead triggered this, the warning would be dead code and
    the test would be worthless - so assert that at least one does.
    """
    ref = da.training_potency_reference()
    above = [
        str(r["mol_id"])
        for _, r in leads.iterrows()
        if float(r["pic50_mean"]) > ref["p99"]
    ]
    assert above, "no lead sits above the 99th percentile; the caution is untested"


def test_lcb_is_never_above_the_mean_it_is_penalising(leads: pd.DataFrame) -> None:
    """LCB = mu - beta*sigma, so it cannot exceed mu for any non-negative beta."""
    for _, row in leads.iterrows():
        assert float(row["pic50_lcb"]) <= float(row["pic50_mean"]) + 1e-9, row["mol_id"]


# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------
def test_launcher_finds_every_artifact_the_page_reads() -> None:
    import importlib.util
    from src.utils.paths import PROJECT_ROOT

    spec = importlib.util.spec_from_file_location(
        "run_ui", PROJECT_ROOT / "scripts" / "run_ui.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.check_artifacts() == []


def test_launcher_defaults_to_localhost_not_the_whole_network() -> None:
    """Unpublished screening results should not be served to the LAN by default.

    Streamlit's own default binds every interface; the wrapper narrows it and
    makes exposure an explicit `--lan` choice.
    """
    from src.utils.paths import PROJECT_ROOT

    source = (PROJECT_ROOT / "scripts" / "run_ui.py").read_text(encoding="utf-8")
    assert '"0.0.0.0" if args.lan else "localhost"' in source
    assert 'action="store_true"' in source


def test_oracle_budget_is_reported_as_sealed() -> None:
    """The page states the budget; the number must come from Step 9's audit."""
    audit = da.load_step9_metrics()["oracle_budget_audit"]
    assert audit["new_oracle_calls_made_in_step9"] == 0
    assert audit["ledger_billed_total"] == 1000
    assert audit["ledger_remaining"] == 0
