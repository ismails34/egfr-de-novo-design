"""py3Dmol scene construction for the 1M17 ATP pocket.

The scene answers one question: does our molecule sit where Erlotinib sits,
and does it hold the hinge the same way? So crystal Erlotinib is always
available as the anchor, the hinge residue is always drawn, and the hinge
hydrogen bond is drawn as a measured line rather than asserted in a caption.

Everything is handed to py3Dmol as strings, never as file paths, which keeps
the Turkish project path away from any C/C++ reader (CLAUDE.md rule 2.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from rdkit import Chem

from src.ui.data_access import HingeContact

# A palette that stays legible on the dark cartoon background and keeps the
# two ligands separable for red-green colour blindness: our lead is cyan,
# the crystal reference is amber. Element colours are left to 3Dmol for the
# heteroatoms so a nitrogen still reads as a nitrogen.
LEAD_CARBON = "#22d3ee"
CRYSTAL_CARBON = "#fbbf24"
HINGE_CARBON = "#a78bfa"
POCKET_SURFACE = "#94a3b8"
HBOND_COLOR = "#34d399"
HBOND_BROKEN_COLOR = "#f87171"


@dataclass
class SceneOptions:
    """What to draw. Defaults are the comparison the step was asked for."""

    show_lead: bool = True
    show_crystal: bool = True
    show_hinge_residue: bool = True
    show_hbond: bool = True
    show_surface: bool = False
    show_pocket_residues: bool = False
    spin: bool = False
    style: str = "stick"  # stick | ball-and-stick
    background: str = "#0b1220"
    width: int = 820
    height: int = 560
    pocket_residues: Sequence[int] = field(default_factory=tuple)


def _mol_to_block(mol: Chem.Mol) -> str:
    """Serialise a pose to a mol block in memory."""
    return Chem.MolToMolBlock(mol, kekulize=False)


def _ligand_style(carbon_color: str, style: str) -> dict[str, Any]:
    stick: dict[str, Any] = {"radius": 0.16, "colorscheme": {"C": carbon_color}}
    if style == "ball-and-stick":
        return {
            "stick": stick,
            "sphere": {"radius": 0.32, "colorscheme": {"C": carbon_color}},
        }
    return {"stick": stick}


def build_view(
    receptor_pdb: str,
    *,
    lead_mol: Chem.Mol | None = None,
    crystal_mol: Chem.Mol | None = None,
    hinge: HingeContact | None = None,
    hinge_resnum: int | None = None,
    options: SceneOptions | None = None,
) -> Any:
    """Assemble the pocket scene and return the py3Dmol view.

    Imported lazily so that the rest of the package, and its tests, do not
    require py3Dmol to be installed.
    """
    import py3Dmol

    opts = options or SceneOptions()
    view = py3Dmol.view(width=opts.width, height=opts.height)
    view.setBackgroundColor(opts.background)

    # --- receptor ----------------------------------------------------------
    view.addModel(receptor_pdb, "pdb")
    view.setStyle({"model": 0}, {"cartoon": {"color": "#334155", "opacity": 0.72}})

    if opts.show_surface:
        import py3Dmol as _p3d  # noqa: F401  (surface constant lives on the module)

        view.addSurface(
            "VDW",
            {"opacity": 0.55, "color": POCKET_SURFACE},
            {"model": 0},
        )

    if opts.show_pocket_residues and opts.pocket_residues:
        view.addStyle(
            {"model": 0, "resi": [int(r) for r in opts.pocket_residues]},
            {"stick": {"radius": 0.09, "colorscheme": {"C": "#64748b"}}},
        )

    if opts.show_hinge_residue and hinge_resnum is not None:
        view.addStyle(
            {"model": 0, "resi": int(hinge_resnum)},
            {"stick": {"radius": 0.14, "colorscheme": {"C": HINGE_CARBON}}},
        )
        view.addResLabels(
            {"model": 0, "resi": int(hinge_resnum)},
            {
                "font": "sans-serif",
                "fontSize": 11,
                "fontColor": "#ede9fe",
                "backgroundColor": "#4c1d95",
                "backgroundOpacity": 0.78,
                "showBackground": True,
            },
        )

    # --- ligands -----------------------------------------------------------
    if opts.show_crystal and crystal_mol is not None:
        view.addModel(_mol_to_block(crystal_mol), "mol")
        view.setStyle(
            {"model": -1}, _ligand_style(CRYSTAL_CARBON, opts.style)
        )

    if opts.show_lead and lead_mol is not None:
        view.addModel(_mol_to_block(lead_mol), "mol")
        view.setStyle({"model": -1}, _ligand_style(LEAD_CARBON, opts.style))

    # --- the measured hinge hydrogen bond ----------------------------------
    if opts.show_hbond and hinge is not None and opts.show_lead and lead_mol is not None:
        colour = HBOND_COLOR if hinge.formed else HBOND_BROKEN_COLOR
        view.addCylinder(
            {
                "start": _xyz(hinge.donor_n_xyz),
                "end": _xyz(hinge.acceptor_xyz),
                "radius": 0.055,
                "fromCap": 1,
                "toCap": 1,
                "color": colour,
                "dashed": True,
                "dashLength": 0.28,
                "gapLength": 0.22,
            }
        )
        midpoint = (hinge.donor_n_xyz + hinge.acceptor_xyz) / 2.0
        view.addLabel(
            f"{hinge.n_distance:.2f} A",
            {
                "position": _xyz(midpoint),
                "fontSize": 11,
                "fontColor": "#042f2e" if hinge.formed else "#450a0a",
                "backgroundColor": colour,
                "backgroundOpacity": 0.9,
                "borderThickness": 0.0,
            },
        )

    # --- framing -----------------------------------------------------------
    # Zoom to the ligands when there are any, so the view opens on the pocket
    # rather than on the whole kinase domain.
    if (opts.show_lead and lead_mol is not None) or (
        opts.show_crystal and crystal_mol is not None
    ):
        view.zoomTo({"model": -1})
        view.zoom(0.85)
    else:
        view.zoomTo()

    if opts.spin:
        view.spin(True)

    return view


def _xyz(vec: np.ndarray) -> dict[str, float]:
    return {"x": float(vec[0]), "y": float(vec[1]), "z": float(vec[2])}


def view_html(view: Any, height: int = 560) -> str:
    """Render a py3Dmol view to standalone HTML for embedding in Streamlit.

    `_make_html` is used rather than `stmol` so the interface carries one less
    dependency and keeps control of the iframe height.
    """
    return view._make_html()


def pocket_residue_numbers(metrics: dict[str, Any] | None = None) -> tuple[int, ...]:
    """ATP-site residues worth drawing as context.

    These are the 1M17 numbering landmarks the project already reasons about:
    the hinge (MET769), the gatekeeper (THR766), the catalytic lysine
    (LYS721), and the back-pocket floor (LEU764, THR830, ASP831, LEU820).
    """
    return (721, 764, 766, 769, 820, 830, 831)
