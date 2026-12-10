"""Render a rotating 3D view of the 1M17 pocket as an animated GIF.

The web page in `web/` ships a live py3Dmol viewer, but a GitHub README cannot
run JavaScript, so the same scene is rendered here frame by frame with
matplotlib and written out as a GIF: the crystal Erlotinib pose, our top
validated de novo lead, the Met769 hinge residue, and the hinge hydrogen bond
that both ligands form.

Bonds are drawn as two half-segments so each half carries its own atom's colour,
which is what makes a line plot read as a stick model. Pocket connectivity is
inferred by distance, since a PDB file carries no bond records for the protein.

    uv run python scripts/render_pocket_gif.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
OUT = ROOT / "results" / "figures" / "step11_pocket_rotation.gif"

BG = "#0d1117"
LEAD_C = "#22d3ee"
CRYSTAL_C = "#fbbf24"
POCKET_C = "#52607a"
HINGE_C = "#a78bfa"
HBOND_C = "#e24d8b"
ELEMENT = {"N": "#3b82f6", "O": "#ef4444", "S": "#eab308", "F": "#4ade80",
           "Cl": "#22c55e", "P": "#fb923c"}

POCKET_RESI = (721, 764, 766, 769, 820, 830, 831)
HINGE_RESI = 769

N_FRAMES = 60
SIZE_PX = 560
DPI = 100
BOX = 7.6  # half-width of the cube drawn around the ligand centre, in Angstrom


def atom_colour(element: str, carbon: str) -> str:
    return carbon if element == "C" else ELEMENT.get(element, "#cbd5e1")


# ---------------------------------------------------------------- receptor ---
def read_pocket() -> tuple[list[tuple], np.ndarray]:
    """Return (segments, coords) for the selected pocket residues of chain A."""
    atoms: list[tuple[np.ndarray, str, int]] = []
    for line in (WEB / "receptor.pdb").read_text(encoding="utf-8").splitlines():
        if not line.startswith("ATOM") or line[21] != "A":
            continue
        try:
            resi = int(line[22:26])
        except ValueError:
            continue
        if resi not in POCKET_RESI:
            continue
        element = (line[76:78].strip() or line[12:16].strip()[:1]).capitalize()
        if element == "H":
            continue
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        atoms.append((xyz, element, resi))

    segs = []
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            a, b = atoms[i], atoms[j]
            if np.linalg.norm(a[0] - b[0]) > 1.95:
                continue
            mid = (a[0] + b[0]) / 2
            for end, other in ((a, mid), (b, mid)):
                carbon = HINGE_C if end[2] == HINGE_RESI else POCKET_C
                lw = 2.6 if end[2] == HINGE_RESI else 1.4
                segs.append((end[0], other, atom_colour(end[1], carbon), lw, 0.95))
    return segs, np.array([a[0] for a in atoms]) if atoms else np.zeros((0, 3))


# ----------------------------------------------------------------- ligands ---
def read_ligand(molblock: str, carbon: str, lw: float) -> tuple[list[tuple], np.ndarray]:
    """Parse a molblock's V2000 atom and bond tables directly.

    RDKit is not used here: the molblock already carries explicit 3D
    coordinates and a bond table, and reading them straight avoids a
    sanitisation failure turning a figure into an exception.
    """
    lines = molblock.splitlines()
    counts = lines[3]
    n_atoms, n_bonds = int(counts[0:3]), int(counts[3:6])
    coords, elements = [], []
    for line in lines[4 : 4 + n_atoms]:
        coords.append([float(line[0:10]), float(line[10:20]), float(line[20:30])])
        elements.append(line[31:34].strip().capitalize())
    coords = np.array(coords)

    segs = []
    for line in lines[4 + n_atoms : 4 + n_atoms + n_bonds]:
        a, b = int(line[0:3]) - 1, int(line[3:6]) - 1
        mid = (coords[a] + coords[b]) / 2
        for idx in (a, b):
            segs.append((coords[idx], mid, atom_colour(elements[idx], carbon), lw, 1.0))
    keep = np.array([e != "H" for e in elements])
    return segs, coords[keep] if keep.any() else coords


def main() -> int:
    data = json.loads((WEB / "ligands.json").read_text(encoding="utf-8"))
    lead = data["leads"][0]
    crystal = data["crystal"]

    pocket_segs, pocket_xyz = read_pocket()
    lead_segs, lead_xyz = read_ligand(lead["molblock"], LEAD_C, 3.6)
    cry_segs, cry_xyz = read_ligand(crystal["molblock"], CRYSTAL_C, 2.6)

    centre = np.vstack([lead_xyz, cry_xyz]).mean(axis=0)
    segs = pocket_segs + cry_segs + lead_segs

    hinge = lead["hinge"]
    donor = np.array(hinge["donor"], dtype=float)
    acceptor = np.array(hinge["acceptor"], dtype=float)

    fig = plt.figure(figsize=(SIZE_PX / DPI, SIZE_PX / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_subplot(111, projection="3d", facecolor=BG)
    # Orthographic, so a bond keeps the same length as the scene turns; under the
    # default perspective the molecule appears to breathe once per revolution.
    ax.set_proj_type("ortho")
    ax.set_position((-0.10, -0.10, 1.20, 1.20))

    # The GIF has to explain itself: a README reader has no viewer legend.
    legend = [
        (LEAD_C, f"Tasarlanan lider  {lead['id']}"),
        (CRYSTAL_C, "Kristal Erlotinib (AQ4)"),
        (HINGE_C, "MET769 mente\u015fe"),
        (HBOND_C, "Mente\u015fe H-ba\u011f\u0131"),
    ]
    for i, (colour, label) in enumerate(legend):
        y = 0.062 + (len(legend) - 1 - i) * 0.040
        fig.text(0.040, y, "\u2501", color=colour, fontsize=12,
                 weight="bold", va="center")
        fig.text(0.082, y, label, color="#c6d0dc", fontsize=8.2, va="center")
    fig.text(0.040, 0.952, "EGFR ATP cebi \u00b7 PDB 1M17",
             color="#8b98a8", fontsize=8.6, va="center")

    frames: list[Image.Image] = []
    for k in range(N_FRAMES):
        ax.clear()
        ax.set_facecolor(BG)
        for p0, p1, colour, lw, alpha in segs:
            ax.plot(*zip(p0, p1), color=colour, linewidth=lw, alpha=alpha,
                    solid_capstyle="round")
        ax.plot(*zip(donor, acceptor), color=HBOND_C, linewidth=2.4,
                linestyle=(0, (2.2, 1.8)))
        mid = (donor + acceptor) / 2
        ax.text(*mid, f"  {hinge['h_distance']:.2f} \u00c5", color=HBOND_C,
                fontsize=10.5, weight="bold")

        ax.set_xlim(centre[0] - BOX, centre[0] + BOX)
        ax.set_ylim(centre[1] - BOX, centre[1] + BOX)
        ax.set_zlim(centre[2] - BOX, centre[2] + BOX)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.view_init(elev=12, azim=k * (360.0 / N_FRAMES))

        fig.canvas.draw()
        frames.append(Image.frombytes(
            "RGBA", fig.canvas.get_width_height(),
            bytes(fig.canvas.buffer_rgba())).convert("RGB"))

    plt.close(fig)

    # A small adaptive palette keeps the file inside a size a README can carry.
    palette = frames[0].convert("P", palette=Image.ADAPTIVE, colors=96)
    quantised = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    quantised[0].save(OUT, save_all=True, append_images=quantised[1:],
                      duration=70, loop=0, optimize=True)

    kb = OUT.stat().st_size / 1024
    print(f"{OUT.relative_to(ROOT).as_posix()}  {N_FRAMES} kare  "
          f"{SIZE_PX}x{SIZE_PX}  {kb:,.0f} KB")
    print(f"lead={lead['id']}  hinge H...acceptor={hinge['h_distance']:.2f} A  "
          f"segments={len(segs)}")
    return 0 if kb < 8000 else 1


if __name__ == "__main__":
    raise SystemExit(main())
