"""Render a rotating 3D view of the 1M17 pocket as an animated GIF.

The web page in `web/` ships a live py3Dmol viewer, but a GitHub README and a
social feed cannot run JavaScript, so the same scene is rendered here frame by
frame with matplotlib: the crystal Erlotinib pose, our top validated de novo
lead, the pocket residues that contact them, and the Met769 hinge hydrogen bond
that both ligands form.

Three things make a line plot read as a molecular viewer rather than a tangle:

* every bond is drawn as two half-segments, so each half carries its own atom's
  colour, and an atom sphere sits at each vertex (ball-and-stick);
* depth cueing - alpha and stroke width fall off with distance from the camera,
  recomputed every frame, and segments are drawn far-to-near so the near ones
  occlude properly. Without it a rotating stick model reads as flat spaghetti;
* the projection is orthographic, because under the default perspective the
  molecule appears to breathe once per revolution.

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
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d.art3d import Line3DCollection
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
BACKBONE_C = "#2b3647"
ELEMENT = {"N": "#3b82f6", "O": "#ef4444", "S": "#eab308", "F": "#4ade80",
           "Cl": "#22c55e", "P": "#fb923c", "Br": "#b45309", "I": "#9333ea"}
RADIUS = {"C": 1.00, "N": 1.00, "O": 1.00, "S": 1.32, "P": 1.30,
          "F": 0.85, "Cl": 1.25, "Br": 1.35, "I": 1.45}

POCKET_RESI = (721, 764, 766, 769, 820, 830, 831)
HINGE_RESI = 769
LABEL_RESI = {721: "LYS721", 766: "THR766", 769: "MET769", 831: "ASP831"}

N_FRAMES = 72
SIZE_PX = 680
DPI = 100
BOX = 7.8          # half-width of the cube around the ligand centre, Angstrom
BACKBONE_RADIUS = 15.0   # how far from the ligands to trace the Ca chain


def atom_colour(element: str, carbon: str) -> str:
    return carbon if element == "C" else ELEMENT.get(element, "#cbd5e1")


class Scene:
    """Atoms and bonds in one flat set of arrays, ready for per-frame depth."""

    def __init__(self) -> None:
        self.xyz: list[np.ndarray] = []
        self.rgb: list[tuple[float, float, float]] = []
        self.size: list[float] = []
        self.bonds: list[tuple[int, int, float]] = []
        self.labels: list[tuple[np.ndarray, str, str]] = []

    def atom(self, p, colour: str, size: float) -> int:
        self.xyz.append(np.asarray(p, dtype=float))
        self.rgb.append(to_rgb(colour))
        self.size.append(size)
        return len(self.xyz) - 1

    def bond(self, i: int, j: int, width: float) -> None:
        self.bonds.append((i, j, width))

    def finish(self) -> None:
        self.xyz = np.array(self.xyz)
        self.rgb = np.array(self.rgb)
        self.size = np.array(self.size)
        # Split every bond into two half-segments so each half is its atom's
        # colour; this is what makes the result read as a stick model.
        segs, cols, widths = [], [], []
        for i, j, w in self.bonds:
            mid = (self.xyz[i] + self.xyz[j]) / 2
            segs.append([self.xyz[i], mid]); cols.append(self.rgb[i]); widths.append(w)
            segs.append([mid, self.xyz[j]]); cols.append(self.rgb[j]); widths.append(w)
        self.segs = np.array(segs)
        self.seg_rgb = np.array(cols)
        self.seg_w = np.array(widths)
        self.seg_mid = self.segs.mean(axis=1)


def add_receptor(scene: Scene) -> tuple[np.ndarray, list]:
    """Pocket side chains as sticks, plus the Ca trace for context."""
    residues: dict[int, list[tuple[np.ndarray, str, str]]] = {}
    ca: dict[int, np.ndarray] = {}
    for line in (WEB / "receptor.pdb").read_text(encoding="utf-8").splitlines():
        if not line.startswith("ATOM") or line[21] != "A":
            continue
        try:
            resi = int(line[22:26])
        except ValueError:
            continue
        name = line[12:16].strip()
        element = (line[76:78].strip() or name[:1]).capitalize()
        if element == "H":
            continue
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        if name == "CA":
            ca[resi] = xyz
        if resi in POCKET_RESI:
            residues.setdefault(resi, []).append((xyz, element, name))

    index: list[tuple[int, np.ndarray, int]] = []
    for resi, atoms in residues.items():
        carbon = HINGE_C if resi == HINGE_RESI else POCKET_C
        size = 26.0 if resi == HINGE_RESI else 16.0
        width = 2.4 if resi == HINGE_RESI else 1.5
        start = len(scene.xyz)
        for xyz, element, _name in atoms:
            scene.atom(xyz, atom_colour(element, carbon),
                       size * RADIUS.get(element, 1.0) ** 2)
            index.append((resi, xyz, len(scene.xyz) - 1))
        local = [(index[k][1], index[k][2]) for k in range(start, len(index))]
        for a in range(len(local)):
            for b in range(a + 1, len(local)):
                if np.linalg.norm(local[a][0] - local[b][0]) <= 1.95:
                    scene.bond(local[a][1], local[b][1], width)
        if resi in LABEL_RESI:
            centre = np.mean([xyz for xyz, _e, _n in atoms], axis=0)
            scene.labels.append((centre, LABEL_RESI[resi],
                                 HINGE_C if resi == HINGE_RESI else "#8b98a8"))
    return ca, index


def backbone_segments(ca: dict[int, np.ndarray], centre: np.ndarray) -> np.ndarray:
    """Consecutive Ca-Ca segments near the pocket, as scene context."""
    keys = sorted(r for r, p in ca.items()
                  if np.linalg.norm(p - centre) < BACKBONE_RADIUS)
    segs = []
    for a, b in zip(keys, keys[1:]):
        if b - a != 1:
            continue
        if np.linalg.norm(ca[a] - ca[b]) > 4.5:
            continue
        segs.append([ca[a], ca[b]])
    return np.array(segs) if segs else np.zeros((0, 2, 3))


def add_ligand(scene: Scene, molblock: str, carbon: str, width: float,
               size: float) -> np.ndarray:
    """Parse the molblock's V2000 tables directly.

    RDKit is not used here: the block already carries explicit 3D coordinates
    and a bond table, and reading them straight means a sanitisation failure
    cannot turn a figure into an exception.
    """
    lines = molblock.splitlines()
    n_atoms, n_bonds = int(lines[3][0:3]), int(lines[3][3:6])
    coords, elements, idx = [], [], []
    for line in lines[4 : 4 + n_atoms]:
        coords.append([float(line[0:10]), float(line[10:20]), float(line[20:30])])
        elements.append(line[31:34].strip().capitalize())
    for xyz, element in zip(coords, elements):
        idx.append(scene.atom(xyz, atom_colour(element, carbon),
                              size * RADIUS.get(element, 1.0) ** 2))
    for line in lines[4 + n_atoms : 4 + n_atoms + n_bonds]:
        scene.bond(idx[int(line[0:3]) - 1], idx[int(line[3:6]) - 1], width)
    heavy = np.array([e != "H" for e in elements])
    coords = np.array(coords)
    return coords[heavy] if heavy.any() else coords


def main() -> int:
    data = json.loads((WEB / "ligands.json").read_text(encoding="utf-8"))
    lead, crystal = data["leads"][0], data["crystal"]

    scene = Scene()
    ca, _ = add_receptor(scene)
    cry_xyz = add_ligand(scene, crystal["molblock"], CRYSTAL_C, 2.8, 30.0)
    lead_xyz = add_ligand(scene, lead["molblock"], LEAD_C, 3.8, 48.0)
    scene.finish()

    centre = np.vstack([lead_xyz, cry_xyz]).mean(axis=0)
    bb = backbone_segments(ca, centre)

    hinge = lead["hinge"]
    donor = np.array(hinge["donor"], dtype=float)
    acceptor = np.array(hinge["acceptor"], dtype=float)
    hb_mid = (donor + acceptor) / 2

    fig = plt.figure(figsize=(SIZE_PX / DPI, SIZE_PX / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_subplot(111, projection="3d", facecolor=BG)
    ax.set_proj_type("ortho")
    ax.set_position((-0.09, -0.11, 1.18, 1.18))

    legend = [
        (LEAD_C, f"Tasarlanan lider  {lead['id']}"),
        (CRYSTAL_C, "Kristal Erlotinib (AQ4)"),
        (HINGE_C, "MET769 menteşe"),
        (HBOND_C, f"Menteşe H-bağı  {hinge['h_distance']:.2f} Å"),
    ]
    for i, (colour, label) in enumerate(legend):
        y = 0.052 + (len(legend) - 1 - i) * 0.036
        fig.text(0.038, y, "━", color=colour, fontsize=13, weight="bold",
                 va="center")
        fig.text(0.076, y, label, color="#c6d0dc", fontsize=8.6, va="center")
    fig.text(0.038, 0.960, "EGFR ATP cebi · PDB 1M17",
             color="#8b98a8", fontsize=9.2, va="center")
    fig.text(0.038, 0.930,
             "Aynı menteşeyi tutuyorlar, birbirlerine benzerlikleri 0.093",
             color="#5d6b7d", fontsize=8.0, va="center")

    def depth_of(points: np.ndarray, view: np.ndarray) -> np.ndarray:
        return points @ view

    frames: list[Image.Image] = []
    for k in range(N_FRAMES):
        azim = k * (360.0 / N_FRAMES)
        elev = 12.0
        a, e = math.radians(azim), math.radians(elev)
        view = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a),
                         math.sin(e)])

        ax.clear()
        ax.set_facecolor(BG)
        ax.set_proj_type("ortho")

        if len(bb):
            ax.add_collection3d(Line3DCollection(
                bb, colors=[(*to_rgb(BACKBONE_C), 0.85)], linewidths=1.0))

        # Depth cueing: normalise depth across the scene this frame, then fade
        # and thin whatever is pointing away from the camera.
        d = depth_of(scene.seg_mid, view)
        t = (d - d.min()) / max(float(np.ptp(d)), 1e-6)
        seg_rgba = np.concatenate([scene.seg_rgb, (0.26 + 0.74 * t)[:, None]], axis=1)
        order = np.argsort(d)          # far first, so near strokes draw over them
        ax.add_collection3d(Line3DCollection(
            scene.segs[order], colors=seg_rgba[order],
            linewidths=scene.seg_w[order] * (0.72 + 0.42 * t[order]),
            capstyle="round"))

        da = depth_of(scene.xyz, view)
        ta = (da - da.min()) / max(float(np.ptp(da)), 1e-6)
        ax.scatter(scene.xyz[:, 0], scene.xyz[:, 1], scene.xyz[:, 2],
                   s=scene.size * (0.55 + 0.75 * ta),
                   c=np.concatenate([scene.rgb, (0.30 + 0.70 * ta)[:, None]], axis=1),
                   depthshade=False, edgecolors="none")

        ax.plot(*zip(donor, acceptor), color=HBOND_C, linewidth=2.6,
                linestyle=(0, (2.0, 1.7)), zorder=10)
        ax.text(*hb_mid, f"  {hinge['h_distance']:.2f} Å", color=HBOND_C,
                fontsize=10.5, weight="bold", zorder=11)
        for pos, text, colour in scene.labels:
            ax.text(*pos, f"  {text}", color=colour, fontsize=7.8, alpha=0.95)

        ax.set_xlim(centre[0] - BOX, centre[0] + BOX)
        ax.set_ylim(centre[1] - BOX, centre[1] + BOX)
        ax.set_zlim(centre[2] - BOX, centre[2] + BOX)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.view_init(elev=elev, azim=azim)

        fig.canvas.draw()
        frames.append(Image.frombytes(
            "RGBA", fig.canvas.get_width_height(),
            bytes(fig.canvas.buffer_rgba())).convert("RGB"))

    plt.close(fig)

    # Build the palette from frames spread across the whole revolution, not
    # from frame 0. A colour that covers few pixels in the first frame -- the
    # violet hinge residue, when it happens to face away from the camera --
    # never makes a single-frame palette and is mapped to the nearest grey in
    # every frame, legend swatch included.
    sample = frames[:: max(1, N_FRAMES // 8)]
    montage = Image.new("RGB", (SIZE_PX * len(sample), SIZE_PX))
    for i, f in enumerate(sample):
        montage.paste(f, (SIZE_PX * i, 0))
    palette = montage.convert("P", palette=Image.ADAPTIVE, colors=230)
    quantised = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    quantised[0].save(OUT, save_all=True, append_images=quantised[1:],
                      duration=68, loop=0, optimize=True)

    kb = OUT.stat().st_size / 1024
    print(f"{OUT.relative_to(ROOT).as_posix()}  {N_FRAMES} kare  "
          f"{SIZE_PX}x{SIZE_PX}  {kb:,.0f} KB")
    print(f"lead={lead['id']}  atoms={len(scene.xyz)}  "
          f"half-bonds={len(scene.segs)}  backbone={len(bb)} Ca-Ca")
    return 0 if kb < 6000 else 1


if __name__ == "__main__":
    raise SystemExit(main())
