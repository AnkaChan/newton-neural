"""Render contact sheets of the gripper assets into ``preview/``. Needs numpy and matplotlib.

Run:  python render_previews.py            (all assets and all.png)
      python render_previews.py franka_hand

Each sheet shows u = 0, 0.5 and 1 from two views. The gripper is drawn in its
tool frame: tool z (approach direction, blue) points up, tool x (closing
direction, red) points right in the front view, tool y is green. The black
dot is the tool origin (pinch point). Links are coloured by finger group.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grippers  # noqa: E402

PALETTE = np.array(
    [
        [0.62, 0.64, 0.68],  # palm / base
        [0.90, 0.45, 0.25],
        [0.25, 0.55, 0.85],
        [0.35, 0.72, 0.45],
        [0.80, 0.65, 0.20],
        [0.62, 0.45, 0.80],
        [0.35, 0.75, 0.78],
    ]
)
VIEWS = (("front: camera along tool -y", 0.0, -90.0), ("oblique", 22.0, -55.0), ("side: camera along tool +x", 0.0, 0.0))
LIGHT = np.array([0.35, -0.55, 0.75]) / np.linalg.norm([0.35, -0.55, 0.75])


def tool_space_vertices(asset, u):
    """World vertices expressed in the tool frame."""
    inverse = np.linalg.inv(asset.tool)
    return grippers.vertices(asset, u, root_transform=inverse).astype(np.float64)


def draw(ax, asset, u, elev, azim, half, centre, axis_length=0.03):
    vertices = tool_space_vertices(asset, u)
    triangles = vertices[asset.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-15
    shade = 0.45 + 0.55 * np.clip(normals @ LIGHT, 0.0, 1.0)
    colours = PALETTE[(asset.link_finger[asset.face_link] + 1) % len(PALETTE)] * shade[:, None]
    collection = Poly3DCollection(triangles, facecolors=np.clip(colours, 0, 1), edgecolors=(0, 0, 0, 0.18), linewidths=0.15)
    ax.add_collection3d(collection)
    for k, colour in enumerate(("red", "green", "blue")):
        end = np.zeros(3)
        end[k] = axis_length
        ax.plot([0, end[0]], [0, end[1]], [0, end[2]], color=colour, linewidth=2.2, zorder=10)
    ax.scatter([0], [0], [0], color="black", s=14, zorder=11)
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_zlim(centre[2] - half, centre[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def extent(asset):
    clouds = np.concatenate([tool_space_vertices(asset, u) for u in (0.0, 1.0)])
    lo, hi = clouds.min(0), clouds.max(0)
    lo, hi = np.minimum(lo, -0.005), np.maximum(hi, 0.035)
    return (lo + hi) / 2, float((hi - lo).max()) / 2 * 1.05


def render_sheet(name, out_dir):
    asset = grippers.load(name)
    centre, half = extent(asset)
    us = (0.0, 0.5, 1.0)
    fig = plt.figure(figsize=(4.2 * len(us), 4.2 * len(VIEWS)), dpi=110)
    for row, (label, elev, azim) in enumerate(VIEWS):
        for col, u in enumerate(us):
            ax = fig.add_subplot(len(VIEWS), len(us), row * len(us) + col + 1, projection="3d")
            draw(ax, asset, u, elev, azim, half, centre)
            ax.set_title(f"u = {u:g}   gap {float(grippers.gap_at(asset, u)) * 1e3:.1f} mm\n{label}", fontsize=9)
    fig.suptitle(
        f"{name}: {asset.num_links} links, {len(asset.faces)} triangles, opening {asset.opening_m * 1e3:.1f} mm. "
        "Tool frame: x red (closing), y green, z blue (approach); width of a panel "
        f"{2 * half * 1e3:.0f} mm",
        fontsize=10,
    )
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.93, wspace=0, hspace=0.06)
    fig.savefig(out_dir / f"{name}.png")
    plt.close(fig)


def render_overview(names, out_dir):
    assets = [grippers.load(n) for n in names]
    half = max(extent(a)[1] for a in assets)
    fig = plt.figure(figsize=(3.0 * len(assets), 6.4), dpi=110)
    for col, asset in enumerate(assets):
        centre, _ = extent(asset)
        for row, u in enumerate((0.0, 1.0)):
            ax = fig.add_subplot(2, len(assets), row * len(assets) + col + 1, projection="3d")
            draw(ax, asset, u, 22.0, -55.0, half, centre)
            ax.set_title(f"{asset.name}\nu = {u:g}" if row == 0 else f"u = {u:g}", fontsize=9)
    fig.suptitle(f"All grippers at one scale (panel width {2 * half * 1e3:.0f} mm), drawn in their tool frames (z up)", fontsize=10)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9, wspace=0, hspace=0.02)
    fig.savefig(out_dir / "all.png")
    plt.close(fig)


def main(argv):
    out_dir = grippers.ASSET_DIR / "preview"
    out_dir.mkdir(exist_ok=True)
    selected = argv[1:] or grippers.names()
    for name in selected:
        render_sheet(name, out_dir)
        print("rendered", out_dir / f"{name}.png")
    if not argv[1:]:
        render_overview(selected, out_dir)
        print("rendered", out_dir / "all.png")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
