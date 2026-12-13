"""Summary of the new data set for the review page: baseline numbers, sampling table, open items.

Reads ``raw/v2/<name>/index.json`` of ``rollout_v2.py`` (names ``old``, ``body``, ``unit``) and writes
``site/data/v2_summary.json``. It also draws the figure of random cloth pieces and copies the gripper preview.
"""

import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import IMG, REVIEW, TRAINING, load_training_config, write_json
from leco._src.data import solids
from leco._src.data.meshing import OUTLINES, random_piece

RAW = REVIEW / "raw" / "v2"


def baseline(label, episodes):
    """Residual in edge lengths: the median over the steps of an episode, then the median over the episodes."""
    measured = [e for e in episodes if e["steps"]]
    return {
        "label": label, "episodes": len(episodes),
        "finished": sum(e["end"] == "completed" for e in episodes) / max(len(episodes), 1),
        "relative": float(np.median([np.median([s["relative_p50"] for s in e["steps"]]) for e in measured])),
        "relative95": float(np.median([np.median([s["relative_p95"] for s in e["steps"]]) for e in measured])),
    }


def pieces_figure(path, seed=1):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.4))
    for k, ax in enumerate(axes.flat):
        piece = random_piece(rng, outline=OUTLINES[k % 5])
        ax.triplot(piece.vertices[:, 0], piece.vertices[:, 1], piece.faces, lw=0.35, color="#257de0")
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{piece.outline}: {len(piece.vertices)} vertices", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=80, facecolor="white")
    plt.close(fig)


def main():
    config, _ = load_training_config(TRAINING / "configs" / "deformable_v2.yaml")
    data, train = config.data, config.train
    # The numbers come from the fixed scene sets (the first N scenes drawn), the same sets as compare_weights.py.
    # The runs "old", "body", "unit" only give the videos: they stop at the first N episodes to end, which
    # counts the episodes that diverge early too often.
    runs = {}
    for name in ("old", "body", "unit"):
        for folder in (f"{name}__shipped", name):
            if (RAW / folder / "index.json").exists():
                runs[name] = list(json.loads((RAW / folder / "index.json").read_text())["episodes"].values())
                break
    rows = []
    if "old" in runs:
        rows.append(baseline("Current data (old recipe)", runs["old"]))
    if "body" in runs:
        rows.append(baseline("v2: cloth on body", runs["body"]))
    for family, label in (("drop", "v2: drop, stack, slide"), ("clamp", "v2: clamp"), ("push", "v2: push"), ("solid", "v2: solids")):
        episodes = [e for e in runs.get("unit", []) if e["scene"]["family"] == family]
        if episodes:
            rows.append(baseline(label, episodes))
    gripper_root = TRAINING / "assets" / "grippers"
    names = sorted(p.stem for p in gripper_root.glob("*.npz"))
    library = solids.load_library(data.tet_root, data.unit_test_max_degree)
    every = solids.load_library(data.tet_root)
    low, high = train.stiffness_number_range
    sampling = [
        ("Membrane stiffness number S", f"{low:g} to {high:g}, log-uniform",
         "S = tri_ke h^2 / (density L^2). Soft end: strain under own weight at most 1. Stiff end: S x start strain at most 10."),
        ("Bending stiffness number", f"{train.bending_number_min:g} to S, log-uniform", "edge_ke h^2 / (density L^3)"),
        ("Poisson ratio", f"cloth {train.poisson_range[0]:g} to {train.poisson_range[1]:g}; solids 0.2 to 0.49", "uniform"),
        ("Solid stiffness number", f"{data.unit_test_tet_stiffness_range[0]:g} to {data.unit_test_tet_stiffness_range[1]:g}, log-uniform",
         "S = E h^2 / (density L^2); density 100 to 1500 kg/m^3, mass at most 1.5 kg; strain under own weight at most 0.3"),
        ("Solid element size", "mean edge at least 8 mm", "the solid grows until its elements are larger than the 2 mm contact radius"),
        ("Damping, as kd / ke", "; ".join(f"{name} {bounds[0] * scale:g} to {bounds[1] * scale:g}" for name, bounds, scale in (
            ("tri_kd / tri_ke", train.damping_time_range, 0.5),
            ("edge_kd / edge_ke", train.bending_damping_time_range or train.damping_time_range, 1.0),
            ("solids k_damp / k_mu", data.unit_test_tet_damping_time_range, 0.5))) + ", log-uniform",
         f"{train.damping_probability:.0%} of the episodes. The damped number, stiffness number x time / h, is at most "
         f"{train.damped_number_max:g} for cloth and {data.unit_test_tet_damped_number_max:g} for solids"),
        ("Friction", f"collider {train.material_ranges['friction_coefficient'][0]:g} to {train.material_ranges['friction_coefficient'][1]:g}; "
                     f"cloth-cloth {train.cloth_friction_range[0]:g} to {train.cloth_friction_range[1]:g}", "two separate draws per episode"),
        ("Time step", ", ".join(f"1/{30 * n} s" for n in train.timestep_subdivisions), "one per episode"),
        ("Share of unit tests", f"{data.unit_test_probability:.0%}", "the rest is cloth on body"),
    ]
    missing = [
        "Stitching (seams as a random option in both categories).",
        "Plasticity. The inference solver has no plasticity yet; both sides need the same new code.",
        "Friction per contact pair. Now: one value for all colliders and one for cloth-cloth, per episode.",
        "One cloth material per scene. Pieces of one scene share it; each solid has its own.",
        "Grippers on the garment-on-body scenes.",
        "Held-out evaluation on the 45 collision-fidelity cases.",
        f"{len(every) - len(library)} of the {len(every)} Gaia tet meshes are not used: a vertex with more than "
        f"{data.unit_test_max_degree} edges makes the network kernel about 15 times slower.",
        "Contact radius and contact stiffness are still fixed (2 mm, 1000 N/m).",
    ]
    IMG.mkdir(parents=True, exist_ok=True)
    pieces_figure(IMG / "v2_pieces.png")
    shutil.copyfile(gripper_root / "preview" / "all.png", IMG / "v2_grippers.png")
    write_json("v2_summary.json", {
        "baseline": rows, "grippers": len(names), "gripper_names": [n.replace("_", " ") for n in names],
        "tet_meshes": len(library), "tet_names": [name for name, _, _ in library],
        "tet_excluded": sorted({n for n, _, _ in every} - {n for n, _, _ in library}),
        "sampling": sampling, "missing": missing,
    })


if __name__ == "__main__":
    main()
