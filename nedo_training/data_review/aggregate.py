"""Turn the raw replay into the numbers that the site shows.

Reads ``raw/<tag>.npz`` and ``site/data/assets.json``. Writes ``site/data/replay.json``.
CPU only.
"""

import argparse
import json
import math
from collections import Counter, defaultdict

import numpy as np

from common import DATA, DATASETS, EXAMPLE_CONFIGS, REVIEW, histogram, summary, write_json

H = 1.0 / 300.0  # the one time step of the training [s]


def by_frame(frames, values, limit=128):
    """Median and quartiles of a per-step value against the step index inside the episode."""
    rows = []
    for frame in range(limit):
        chosen = values[frames == frame]
        if len(chosen) < 5:
            continue
        rows.append({"frame": frame, "n": int(len(chosen)), "p25": float(np.percentile(chosen, 25)),
                     "p50": float(np.percentile(chosen, 50)), "p75": float(np.percentile(chosen, 75)),
                     "p95": float(np.percentile(chosen, 95))})
    return rows


def pooled(counts, edges):
    """A pooled histogram: counts[0] is below the first edge, counts[-1] above the last."""
    counts = np.asarray(counts, dtype=np.int64)
    return {"edges": np.asarray(edges).tolist(), "counts": counts[1:-1].tolist(),
            "below": int(counts[0]), "above": int(counts[-1]), "total": int(counts.sum())}


def pooled_fraction(hist, low=None, high=None):
    edges, counts = np.asarray(hist["edges"]), np.asarray(hist["counts"])
    total = hist["total"]
    result = 0
    if low is not None:
        result += hist["below"] + counts[edges[1:] <= low].sum()
    if high is not None:
        result += hist["above"] + counts[edges[:-1] >= high].sum()
    return float(result / total)


def evaluation_scenes():
    """Normalized membrane stiffness of the evaluation scenes, from their configs and meshes."""
    scenes = []
    # The five benchmark sequences: material from leco-equivariant/examples/configs/<name>.yaml (read-only).
    import yaml
    for name in ("cc_05_06", "cc_05_08", "cc_05_16", "dlayers_00396", "dlayers_00756"):
        path = None if EXAMPLE_CONFIGS is None else EXAMPLE_CONFIGS / f"{name}.yaml"
        if path is None or not path.exists():
            continue
        config = yaml.safe_load(path.read_text())
        material, physics = config.get("material", {}), config.get("physics", {})
        with np.load(DATASETS / "examples-data" / name / "garment/geometry.npz") as g:
            rest, triangles = g["rest"], g["triangles"]
        edges = np.unique(np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])), 1), axis=0)
        length = float(np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=-1).mean())
        h = float(physics.get("timestep", H))
        scenes.append({
            "name": name, "kind": "cloth benchmark sequence", "status": "evaluation",
            "source": f"leco-equivariant/examples/configs/{name}.yaml",
            "tri_ke": material.get("tri_ke"), "tri_ka": material.get("tri_ka"), "edge_ke": material.get("edge_ke"),
            "density": material.get("density"), "friction": material.get("friction_coefficient"),
            "cloth_friction": physics.get("cloth_friction_coefficient"),
            "body_contact_radius": physics.get("body_contact_radius"),
            "body_contact_stiffness": physics.get("body_contact_stiffness"),
            "iterations": config.get("solver", {}).get("iterations"),
            "timestep": h, "mean_edge": length, "vertices": int(len(rest)),
            "S": material["tri_ke"] * h * h / (material["density"] * length * length),
        })
    # The Newton examples of this repository: values read from newton_neural/examples/*.py.
    cloth = {"tri_ke": 10.0, "tri_ka": 20.0, "edge_ke": 1e-3, "density": 0.2}
    for name, cell, extra in (("nedo_cloth_hang", 0.64 / 32, {"contact": "none", "pinned": "left edge"}),
                              ("nedo_cloth_sphere", 0.0125, {"contact": "sphere and ground, mu 0.5"}),
                              ("nedo_cloth_on_boxes", None, {"contact": "boxes, ball and ground, mu 0.5"})):
        entry = {"name": name, "kind": "cloth example (Newton)", "status": "evaluation",
                 "source": f"newton_neural/examples/example_{name}.py", **cloth, "timestep": H, **extra}
        if cell is not None:
            # A grid cell has two triangles: edges of length cell and cell * sqrt(2); the mean of the three.
            length = cell * (2 + math.sqrt(2)) / 3
            entry.update(mean_edge=length, S=cloth["tri_ke"] * H * H / (cloth["density"] * length * length))
        scenes.append(entry)
    for name, young, density, cell, dt in (("nedo_tet_drop (soft block)", 3.0e4, 600.0, 0.025, None),
                                           ("nedo_tet_drop (stiff block)", 6.0e5, 600.0, 0.025, None),
                                           ("nedo_grasp (tet cube)", 1.5e5, 300.0, 0.02, None),
                                           ("squishy ball 10 kPa (study)", 1.0e4, 1000.0, None, H),
                                           ("squishy ball 100 kPa (study)", 1.0e5, 1000.0, None, H)):
        entry = {"name": name, "kind": "tet body", "status": "evaluation", "young": young, "density": density,
                 "cell": cell}
        if cell is not None:
            entry["S_volume_formula"] = "E h^2 / (rho L^2), h = 1/300 s assumed"
            entry["S"] = young * H * H / (density * cell * cell)
        scenes.append(entry)
    return scenes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="replay")
    args = parser.parse_args()
    raw = np.load(REVIEW / "raw" / f"{args.tag}.npz")
    meta = json.loads(str(raw["meta"]))
    episodes = json.loads(str(raw["episodes_json"]))
    step = {key[5:]: raw[key] for key in raw.files if key.startswith("step_")}
    assets = json.loads((DATA / "assets.json").read_text())
    config = assets["config"]
    ranges = config["train"]["material_ranges"]
    n_steps = len(step["episode"])
    finished = [e for e in episodes if e["end"] != "running"]

    # ---- what the sampler drew
    garment_names = [g["name"] for g in assets["garments"]]
    episode_garment = np.array([e["garment"] for e in episodes])
    step_garment = episode_garment[step["episode"]]
    step_vertices = np.array([e["vertices"] for e in episodes])[step["episode"]]
    garments = []
    for name in garment_names:
        mask, own = step_garment == name, [e for e in episodes if e["garment"] == name]
        row = {"garment": name, "episodes": len(own), "steps": int(mask.sum()),
               "vertex_step_share": float(step_vertices[mask].sum() / step_vertices.sum())}
        if own:
            row.update(start_ratio_p99_median=float(np.median([e["start_ratio_p99"] for e in own])),
                       start_ratio_max_median=float(np.median([e["start_ratio_max"] for e in own])),
                       start_frac_gt_1p1_median=float(np.median([e["start_ratio_frac_gt_1p1"] for e in own])),
                       start_penetrating_median=float(np.median([e["start_clear_frac_lt_0"] for e in own])),
                       start_clear_min_median_mm=float(np.median([e["start_clear_min"] for e in own]) * 1000),
                       bad_edge_resets=sum(e["end"] == "bad_edges" for e in own))
        if mask.any():
            row.update(body_active_median=float(np.median(step["body_active_frac"][mask])),
                       cloth_active_median=float(np.median(step["cloth_active_frac"][mask])),
                       ratio_p99_median=float(np.median(step["ratio_p99"][mask])),
                       clear_min_p5_mm=float(np.percentile(step["clear_min"][mask], 5) * 1000),
                       penetrating_median=float(np.median(step["clear_frac_lt_0"][mask])))
        garments.append(row)

    materials = {}
    for name, bounds in ranges.items():
        values = np.array([e[f"mat_{name}"] for e in episodes])
        log = name in config["train"]["material_log_uniform"]
        materials[name] = {"range": bounds, "log_uniform": log, "summary": summary(values, (0, 5, 50, 95, 100)),
                           "histogram": histogram(values, 20, log=log, range=bounds)}

    # ---- normalized stiffness of each episode (the number that the wide config comments use)
    density = np.array([e["mat_density"] for e in episodes])
    edge = np.array([e["mean_edge"] for e in episodes])
    membrane = np.array([e["mat_tri_ke"] for e in episodes]) * H * H / (density * edge ** 2)
    area_stiff = np.array([e["mat_tri_ka"] for e in episodes]) * H * H / (density * edge ** 2)
    bending = np.array([e["mat_edge_ke"] for e in episodes]) * H * H / (density * edge ** 3)
    contact = meta["body_contact_stiffness"] * H * H / (density * edge ** 2 * math.sqrt(3) / 2)
    # The corners of the configured box, over the garment set: what any sample can reach.
    lengths = [g["edge_length_m"]["mean"] for g in assets["garments"]]
    box = {"membrane": [ranges["tri_ke"][0] * H * H / (ranges["density"][1] * max(lengths) ** 2),
                        ranges["tri_ke"][1] * H * H / (ranges["density"][0] * min(lengths) ** 2)]}
    normalized = {
        "formula": "S = stiffness * h^2 / (area density * L^2); h = 1/300 s; L = mean rest edge length of the garment",
        "membrane": {"summary": summary(membrane), "histogram": histogram(membrane, 30, log=True), "box": box["membrane"]},
        "area": {"summary": summary(area_stiff)},
        "bending": {"summary": summary(bending), "note": "edge_ke * h^2 / (density * L^3)"},
        "contact": {"summary": summary(contact), "note": "contact stiffness * h^2 / vertex mass, vertex mass = density * L^2 * sqrt(3)/2"},
        "evaluation": evaluation_scenes(),
    }

    # ---- episode structure
    horizon_counts = Counter(e["horizon"] for e in episodes)
    end_counts = Counter(e["end"] for e in episodes)
    episode = {
        "count": len(episodes), "finished": len(finished),
        "horizon": {str(k): v for k, v in sorted(horizon_counts.items())},
        "iterations": {str(k): v for k, v in sorted(Counter(e["iterations"] for e in episodes).items())},
        "end": dict(end_counts),
        "gender": dict(Counter(e["gender"] for e in episodes)),
        "steps_done": summary([e["steps_done"] for e in finished], (0, 25, 50, 75, 100)),
        "seconds_simulated": float(n_steps * H),
        "start_frame": summary([e["start_frame"] for e in episodes], (0, 50, 100)),
        "motions_seen": len({e["motion"] for e in episodes}),
        "betas": summary(np.array([e["betas"] for e in episodes]).ravel(), (0, 50, 100)),
        "betas_norm": summary(np.linalg.norm(np.array([e["betas"] for e in episodes]), axis=1), (0, 50, 100)),
        "step_share_by_horizon": {str(h): float(np.mean(np.array([e["horizon"] for e in episodes])[step["episode"]] == h))
                                  for h in sorted(horizon_counts)},
    }

    # ---- stretch
    hist_start = pooled(raw["hist_ratio_start"], raw["edges_ratio"])
    hist_step = pooled(raw["hist_ratio_step"], raw["edges_ratio"])
    stretch = {
        "start_hist": hist_start, "step_hist": hist_step,
        "start": {"edges_gt_1p1": pooled_fraction(hist_start, high=1.1), "edges_gt_1p5": pooled_fraction(hist_start, high=1.5),
                  "edges_gt_2": pooled_fraction(hist_start, high=2.0), "edges_gt_4": pooled_fraction(hist_start, high=4.0),
                  "edges_lt_0p9": pooled_fraction(hist_start, low=0.9), "edges_lt_0p5": pooled_fraction(hist_start, low=0.5),
                  "episode_p99": summary([e["start_ratio_p99"] for e in episodes]),
                  "episode_max": summary([e["start_ratio_max"] for e in episodes])},
        "step": {"edges_gt_1p1": pooled_fraction(hist_step, high=1.1), "edges_gt_1p5": pooled_fraction(hist_step, high=1.5),
                 "edges_gt_2": pooled_fraction(hist_step, high=2.0), "edges_gt_4": pooled_fraction(hist_step, high=4.0),
                 "edges_lt_0p9": pooled_fraction(hist_step, low=0.9), "edges_lt_0p5": pooled_fraction(hist_step, low=0.5),
                 "p99": summary(step["ratio_p99"]), "max": summary(step["ratio_max"]),
                 "steps_with_any_edge_gt_4": float(np.mean(step["ratio_max"] > 4)),
                 "steps_with_p99_gt_1p5": float(np.mean(step["ratio_p99"] > 1.5))},
        "p99_by_frame": by_frame(step["frame"], step["ratio_p99"]),
        "frac_gt_1p1_by_frame": by_frame(step["frame"], step["ratio_frac_gt_1p1"]),
        "speed_rms_by_frame": by_frame(step["frame"], step["speed_rms"]),
        "speed": {"rms": summary(step["speed_rms"]), "max": summary(step["speed_max"]),
                  "body_max": summary(step["body_speed_max"]),
                  "hist": pooled(raw["hist_speed"], raw["edges_speed"])},
        "guard": {"max_edge_ratio": config["train"]["max_edge_ratio"],
                  "max_bad_edge_fraction": config["train"]["max_bad_edge_fraction"],
                  "bad_edge_resets": end_counts.get("bad_edges", 0), "nonfinite_resets": end_counts.get("rejected_nonfinite", 0)},
    }

    # ---- contact
    radius = config["physics"]["body_contact_radius"]
    clear_start = pooled(raw["hist_clear_start"], raw["edges_clear"])
    clear_step = pooled(raw["hist_clear_step"], raw["edges_clear"])
    energy_names = [k[2:] for k in step if k.startswith("E_")]
    positive = {name: float(np.mean(step[f"E_{name}"] > 0)) for name in energy_names}
    contact = {
        "radius_m": radius,
        "body": {
            "steps_with_contact": float(np.mean(step["body_active_frac"] > 0)),
            "active_frac": summary(step["body_active_frac"]),
            "active_frac_hist": histogram(step["body_active_frac"], 25, range=(0, 1)),
            "force_max_N": summary(step["body_force_max"]),
            "force_sum_over_weight": summary(step["body_force_sum"] / step["weight"]),
            "vertex_force_hist": pooled(raw["hist_body_force"], raw["edges_force"]),
            "clear_start_hist": clear_start, "clear_step_hist": clear_step,
            "vertices_within_radius_start": pooled_fraction(clear_start, low=radius),
            "vertices_within_radius_step": pooled_fraction(clear_step, low=radius),
            "vertices_penetrating_start": pooled_fraction(clear_start, low=0.0),
            "vertices_penetrating_step": pooled_fraction(clear_step, low=0.0),
            "vertices_deeper_5mm_start": pooled_fraction(clear_start, low=-0.005),
            "vertices_deeper_5mm_step": pooled_fraction(clear_step, low=-0.005),
            "vertices_farther_1cm_step": pooled_fraction(clear_step, high=0.01),
            "vertices_farther_5cm_step": pooled_fraction(clear_step, high=0.05),
            "clear_min_mm": summary(step["clear_min"] * 1000),
            "steps_with_penetration": float(np.mean(step["clear_frac_lt_0"] > 0)),
            "steps_with_penetration_deeper_5mm": float(np.mean(step["clear_frac_lt_m5mm"] > 0)),
            "penetrating_frac": summary(step["clear_frac_lt_0"]),
            "active_by_frame": by_frame(step["frame"], step["body_active_frac"]),
            "penetrating_by_frame": by_frame(step["frame"], step["clear_frac_lt_0"]),
            "start_penetrating": summary([e["start_clear_frac_lt_0"] for e in episodes]),
            "start_clear_min_mm": summary(np.array([e["start_clear_min"] for e in episodes]) * 1000),
        },
        "cloth": {
            "steps_with_contact": float(np.mean(step["cloth_active_frac"] > 0)),
            "active_frac": summary(step["cloth_active_frac"]),
            "active_frac_hist": histogram(step["cloth_active_frac"], 25, range=(0, 0.5)),
            "force_max_N": summary(step["cloth_force_max"]),
            "vertex_force_hist": pooled(raw["hist_cloth_force"], raw["edges_force"]),
            "candidates_vt": summary(step["cloth_candidates_vt"]), "candidates_ee": summary(step["cloth_candidates_ee"]),
            "active_by_frame": by_frame(step["frame"], step["cloth_active_frac"]),
            "max_pair_load_N": meta["cloth_contact_stiffness"] * config["physics"]["cloth_contact_radius"],
            "steps_force_above_one_pair": float(np.mean(step["cloth_force_max"] > meta["cloth_contact_stiffness"] * config["physics"]["cloth_contact_radius"])),
        },
        "friction": {
            "coefficient": materials["friction_coefficient"],
            "body_ratio_p50": summary(step["body_friction_ratio_p50"][np.isfinite(step["body_friction_ratio_p50"])]),
            "steps_median_at_limit": float(np.mean(step["body_friction_ratio_p50"][np.isfinite(step["body_friction_ratio_p50"])] > 0.99)),
            "body_friction_max_N": summary(step["body_friction_max"]),
            "cloth_friction_max_N": summary(step["cloth_friction_max"]),
            "smoothing_velocity": config["physics"]["friction_smoothing_velocity"],
        },
        "energy_terms_positive_share": positive,
        "energy_median": {name: float(np.median(step[f"E_{name}"])) for name in energy_names},
        "energy_mean": {name: float(np.mean(step[f"E_{name}"])) for name in energy_names},
        "no_contact_steps": float(np.mean((step["body_active_frac"] == 0) & (step["cloth_active_frac"] == 0))),
        "low_contact_steps": float(np.mean((step["body_active_frac"] < 0.01) & (step["cloth_active_frac"] < 0.01))),
    }

    residual = {"rms_N": summary(step["residual_rms"]),
                "by_iterations": {str(k): summary(step["residual_rms"][np.array([e["iterations"] for e in episodes])[step["episode"]] == k], (5, 50, 95))
                                  for k in sorted({e["iterations"] for e in episodes})}}

    # ---- overlap: how often one physical step shows several coverage dimensions together
    flags = {
        "body contact on more than 1% of the vertices": step["body_active_frac"] > 0.01,
        "body contact on more than 30% of the vertices": step["body_active_frac"] > 0.30,
        "self-contact on more than 1% of the vertices": step["cloth_active_frac"] > 0.01,
        "self-contact on more than 10% of the vertices": step["cloth_active_frac"] > 0.10,
        "stretch: 99th percentile edge ratio above 1.2": step["ratio_p99"] > 1.2,
        "stretch: 99th percentile edge ratio above 1.5": step["ratio_p99"] > 1.5,
        "near rest length: 99th percentile edge ratio below 1.05": step["ratio_p99"] < 1.05,
        "some vertex below the body surface": step["clear_frac_lt_0"] > 0,
        "sliding: the median contact vertex is at the friction limit": np.nan_to_num(step["body_friction_ratio_p50"]) > 0.99,
        "slow cloth: RMS speed below 0.1 m/s": step["speed_rms"] < 0.1,
        "fast cloth: RMS speed above 2 m/s": step["speed_rms"] > 2.0,
    }
    names = list(flags)
    overlap = {"names": names, "single": {name: float(flags[name].mean()) for name in names},
               "pairs": [[float((flags[a] & flags[b]).mean()) for b in names] for a in names]}
    three = flags[names[0]] & flags[names[2]] & flags[names[4]]
    overlap["body_and_self_and_stretch"] = float(three.mean())

    payload = {"meta": meta, "physical_steps": n_steps, "episode": episode, "garments": garments, "overlap": overlap,
               "materials": materials, "normalized": normalized, "stretch": stretch, "contact": contact,
               "residual": residual}
    write_json("replay.json", payload)


if __name__ == "__main__":
    main()
