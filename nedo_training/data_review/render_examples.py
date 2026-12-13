"""Render the example states of the replay as images for the site.

Reads ``raw/<tag>_examples.npz`` and writes PNG files to ``site/img`` and the index
``site/data/examples.json``. The cloth colour is the edge length over the rest length
(mean over the edges of a vertex). The body is grey. The images are ray cast with Warp
(orthographic camera, exact visibility), so a cloth that lies 2 mm above the body shows
correctly.
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np
import warp as wp

from common import IMG, REVIEW, write_json

STRETCH = colors.TwoSlopeNorm(vmin=0.7, vcenter=1.0, vmax=1.5)
CMAP = matplotlib.colormaps["RdBu_r"]
BODY_COLOR = np.array([0.80, 0.80, 0.82])
# SMPL vertex ids: nose tip and the two ears. They give the direction the body faces.
NOSE, EAR_RIGHT, EAR_LEFT = 332, 4071, 583
UP = np.array([0.0, 1.0, 0.0])


@wp.kernel
def cast(mesh: wp.uint64, origin: wp.vec3, right: wp.vec3, up: wp.vec3, forward: wp.vec3,
         width: int, height: int, extent: float, face: wp.array[int], depth: wp.array[float]):
    pixel = wp.tid()
    column, row = pixel % width, pixel // width
    u = (float(column) + 0.5) / float(width) - 0.5
    v = 0.5 - (float(row) + 0.5) / float(height)
    start = origin + right * (u * extent * float(width) / float(height)) + up * (v * extent)
    hit = wp.mesh_query_ray(mesh, start, forward, 1.0e3)
    face[pixel] = -1
    if hit.result:
        face[pixel] = hit.face
        depth[pixel] = hit.t


def vertex_stretch(count, edges, ratio):
    total = np.zeros(count)
    degree = np.zeros(count)
    for column in range(2):
        np.add.at(total, edges[:, column], ratio)
        np.add.at(degree, edges[:, column], 1)
    return total / degree.clip(1)


def facing(body):
    direction = body[NOSE] - 0.5 * (body[EAR_RIGHT] + body[EAR_LEFT])
    direction = direction - direction @ UP * UP
    return direction / np.linalg.norm(direction)


def render(state, *, back, device, height=560, width=420, samples=2, yaw=25.0, pitch=8.0):
    """One RGB image [height, width, 3] of the cloth on the body."""
    cloth, body = state["positions"].astype(np.float32), state["body"].astype(np.float32)
    vertices = np.concatenate((cloth, body))
    faces = np.concatenate((state["faces"], state["body_faces"] + len(cloth))).astype(np.int32)
    stretch = vertex_stretch(len(cloth), state["edges"], state["rest_edge_ratio"])
    face_colors = np.concatenate((CMAP(STRETCH(stretch[state["faces"]].mean(-1)))[:, :3],
                                  np.tile(BODY_COLOR, (len(state["body_faces"]), 1))))
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True).clip(1e-12)

    front = facing(body) * (-1.0 if back else 1.0)
    side = np.cross(UP, front)
    angle, tilt = np.radians(yaw), np.radians(pitch)
    toward = np.cos(tilt) * (np.cos(angle) * front + np.sin(angle) * side) + np.sin(tilt) * UP  # scene to camera
    forward = -toward
    right = np.cross(forward, UP)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    centre = 0.5 * (vertices.min(0) + vertices.max(0))
    # The cloth sets the frame; keep some of the body around it.
    cloth_centre = 0.5 * (cloth.min(0) + cloth.max(0))
    reach = np.abs((cloth - cloth_centre) @ np.stack((right, up), -1)).max(0)
    extent = 2.0 * max(reach[1], reach[0] * height / width) * 1.25
    extent = float(np.clip(extent, 0.6, 2.2))
    origin = cloth_centre + toward * 10.0
    w, h = width * samples, height * samples
    mesh = wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device=device),
                   indices=wp.array(faces.flatten(), dtype=int, device=device))
    face = wp.zeros(w * h, dtype=int, device=device)
    depth = wp.zeros(w * h, dtype=float, device=device)
    wp.launch(cast, w * h, inputs=[mesh.id, wp.vec3(*origin), wp.vec3(*right), wp.vec3(*up), wp.vec3(*forward),
                                   w, h, extent, face, depth], device=device)
    ids = face.numpy()
    image = np.ones((w * h, 3))
    hit = ids >= 0
    light = toward * 0.8 + up * 0.5 + right * 0.35
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(normals[ids[hit]] @ light)
    image[hit] = face_colors[ids[hit]] * shade[:, None]
    image = image.reshape(h, w, 3).reshape(height, samples, width, samples, 3).mean((1, 3))
    del centre
    return image.clip(0, 1)


def figure(panels, titles, path):
    fig, axes = plt.subplots(1, len(panels), figsize=(2.9 * len(panels), 4.35), dpi=110)
    for axis, image, title in zip(np.atleast_1d(axes), panels, titles):
        axis.imshow(image)
        axis.set_axis_off()
        axis.set_title(title, fontsize=9, pad=3)
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.11, top=0.94, wspace=0.02)
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=STRETCH, cmap=CMAP),
                       cax=fig.add_axes([0.3, 0.06, 0.4, 0.022]), orientation="horizontal")
    bar.set_label("edge length / rest length", fontsize=8, labelpad=1)
    bar.ax.tick_params(labelsize=7)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="replay")
    args = parser.parse_args()
    wp.config.quiet = True
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    raw = np.load(REVIEW / "raw" / f"{args.tag}_examples.npz")
    states = {}
    for key in raw.files:
        name, field = key.split("||")
        states.setdefault(name, {})[field] = raw[key]
    IMG.mkdir(parents=True, exist_ok=True)
    index = {"garments": [], "extremes": []}
    garments = sorted({name.split("::", 1)[1] for name in states if name.startswith("start::")})
    for garment in garments:
        start, end = states[f"start::{garment}"], states.get(f"end::{garment}")
        meta = json.loads(str(start["meta"]))
        slug = garment.replace("/", "_").replace("::", "_")
        steps = meta["num_steps"]
        panels = [render(start, back=False, device=device), render(start, back=True, device=device)]
        titles = ["start state, front", "start state, back"]
        if end is not None:
            panels += [render(end, back=False, device=device), render(end, back=True, device=device)]
            titles += [f"after {steps} steps ({steps / 300:.3f} s), front", f"after {steps} steps, back"]
        figure(panels, titles, IMG / f"garment_{slug}.png")
        ratio = start["rest_edge_ratio"]
        entry = {"garment": garment, "image": f"img/garment_{slug}.png", "motion": meta["motion"],
                 "num_steps": steps, "material": meta["material"], "has_end": end is not None,
                 "start_ratio_p1": float(np.percentile(ratio, 1)), "start_ratio_p99": float(np.percentile(ratio, 99)),
                 "start_ratio_max": float(ratio.max()),
                 "start_clearance_min_mm": float(start["clearance"].min() * 1000)}
        if end is not None:
            entry.update(end_ratio_p99=float(np.percentile(end["rest_edge_ratio"], 99)),
                         end_ratio_max=float(end["rest_edge_ratio"].max()),
                         end_clearance_min_mm=float(end["clearance"].min() * 1000))
        index["garments"].append(entry)
        print("rendered", garment, flush=True)
    for kind in ("stretch", "penetration", "self_contact"):
        state = states.get(f"extreme::{kind}")
        if state is None:
            continue
        meta = json.loads(str(state["meta"]))
        figure([render(state, back=False, device=device), render(state, back=True, device=device)],
               [f"{meta['garment']}, front", "back"], IMG / f"extreme_{kind}.png")
        index["extremes"].append({"kind": kind, "image": f"img/extreme_{kind}.png", "garment": meta["garment"],
                                  "motion": meta["motion"], "frame": meta["frame"], "value": meta["value"],
                                  "num_steps": meta["num_steps"], "material": meta["material"],
                                  "ratio_p99": float(np.percentile(state["rest_edge_ratio"], 99)),
                                  "ratio_max": float(state["rest_edge_ratio"].max()),
                                  "clearance_min_mm": float(state["clearance"].min() * 1000)})
        print("rendered extreme", kind, flush=True)
    write_json("examples.json", index)


if __name__ == "__main__":
    main()
