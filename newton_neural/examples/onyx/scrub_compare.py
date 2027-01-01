# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fixed orthographic view of two brush and SPH caches, at native frame rate."""

import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np
from demo_clock import FPS
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

START = 10 * FPS
END = 16 * FPS
LEVEL = 0.360
WIDTH, HEIGHT = 1920, 1080
SCALE = 1980.0
WHITE = "#f1f8f6"
MUTED = "#9cb8b9"
CYAN = "#7bddf8"


def trajectory(path):
    with np.load(path) as d:
        assert d["fps"] == FPS and len(d["pos"]) == END + 1
        p = d["pos"][START:END]
        water = p[:, int(d["first"]) :]
        bristles = p[:, : int(d["n"])].reshape(len(p), -1, 7, 3)
        q = d["body"][START:END]
        axes = Rotation.from_quat(q[:, 3:]).as_matrix()[:, :, 2]
        return {
            "water": water,
            "bristles": bristles,
            "head": q[:, :3] - axes * d["com"],
            "axes": axes,
            "hand": d["hand"],
            "hz": int(d["hz"]),
        }


def run(args):
    a, b = trajectory(args.before), trajectory(args.after)
    np.testing.assert_allclose(a["hand"], b["hand"])
    assert a["hz"] == b["hz"] == 600
    assert a["water"].shape == b["water"].shape
    face = {k: ImageFont.truetype(str(args.font), k) for k in (22, 24, 26, 28, 34, 41, 46)}
    base = Image.new("RGB", (WIDTH, HEIGHT), "#0d191e")
    pen = ImageDraw.Draw(base)
    pen.text((60, 44), "水与刷毛", font=face[46], fill=WHITE)
    pen.text(
        (300, 63),
        "NeDO    /    SPH    +    ELASTIC BRISTLES",
        font=face[24],
        fill=MUTED,
    )
    centers = (499, 1421)

    def xy(p, c):
        return np.stack((c + SCALE * p[..., 0], 906 - SCALE * (p[..., 2] - 0.235)), axis=-1).round().astype(int)

    for c, title in zip(centers, ("原版", "调整后"), strict=True):
        pen.rounded_rectangle((c - 439, 148, c + 439, 963), 22, fill="#14272d", outline="#2a4248", width=2)
        pen.text((c - 403, 180), title, font=face[34], fill=WHITE)
        pen.text((c + 263, 194), "虚线上方粒子数", font=face[22], anchor="ra", fill=MUTED)
        pen.line((c - 402, 250, c + 402, 250), fill="#29444a", width=2)
        for z in (0.25, 0.3, 0.35, 0.4, 0.45, 0.5):
            y = int(906 - SCALE * (z - 0.235))
            pen.line((c - 403, y, c + 403, y), fill="#20363c")
        wall = np.array(
            [
                [-0.202, 0, 0.418],
                [-0.161, 0, 0.418],
                [-0.055, 0, 0.235],
                [0.055, 0, 0.235],
                [0.161, 0, 0.418],
                [0.202, 0, 0.418],
            ]
        )
        pen.line(list(map(tuple, xy(wall, c))), fill="#88a4a8", width=6, joint="curve")
        line = int(906 - SCALE * (LEVEL - 0.235))
        for x in range(c - 401, c + 400, 19):
            pen.line((x, line, x + 10, line), fill="#85abac", width=2)
        pen.line((c - 399, 908, c - 300, 908), fill=MUTED, width=3)
        pen.text((c - 349, 890), "50 mm", font=face[22], anchor="ms", fill=MUTED)
    pen.text(
        (62, 992),
        f"蓝点为全部 {a['water'].shape[1]:,} 个水粒子　　金线为 120 束刷毛的中心线",
        font=face[26],
        fill=WHITE,
    )
    pen.text(
        (1860, 992),
        "虚线距盆底 125 mm　　固定侧视投影",
        font=face[26],
        fill=MUTED,
        anchor="ra",
    )

    def frame(i):
        image = base.copy()
        draw = ImageDraw.Draw(image, "RGBA")
        draw.text(
            (1860, 47),
            f"{(START + i) / FPS:05.2f} s",
            font=face[41],
            fill=WHITE,
            anchor="ra",
        )
        for c, d in zip(centers, (a, b), strict=True):
            pts = d["water"][i]
            count = int(np.sum(pts[:, 2] > LEVEL))
            draw.text((c + 400, 169), str(count), font=face[46], fill=CYAN, anchor="ra")
            head = d["head"][i]
            axis = d["axes"][i]
            shaft = np.array([head, head + axis * (0.546 - head[2]) / axis[2]])
            draw.line(list(map(tuple, xy(shaft, c))), fill="#b1c6c9", width=28)
            x, y = xy(head, c)
            draw.ellipse((x - 34, y - 34, x + 34, y + 34), fill="#c9d6d3")
            for line in xy(d["bristles"][i], c):
                draw.line(
                    list(map(tuple, line)),
                    fill=(255, 200, 112, 166),
                    width=3,
                    joint="curve",
                )
            for x, y in xy(pts, c).tolist():
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(92, 202, 249, 195))
        return image

    if args.still:
        frame(args.still - START).save(args.output)
        return
    command = [
        ff.get_ffmpeg_exe(),
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-threads",
        "10",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i in range(END - START):
            proc.stdin.write(frame(i).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Could not encode the comparison")
    # Store counts from the exact two arrays used for the side-by-side video.
    counts = {
        tag: np.sum(cache["water"][..., 2] > LEVEL, axis=1).tolist() for tag, cache in (("before", a), ("after", b))
    }
    args.output.with_suffix(".json").write_text(json.dumps(counts))
    assert ff.count_frames_and_secs(str(args.output)) == (END - START, 6.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("before", "after", "font", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--still", type=int)
    run(parser.parse_args())
