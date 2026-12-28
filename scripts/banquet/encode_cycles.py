"""Assemble the Cycles shot sequences in recorded frame order."""

import argparse
import subprocess
from pathlib import Path

import imageio_ffmpeg

ROOT = Path("data/banquet/noel")
CUTS = {
    "film": [("wide", 11, 124), ("hand", 0, 87), ("detail", 10, 75)],
    "control": [("wide", 11, 124)],
}


def encode(job, output):
    paths = [ROOT / job / f"{view}-{i:03}.png" for view, start, end in CUTS[job] for i in range(start, end + 1)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-y",
        "-f",
        "image2pipe",
        "-framerate",
        "24",
        "-c:v",
        "png",
        "-i",
        "-",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "15",
        "-threads",
        "10",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for path in paths:
            proc.stdin.write(path.read_bytes())
        proc.stdin.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(output))
    if frames != len(paths):
        raise ValueError(f"{output} contains {frames} frames, expected {len(paths)}")
    print(f"{output}  {frames} frames  {seconds:.2f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=CUTS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    encode(args.job, args.output)
