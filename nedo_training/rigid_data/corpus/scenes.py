# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Construct primitive MJCF models with the same masses, friction and position drives for both trainers."""

import csv
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from ..episodes import SceneTiming


@dataclass(frozen=True)
class Profile:
    dt_min_ms: float
    dt_max_ms: float
    timing: SceneTiming
    windows: int
    mu_min: float
    mu_max: float
    density_min: float
    density_max: float
    kp: float
    kd: float


def profiles():
    with Path(__file__).with_name("profiles.csv").open() as stream:
        result = {}
        for row in csv.DictReader(stream):
            name = row.pop("scene")
            timing = SceneTiming(**{k: float(row.pop(k)) for k in SceneTiming.__annotations__})
            windows = int(row.pop("windows"))
            if name in result:
                raise ValueError(name)
            result[name] = Profile(timing=timing, windows=windows, **{k: float(v) for k, v in row.items()})
        return result


def _vec(values):
    return " ".join(map(str, values))


class Scene:
    """Keep actuator order and initial velocities explicit. Each moving body has one named joint."""

    def __init__(self, name, profile, rng):
        self.name, self.profile, self.rng = name, profile, rng
        self.dt = rng.uniform(profile.dt_min_ms, profile.dt_max_ms) / 1000
        self.mu = rng.uniform(profile.mu_min, profile.mu_max)
        self.density = rng.uniform(profile.density_min, profile.density_max)
        self.gain = rng.uniform(0.75, 1.25)
        self.root = ET.Element("mujoco", model=name)
        ET.SubElement(self.root, "compiler", angle="radian")
        ET.SubElement(
            self.root,
            "option",
            timestep=str(self.dt),
            jacobian="sparse" if name == "pi_dominoes" else "dense",
            cone="pyramidal",
        )
        self.world = ET.SubElement(self.root, "worldbody")
        self.drives = ET.SubElement(self.root, "actuator")
        self.velocity = {}
        self.commands = []
        self.count = 0
        self.geom(self.world, (0, 0, 0.1), kind="plane")

    def geom(self, body, size, pos=(0, 0, 0), kind="box", *, mass=None, mu=None, **attrs):
        if body is not self.world:
            attrs["mass" if mass is not None else "density"] = str(mass if mass is not None else self.density)
        return ET.SubElement(
            body,
            "geom",
            type=kind,
            size=_vec(size),
            pos=_vec(pos),
            friction=str(self.mu if mu is None else mu),
            **attrs,
        )

    def body(self, pos, *, parent=None, velocity=None, axis=None, slide=False, drive=None, limits=None):
        i = self.count
        self.count += 1
        body = ET.SubElement(self.world if parent is None else parent, "body", name=f"b{i}", pos=_vec(pos))
        joint = f"j{i}"
        if axis is None:
            ET.SubElement(body, "freejoint", name=joint)
        else:
            link = ET.SubElement(
                body, "joint", name=joint, type="slide" if slide else "hinge", axis=_vec(axis), armature="0.002"
            )
            if limits is not None:
                link.set("range", _vec(limits))
            if drive is not None:
                ET.SubElement(
                    self.drives,
                    "position",
                    joint=joint,
                    kp=str(self.profile.kp * self.gain),
                    kv=str(self.profile.kd * math.sqrt(self.gain)),
                )
                self.commands.append(drive)
        if velocity is not None:
            self.velocity[joint] = velocity
        return body

    def xml(self):
        return ET.tostring(self.root, encoding="unicode")


def _strike(s):
    r = s.rng
    if s.name == "domino":
        gap = r.uniform(0.038, 0.075)
        for i in range(r.randint(5, 15)):
            s.geom(s.body((gap * i, 0.008 * math.sin(i), 0.08)), (0.011, 0.04, 0.08))
        height = 0.11
    elif s.name == "bowling":
        for i in range(r.randint(2, 4)):
            for j in range(i + 1):
                s.geom(s.body((0.115 * i, 0.115 * (j - i / 2), 0.11)), (0.032, 0.078), kind="capsule")
        height = 0.09
    else:
        for i in range(r.randint(3, 7)):
            for side in (-1, 1):
                body = s.body((r.uniform(-0.006, 0.006), side * 0.055, 0.04 + i * 0.081))
                s.geom(body, (0.08, 0.053, 0.04))
        height = r.uniform(0.12, 0.31)
    ball = s.body((-0.45, r.uniform(-0.04, 0.04), height), velocity=(r.uniform(4, 8), 0, 0, 0, 0, 0))
    s.geom(ball, (0.055,), kind="sphere", mass=r.uniform(0.35, 1.8))


def _scatter(s):
    r = s.rng
    if s.name == "slalom":
        for i in range(5):
            s.geom(s.world, (0.055, 0.08), (i * 0.34, (-1) ** i * r.uniform(0.02, 0.13), 0.08), "cylinder")
        for i in range(r.randint(2, 6)):
            s.geom(
                s.body((-0.3 - i * 0.19, r.uniform(-0.14, 0.14), 0.06), velocity=(r.uniform(1.5, 4), 0, 0, 0, 0, 0)),
                (0.06,),
                kind="sphere",
            )
        return
    for side in (-1, 1):
        s.geom(s.world, (0.28, 0.015, 0.16), (0, side * 0.295, 0.16))
        s.geom(s.world, (0.015, 0.28, 0.16), (side * 0.295, 0, 0.16))
    for i in range(r.randint(6, 18)):
        x, y = i % 3 - 1, i // 3 % 3 - 1
        body = s.body(
            (0.155 * x, 0.155 * y, 0.38 + 0.19 * (i // 9) + r.uniform(0, 0.06)),
            velocity=(r.uniform(-0.45, 0.45), r.uniform(-0.45, 0.45), 0, 0, r.uniform(-5, 5), 0),
        )
        a = r.uniform(0.035, 0.063)
        kind = r.choice(["box", "sphere", "cylinder"])
        s.geom(body, (a,) * {"box": 3, "sphere": 1, "cylinder": 2}[kind], kind=kind)


def _pendulum(s):
    parent = None
    n = s.rng.randint(3, 9)
    span = s.rng.uniform(0.52, 0.94)
    length = span / n
    for i in range(n):
        pos = (0, 0, span + 0.09) if not i else (0, 0, -length)
        parent = s.body(pos, parent=parent, axis=(0, 1, 0), velocity=(s.rng.uniform(3, 6) if not i else 0,))
        s.geom(parent, (0.022, length * 0.32), (0, 0, -length / 2), "capsule")
    s.geom(parent, (0.07,), (0, 0, -length), "sphere", mass=s.rng.uniform(0.6, 1.7))
    s.geom(s.body((-s.rng.uniform(0.15, 0.25), 0, 0.09)), (0.06, 0.065, 0.09))


def _manipulate(s):
    r = s.rng
    speed = r.uniform(0.85, 1.25)

    def ramp(t, delay, duration):
        return min(1, max(0, (t * speed - delay) / duration))

    if s.name == "pinch":
        palm = s.body((0, 0, 0.18), axis=(0, 0, 1), slide=True, drive=lambda t: 0.17 * ramp(t, 0.36, 0.44))
        s.geom(palm, (0.04, 0.115, 0.018), mass=0.45)
        for side in (-1, 1):
            finger = s.body(
                (0, side * 0.09, -0.085),
                parent=palm,
                axis=(0, -side, 0),
                slide=True,
                drive=lambda t: 0.052 * ramp(t, 0.03, 0.23),
            )
            s.geom(finger, (0.028, 0.012, 0.065), mass=0.12)
        s.geom(s.body((0, r.uniform(-0.008, 0.008), 0.05)), (0.035, r.uniform(0.031, 0.039), 0.05))
    elif s.name == "insert":
        gap = r.uniform(0.031, 0.039)
        for side in (-1, 1):
            s.geom(s.world, (0.04, 0.12, 0.055), (side * (gap + 0.04), 0, 0.055))
            s.geom(s.world, (gap, 0.04, 0.055), (0, side * (gap + 0.04), 0.055))
        peg = s.body(
            (r.uniform(-0.012, 0.012), r.uniform(-0.01, 0.01), 0.31),
            axis=(0, 0, -1),
            slide=True,
            drive=lambda t: 0.23 * (ramp(t, 0.08, 0.45) - ramp(t, 0.85, 0.4)),
        )
        s.geom(peg, (0.029, 0.029, 0.09))
    elif s.name == "drawer":
        tray = s.body(
            (0, 0, 0.08),
            axis=(1, 0, 0),
            slide=True,
            limits=(-0.01, 0.38),
            drive=lambda t: 0.43 * (ramp(t, 0, 0.42) - ramp(t, 0.65, 0.38)),
        )
        half = r.uniform(0.15, 0.29)
        s.geom(tray, (half, 0.16, 0.012), mass=0.8)
        for side in (-1, 1):
            s.geom(tray, (0.01, 0.16, 0.05), (side * (half - 0.01), 0, 0.06))
        for i in range(r.randint(1, 3)):
            s.geom(s.body((r.uniform(-0.07, 0.07), (i - 1) * 0.1, 0.136)), (0.044,), kind="sphere")
    elif s.name == "sweep":
        arm = s.body((0, 0, 0.055), axis=(0, 0, 1), drive=lambda t: 1.55 * math.sin(t * speed * 4))
        s.geom(arm, (0.21, 0.022, 0.034), (0.21, 0, 0), mass=0.48)
        for i in range(r.randint(2, 6)):
            a = (i + 1) // 2 * 0.5 if i % 2 else -(i // 2 + 1) * 0.5
            distance = r.uniform(0.25, 0.41)
            s.geom(s.body((distance * math.cos(a), distance * math.sin(a), 0.052)), (0.052,), kind="sphere")
    else:
        hand = s.body((-0.23, 0, 0.075), axis=(1, 0, 0), slide=True, drive=lambda t: 0.72 * ramp(t, 0.04, 0.55))
        s.geom(hand, (0.02, 0.11, 0.055), mass=0.6)
        for i in range(r.randint(1, 4)):
            s.geom(s.body((0.135 * i, r.uniform(-0.09, 0.09), 0.05)), (0.05, 0.05, 0.05))
        s.geom(s.world, (0.02, 0.2, 0.09), (0.78, 0, 0.09))


def _locomotion(s):
    r = s.rng
    omega = 2 * math.pi * r.uniform(1.15, 2.35)
    if s.name == "hopper":
        base = s.body((0, 0, 0.33), velocity=(r.uniform(-0.6, 0.6), 0, 0, 0, 0, 0))
        s.geom(base, (0.085, 0.085, 0.07), mass=r.uniform(1, 2.5))
        foot = s.body(
            (0, 0, -0.27),
            parent=base,
            axis=(0, 0, -1),
            slide=True,
            limits=(-0.13, 0.13),
            drive=lambda t: 0.1 * math.sin(omega * t),
        )
        s.geom(foot, (r.uniform(0.05, 0.12), r.uniform(0.05, 0.1), 0.04), mass=0.3)
    elif s.name == "crawler":
        half = r.uniform(0.05, 0.095)
        parent = s.body((0, 0, 0.041))
        s.geom(parent, (half - 0.005, 0.04, 0.04))
        for i in range(r.randint(3, 9)):
            parent = s.body(
                (half if not i else 2 * half, 0, 0),
                parent=parent,
                axis=(0, 1, 0),
                drive=lambda t, i=i: 0.48 * math.sin(omega * t - i * 1.25),
            )
            s.geom(parent, (half - 0.005, 0.04, 0.04), (half, 0, 0))
    else:
        pairs = 2 if s.name == "quadruped" else 3
        length = r.uniform(0.12, 0.18)
        torso = s.body((0, 0, 2 * length + 0.031))
        s.geom(torso, (0.1 * pairs, 0.095, 0.05), mass=r.uniform(1.2, 3))
        for i in range(pairs):
            for side in (-1, 1):
                phase = math.pi * (i + (side > 0))
                hip = s.body(
                    ((i - (pairs - 1) / 2) * 0.22, 0.14 * side, 0),
                    parent=torso,
                    axis=(0, 1, 0),
                    drive=lambda t, p=phase: 0.35 * math.sin(omega * t + p) - 0.17,
                )
                knee = s.body(
                    (0, 0, -length),
                    parent=hip,
                    axis=(0, 1, 0),
                    limits=(-0.05, 1.25),
                    drive=lambda t, p=phase: 0.15 + 0.8 * max(0, math.cos(omega * t + p)),
                )
                for part in (hip, knee):
                    s.geom(part, (0.026, length / 2), (0, 0, -length / 2), "capsule")
        for i in range(r.randint(0, 4)):
            h = r.uniform(0.006, 0.024)
            s.geom(s.world, (0.08, 0.5, h), (0.48 + i * 0.27, 0, h))


BUILDERS = {
    name: fn
    for fn, names in (
        (_strike, ("domino", "bowling", "tower")),
        (_scatter, ("bin", "slalom")),
        (_pendulum, ("pendulum",)),
        (_manipulate, ("sweep", "push", "pinch", "insert", "drawer")),
        (_locomotion, ("hopper", "quadruped", "hexapod", "crawler")),
    )
    for name in names
}
