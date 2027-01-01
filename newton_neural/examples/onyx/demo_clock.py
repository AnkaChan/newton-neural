# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fixed physical time steps for the NeDO mechanisms."""

import os

import warp as wp


def rate(default=300):
    value = int(os.getenv("NEDO_HZ", str(default)))
    if value not in (300, 600):
        raise ValueError("NEDO_HZ must be 300 or 600")
    return value


RATE = rate()
FPS = 60


class FrameStepper:
    """Advance exactly one 60 Hz frame, including an odd fifth step at 300 Hz."""

    def __init__(self, step, a, b, hz=RATE):

        if hz not in (300, 600):
            raise ValueError("Choose 300 or 600 physical steps per second")
        self.count = hz // FPS

        def pair():
            step(a, b)
            step(b, a)

        # The first two steps compile and initialize the solver outside capture.
        pair()
        with wp.ScopedCapture() as self.pairs:
            pair()
        with wp.ScopedCapture() as self.tail:
            step(a, b)
            a.assign(b)
        self.warmed = True

    def advance(self):
        self.advance_steps(self.count)

    def advance_steps(self, steps):
        """Include the initial warm-up pair in the first interval, even for preroll."""

        pairs, odd = divmod(steps, 2)
        if pairs < int(self.warmed):
            raise ValueError("Invalid interval for the captured graphs")
        for _ in range(pairs - int(self.warmed)):
            wp.capture_launch(self.pairs.graph)
        self.warmed = False
        if odd:
            wp.capture_launch(self.tail.graph)
