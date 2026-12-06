# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example NeIO Demo: one viewer with a panel that selects the rigid scene and the options of ``SolverNeIO``.

The header "NeIO demo" in the left panel of the viewer has these controls:
- Scene: one of the rigid NeIO scenes.
- Initialization: where the iterate starts in a step (``SolverNeIO(initialization=...)``).
- Step scale per: the bodies that share one pair of step scales (``NeIORigid(scale_by=...)``).
- Bodies: the number of free bodies in the scene "Rigid shapes".
- Chain links: the number of links of the chain that falls on these bodies; 0 is no chain.
- Restart: builds the selected scene again.

A change of a control builds the scene and the solver again. Drag a body with the right mouse button.

The network of the package trained with the step scale per world. The values "articulation" and "body" are outside
the training. A free body is an articulation of its own: "articulation" and "body" differ only in a scene with joints.

Success criteria:
- After 120 frames every pose and velocity of the first scene is finite.

Runs:
- `python -m newton_neural.examples neio_demo`
- `python -m newton_neural.examples neio_demo --scene "Rigid pile" --scale-by body`
- `python -m newton_neural.examples neio_demo --viewer null --num-frames 120 --test`
"""

import argparse
import copy
import gc
import importlib
import time
import traceback
from pathlib import Path

import newton
import newton.examples
import newton.viewer
import warp as wp

from newton_neural.examples.neio_scene import INITIALIZATION, SCALE_BY, create_parser

SCENES = {
    "Rigid shapes": "example_neio_rigid_shapes",
    "Rigid pile": "example_neio_rigid_pile",
    "AlphaNIST parts": "example_neio_alphanist_assets",
    "AlphaNIST Franka": "example_neio_alphanist_franka",
    "Box stack": "example_neio_box_stack",
    "Rigid chain": "example_neio_rigid_chain",
}
"""Label of each scene in the panel and the module of its ``Example``."""

COUNT_SCENE = "Rigid shapes"
"""The scene that the control "Bodies" applies to."""

COUNT_MAX = 90
LINKS_MAX = 12


class Example:
    """Holds one scene example; builds it again when a control of the panel changes."""

    live: "Example | None" = None
    """The demo that the panel controls. The reset of the viewer makes a new ``Example`` with the start arguments;
    the new one takes the selections of this one, and the one panel of the viewer then controls the new one."""

    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        self.viewer = viewer
        self.args = args
        last = Example.live if Example.live is not None and Example.live.viewer is viewer else None
        if last is None:
            self.scene_name = args.scene
            self.initialization = args.initialization or INITIALIZATION[0]
            self.scale_by = args.scale_by or SCALE_BY[0]
            self.count = args.count
            self.links = args.chain_links
        else:  # a reset of the viewer: keep what the panel shows
            self.scene_name, self.initialization, self.scale_by = last.scene_name, last.initialization, last.scale_by
            self.count, self.links = last.count, last.links
            last.scene = None
        self.built = (self.count, self.links)
        self.scene = None
        self.error = ""
        self.build_time = 0.0
        self.step_ms = 0.0
        self.pending = False
        # A "panel" callback stays when the viewer gets another model; the viewer drops a "side" callback then.
        if last is None and hasattr(viewer, "register_ui_callback"):
            viewer.register_ui_callback(lambda ui: Example.live.panel(ui), position="panel")
        Example.live = self
        self.build()

    # ------------------------------------------------------------------------------------------------ the scene
    def build(self) -> None:
        """Build the selected scene with the selected options; the old scene and its solver go first."""
        self.pending = False
        self.scene = None
        gc.collect()  # frees the solver, the CUDA graph and the network of the old scene
        args = copy.copy(self.args)
        args.initialization, args.scale_by = self.initialization, self.scale_by
        args.count, args.chain_links = self.count, self.links
        start = time.perf_counter()
        try:
            module = importlib.import_module(f"newton_neural.examples.{SCENES[self.scene_name]}")
            self.scene = module.Example(self.viewer, args)
            self.error = ""
        except Exception as error:
            traceback.print_exc()
            self.scene = None
            self.error = f"{type(error).__name__}: {error}"
        self.built = (self.count, self.links)
        self.build_time = time.perf_counter() - start

    # -------------------------------------------------------------------- what newton.examples.run and tests read
    @property
    def model(self) -> newton.Model | None:
        return None if self.scene is None else self.scene.model

    @property
    def state_0(self) -> newton.State | None:
        return None if self.scene is None else self.scene.state_0

    def step(self) -> None:
        if self.pending:
            self.build()
        if self.scene is None:
            return
        start = time.perf_counter()
        self.scene.step()
        wp.synchronize()
        self.step_ms += 0.1 * (1000.0 * (time.perf_counter() - start) - self.step_ms)

    def render(self) -> None:
        if self.pending:  # the viewer is paused: no step, but the panel still works
            self.build()
        if self.scene is None:
            self.viewer.begin_frame(0.0)
            self.viewer.end_frame()
            return
        self.scene.render()

    def test_final(self) -> None:
        if self.scene is None:
            raise ValueError(f"the scene {self.scene_name!r} did not build: {self.error}")
        self.scene.require_finite()

    # ------------------------------------------------------------------------------------------------ the panel
    def panel(self, ui) -> None:
        ui.set_next_item_open(True, ui.Cond_.appearing)
        if not ui.collapsing_header("NeIO demo"):
            return
        names = list(SCENES)
        changed, index = ui.combo("Scene", names.index(self.scene_name), names)
        if changed:
            self.scene_name, self.pending = names[index], True
        changed, index = ui.combo("Initialization", INITIALIZATION.index(self.initialization), list(INITIALIZATION))
        if changed:
            self.initialization, self.pending = INITIALIZATION[index], True
        changed, index = ui.combo("Step scale per", SCALE_BY.index(self.scale_by), list(SCALE_BY))
        if changed:
            self.scale_by, self.pending = SCALE_BY[index], True
        if self.scene_name == COUNT_SCENE:
            # build once, when the mouse lets a slider go, not at every value on the way
            _, self.count = ui.slider_int("Bodies", self.count, 1, COUNT_MAX)
            released = ui.is_item_deactivated_after_edit()
            _, self.links = ui.slider_int("Chain links", self.links, 0, LINKS_MAX)
            released = released or ui.is_item_deactivated_after_edit()
            if released and (self.count, self.links) != self.built:
                self.pending = True
        if ui.button("Restart"):
            self.pending = True
        if self.error:
            ui.text_wrapped(f"The scene did not build. {self.error}")
        elif self.scene is not None:
            model = self.scene.model
            ui.text(f"{model.body_count} bodies, {model.joint_count} joints")
            ui.text(f"{self.step_ms:.1f} ms per frame of 1/60 s")
            ui.text(f"Built in {self.build_time:.1f} s")


if __name__ == "__main__":
    parser = create_parser()
    parser.add_argument("--scene", choices=SCENES, default=COUNT_SCENE, help="The scene at the start.")
    parser.add_argument("--count", type=int, default=27, help=f"Number of bodies of the scene {COUNT_SCENE!r}.")
    parser.add_argument("--chain-links", type=int, default=5, help=f"Links of the chain of the scene {COUNT_SCENE!r}.")
    # arguments of the AlphaNIST scenes
    parser.add_argument("--pairs", nargs="+", default=["round-12mm", "rectangular-8mm", "dsub"], help="Assembly pairs.")
    parser.add_argument("--compile", action="store_true", help="Compile the learned updates with torch.compile.")
    parser.add_argument("--asset-dir", type=Path, help="Local Factory/NIST USD directory.")
    parser.add_argument("--iterations", type=int, default=10, help="Learned updates per physics substep.")
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
