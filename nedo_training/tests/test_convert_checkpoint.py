# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check training exports for the current and legacy NeDO loaders."""

import tempfile
import unittest
from pathlib import Path

import torch

from nedo_training.tools.convert_checkpoint import convert_training_checkpoint
from newton_neural._src.core import checkpoint as checkpoint_file
from newton_neural._src.nedo.learned import WEIGHTS
from newton_neural.nedo import NeDODeformable, NeDONetwork, NeDORigid


class TestCheckpointExport(unittest.TestCase):
    def test_conversion_of_training_files(self) -> None:
        """A training file converts to a checkpoint that loads with the same weights; another config value raises."""
        deformable_config = {
            "width": 96,
            "depth": 1,
            "neighbor_projection": True,
            "node_update_input": "combined",
            "equivariance": "local",
            "initial_scale": 1.0e-4,
            "initial_scale_unit": "meter",
            "history_window": 3,
            "use_gradient_magnitude": True,
        }
        # the configuration of a rigid training before the keys scale_carry_ratio and scale_response
        rigid_config = {
            "width": 192,
            "depth": 1,
            "use_pin_feature": False,
            "vector_size": 6,
            "rigid_baseline": True,
            "history_window": 3,
            "scale_split": True,
            "scale_mode": "global",
            "initial_linear_scale": 1.0e-4,
            "initial_rotational_scale": 1.0e-4,
            "scale_scope": "world",
            "step_history": "keep-scale",
            "pose_guess": "velocity",
        }
        # a later rigid training: another scale response and carry ratio, the step scale reset at each step start, and
        # a start of the iterate drawn for each world at each step
        later_config = {
            **rigid_config,
            "scale_carry_ratio": 1.0e8,
            "scale_response": "log-reciprocal",
            "step_history": "reset-scale",
            "pose_guess": "mixed",
        }
        trained = {
            "rigid": {
                "scale_by": "world",
                "history_at_step_start": "keep_scale",
                "initialization": "inertia-velocity-only",
            },
            "later": {"scale_by": "world", "history_at_step_start": "reset_scale", "initialization": "mixed"},
            "deformable": {"initialization": "inertia-velocity-only"},
        }
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for case, kind, name, cls, config in (
                ("rigid", "rigid", "nedo_rigid.pt", NeDORigid, {"config": rigid_config, "skipped": 3}),
                ("later", "rigid", "nedo_rigid.pt", NeDORigid, {"config": later_config, "skipped": 3}),
                (
                    "deformable",
                    "deformable",
                    "nedo_deformable.pt",
                    NeDODeformable,
                    {"config": {"network": deformable_config}},
                ),
            ):
                manifest, state = checkpoint_file.read(WEIGHTS / name)
                torch.save({**config, "network": state}, folder / "training.pt")
                convert_training_checkpoint(
                    folder / "training.pt", folder / "converted.pt", kind, name="a_run", training_step=7
                )
                optimizer = cls(checkpoint=folder / "converted.pt")
                expected = {"source": "a_run", "training_step": 7, **trained[case]}
                if kind == "rigid":
                    expected["skipped_training_steps"] = 3
                self.assertEqual(optimizer.metadata, expected)
                settings = dict(manifest["settings"])
                if case == "rigid":  # a file without the two keys: the values of the training code before them
                    settings.update(scale_carry_ratio=1.0e6, scale_response="original")
                if case == "later":
                    settings.update(scale_carry_ratio=1.0e8, scale_response="log_reciprocal")
                self.assertEqual(optimizer.network.settings(), settings)
                for key, value in optimizer.network.state_dict().items():
                    self.assertTrue(torch.equal(value, state[key]), key)
            manifest, state = checkpoint_file.read(WEIGHTS / "nedo_rigid.pt")
            for width in (192, 256):
                settings = {**manifest["settings"], "width": width}
                weights = state if width == 192 else NeDONetwork(**settings).state_dict()
                source, output = folder / "maximal.pt", folder / "export.pt"
                torch.save({"config": {**later_config, "width": width}, "network": weights, "step": 42}, source)
                convert_training_checkpoint(source, output, "rigid-maximal", name="run")
                exported, tensors = checkpoint_file.read(output)
                self.assertEqual(exported["model"], "NeDORigidMaximal")
                self.assertEqual(exported["settings"], settings)
                self.assertEqual(exported["metadata"]["training_step"], 42)
                self.assertEqual(exported["metadata"]["history_at_step_start"], "reset_scale")
                self.assertEqual(tensors.keys(), weights.keys())
                for key, value in tensors.items():
                    self.assertTrue(torch.equal(value, weights[key]), key)
            for change, pattern in (
                ({"width": 128}, "width"),
                ({"rigid_baseline": False}, "rigid_baseline"),  # a file of the method before the two step scales
                ({"scale_scope": "body"}, "scale_scope"),
                ({"scale_response": "linear"}, "scale_response"),
                ({"scale_carry_ratio": 0.5}, "scale_carry_ratio"),
                ({"initial_linear_scale": float("inf")}, "initial_scale"),
                ({"initial_rotational_scale": 0.0}, "initial_rotational_scale"),
                ({"step_history": "sometimes"}, "step_history"),
                ({"pose_guess": "rest"}, "pose_guess"),
                ({"rotation_unit": "arc"}, "rotation_unit"),
            ):
                torch.save({"config": {**rigid_config, **change}, "network": state}, folder / "t.pt")
                with self.assertRaisesRegex(ValueError, pattern):
                    convert_training_checkpoint(
                        folder / "t.pt", folder / "c.pt", "rigid", name="a_run", training_step=1
                    )
            torch.save({"config": {"width": 192, "depth": 1, "vector_size": 6}, "network": state}, folder / "t.pt")
            with self.assertRaisesRegex(ValueError, "lacks"):
                convert_training_checkpoint(folder / "t.pt", folder / "c.pt", "rigid", name="a_run", training_step=1)
            manifest, state = checkpoint_file.read(WEIGHTS / "nedo_deformable.pt")
            torch.save(
                {"config": {"network": {**deformable_config, "equivariance": "none"}}, "network": state},
                folder / "t.pt",
            )
            with self.assertRaisesRegex(ValueError, "equivariance"):
                convert_training_checkpoint(
                    folder / "t.pt", folder / "c.pt", "deformable", name="a_run", training_step=1
                )
            for change, pattern in (
                ({"initial_scale_unit": "edge"}, "initial_scale_unit"),
                ({"initial_scale": -1.0}, "initial_scale"),
                ({"history_window": 0}, "history_window"),
                ({"use_gradient_magnitude": 1}, "use_gradient_magnitude"),
            ):
                torch.save({"config": {"network": {**deformable_config, **change}}, "network": state}, folder / "t.pt")
                with self.assertRaisesRegex(ValueError, pattern):
                    convert_training_checkpoint(
                        folder / "t.pt", folder / "c.pt", "deformable", name="a_run", training_step=1
                    )
            with self.assertRaisesRegex(ValueError, "kind"):
                convert_training_checkpoint(folder / "t.pt", folder / "c.pt", "fluid", name="a_run", training_step=1)
