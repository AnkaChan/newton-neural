"""Choose each episode from the garment-on-body data or from the deformable unit tests."""

import torch

from .garments import GarmentDataset
from .soma import SomaDataset
from .unit_tests import UnitTestDataset


class MixedDataset:
    """``config.unit_test_probability`` is the share of unit tests.

    With a share of 0 this is the garment data with its unchanged random stream.
    """

    def __init__(self, config, seed, physics):
        self.share = config.unit_test_probability
        self.garments = None
        if self.share < 1:
            self.garments = (
                SomaDataset(config, seed, physics) if config.soma_root is not None else GarmentDataset(config, seed)
            )
        self.unit_tests = UnitTestDataset(config, seed, physics) if self.share > 0 else None

    def __len__(self):
        """Number of garment sequences; the unit tests are unbounded and add none."""
        return 0 if self.garments is None else len(self.garments)

    @property
    def names(self):
        return [] if self.garments is None else self.garments.names

    @property
    def queue(self):
        return [] if self.garments is None else self.garments.queue

    @queue.setter
    def queue(self, value):
        if self.garments is not None:
            self.garments.queue = value

    def choose_source(self, generator):
        """Choose once per episode, including when a source requires retries."""
        if self.garments is None or (
            self.unit_tests is not None and float(torch.rand((), generator=generator)) < self.share
        ):
            return self.unit_tests
        return self.garments

    def sample(self, generator, *, steps, dt):
        return self.choose_source(generator).sample(generator, steps=steps, dt=dt)
