from dataclasses import dataclass
import math

import torch

from .contacts import BodyContact, CollisionInfo


@dataclass
class History:
    """Optimization history with global or per-vertex XYZ step scales."""

    last_gradient: torch.Tensor
    last_update: torch.Tensor
    log_scale: torch.Tensor
    # Only with network.history_window K > 1: the K - 1 (gradient, update) pairs before the last pair,
    # newest first, as [..., N, 6 (K - 1)].
    older: torch.Tensor | None = None

    @classmethod
    def zeros(cls, like: torch.Tensor, initial_scale: float = 1e-4, window: int = 1) -> "History":
        return cls(torch.zeros_like(like), torch.zeros_like(like),
                   like.new_full((*like.shape[:-2], 1, 3), math.log(initial_scale)),
                   like.new_zeros((*like.shape[:-1], 6 * (window - 1))) if window > 1 else None)

    def detach(self) -> "History":
        return History(self.last_gradient.detach(), self.last_update.detach(),
                       self.log_scale.detach(), None if self.older is None else self.older.detach())

    def shifted(self) -> torch.Tensor | None:
        """`older` of the history that follows this one: the last pair moves in, the oldest pair drops out."""
        if self.older is None:
            return None
        width = self.older.shape[-1]
        return torch.cat((self.last_gradient.to(self.older.dtype), self.last_update.to(self.older.dtype),
                          self.older), -1)[..., :width]


@dataclass(frozen=True)
class CollisionSnapshot:
    """Reference positions and candidates must come from the same detection."""

    reference: torch.Tensor
    contacts: CollisionInfo


@dataclass
class State:
    """Positions and velocities are [N, 3]; history keeps a network batch axis."""

    positions: torch.Tensor
    velocity: torch.Tensor
    history: History | None = None
    candidate: torch.Tensor | None = None
    inertial: torch.Tensor | None = None
    iteration: int = 0
    frame: int = 0
    collision_snapshot: CollisionSnapshot | None = None
    body_contact: BodyContact | None = None
