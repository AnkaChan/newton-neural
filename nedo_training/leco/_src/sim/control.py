from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Control:
    body_current: torch.Tensor
    body_next: torch.Tensor
    pin_targets: torch.Tensor | None = None
    external_forces: torch.Tensor | None = None
