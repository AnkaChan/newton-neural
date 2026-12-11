import math

from ..config import Config, TrainConfig


def learning_rate(config: TrainConfig, step: int) -> float:
    nodes = config.learning_rate_schedule
    for left, right in zip(nodes, nodes[1:]):
        if step <= right["step"]:
            fraction = max(0.0, (step - left["step"]) / (right["step"] - left["step"]))
            if right["interpolation"] == "cosine":
                fraction = 0.5 * (1 - math.cos(math.pi * fraction))
            return left["rate"] + fraction * (right["rate"] - left["rate"])
    return nodes[-1]["rate"]


def horizons(config: TrainConfig, step: int) -> list[int]:
    if config.horizon_unlock_steps == 0:
        return config.episode_horizons
    count = min(1 + step // config.horizon_unlock_steps, len(config.episode_horizons))
    return config.episode_horizons[max(0, count - config.horizon_max_active):count]


def contact_scale(config: Config, step: int) -> float:
    duration = config.train.contact_ramp_steps
    fraction = min(max(step, 0) / duration, 1.0) if duration else 1.0
    return config.train.contact_scale_start + fraction * (1 - config.train.contact_scale_start)
