"""Cross-check self and external intersections independently of contact forces."""

import pytest
import torch
from data_review.intersections import count_intersections


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_surface_pairs(device):
    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.15, 0.15, -1.0],
            [0.15, 0.15, 1.0],
            [0.25, 0.25, 0.0],
        ]
    )
    faces = torch.tensor([[0, 1, 2], [1, 3, 2], [4, 5, 6]])
    points, faces = points.to(device), faces.to(device)
    # Adjacent faces share an edge. Only the third triangle cuts the first.
    assert count_intersections(points, faces, points + 10, faces) == (1, 0)
    # Identical local indices on different surfaces do not imply adjacency.
    assert count_intersections(points[:4], faces[:2], points[4:], faces[:1]) == (0, 1)
    assert count_intersections(points, faces, points[:0], faces[:0]) == (1, 0)
