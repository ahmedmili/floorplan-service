from __future__ import annotations

from math import fsum

from .models import VoxelCell


def update_confidence(cell: VoxelCell, distance: float, angle_score: float, occupied_hit: bool) -> None:
    distance_score = 1.0 / (1.0 + max(0.0, distance))
    confidence_delta = 0.6 * max(0.0, angle_score) + 0.4 * distance_score
    cell.update_observation(confidence_delta=confidence_delta, angle_score=angle_score, occupied_hit=occupied_hit)


def coverage_score(cell: VoxelCell, required_views: float) -> float:
    return min(1.0, cell.confidence / max(required_views, 1e-6))


def global_coverage(cells: list[VoxelCell], required_views: float) -> float:
    if not cells:
        return 0.0
    values = [coverage_score(cell, required_views) for cell in cells]
    return fsum(values) / len(values)
