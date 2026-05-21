from __future__ import annotations

from math import sqrt

from ..voxel.grid import SparseVoxelGrid, VoxelKey


NBV_WEIGHTS = {
    "unseen": 1.5,
    "uncertainty": 1.2,
    "angle_diversity": 0.8,
    "distance_cost": 0.5,
}


def _distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def score_candidate(
    grid: SparseVoxelGrid,
    candidate: tuple[float, float, float],
    uncertain_cluster: list[VoxelKey],
    current_position: tuple[float, float, float],
) -> float:
    if not uncertain_cluster:
        return -1e9

    unseen_visible = 0.0
    uncertainty_reduction = 0.0
    angle_diversity = 0.0
    for key in uncertain_cluster:
        center = grid.voxel_center(key)
        d = _distance(candidate, center)
        if d < 2.5:
            unseen_visible += 1.0
            uncertainty_reduction += max(0.0, 1.0 - d / 2.5)
            angle_diversity += 0.5

    move_cost = _distance(candidate, current_position)
    return (
        NBV_WEIGHTS["unseen"] * unseen_visible
        + NBV_WEIGHTS["uncertainty"] * uncertainty_reduction
        + NBV_WEIGHTS["angle_diversity"] * angle_diversity
        - NBV_WEIGHTS["distance_cost"] * move_cost
    )
