from __future__ import annotations

from math import sqrt

from .coverage import update_confidence
from .grid import SparseVoxelGrid
from .raycast import normalize, traverse_ray


def distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def update_from_hit(
    grid: SparseVoxelGrid,
    origin: tuple[float, float, float],
    hit_point: tuple[float, float, float],
    required_views: float,
) -> None:
    ray = normalize((hit_point[0] - origin[0], hit_point[1] - origin[1], hit_point[2] - origin[2]))
    total_dist = distance(origin, hit_point)

    for sample in traverse_ray(origin, ray, total_dist, grid.voxel_size * 0.75):
        free_key = grid.world_to_voxel(sample)
        grid.mark_free(free_key)

    hit_key = grid.world_to_voxel(hit_point)
    hit_cell = grid.get_or_create(hit_key)
    angle_score = max(0.0, ray[2])
    update_confidence(hit_cell, distance=total_dist, angle_score=angle_score, occupied_hit=True)
    _ = required_views
