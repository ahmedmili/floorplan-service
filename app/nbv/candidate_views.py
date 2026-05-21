from __future__ import annotations

from statistics import mean

from ..voxel.grid import SparseVoxelGrid, VoxelKey


def cluster_centroid(grid: SparseVoxelGrid, cluster: list[VoxelKey]) -> tuple[float, float, float]:
    points = [grid.voxel_center(key) for key in cluster]
    return (
        mean([p[0] for p in points]),
        mean([p[1] for p in points]),
        mean([p[2] for p in points]),
    )


def generate_candidate_views(grid: SparseVoxelGrid, cluster: list[VoxelKey], radius: float = 1.2) -> list[tuple[float, float, float]]:
    cx, cy, cz = cluster_centroid(grid, cluster)
    return [
        (cx + radius, cy, cz + 0.2),
        (cx - radius, cy, cz + 0.2),
        (cx, cy + radius, cz + 0.2),
        (cx, cy - radius, cz + 0.2),
        (cx + radius * 0.7, cy + radius * 0.7, cz + 0.2),
        (cx - radius * 0.7, cy + radius * 0.7, cz + 0.2),
    ]
