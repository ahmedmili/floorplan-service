from __future__ import annotations

from ..voxel.coverage import coverage_score
from ..voxel.grid import SparseVoxelGrid, VoxelKey


def uncertain_voxels(grid: SparseVoxelGrid, required_views: float, threshold: float = 0.4) -> list[VoxelKey]:
    result: list[VoxelKey] = []
    for key, cell in grid.items():
        if coverage_score(cell, required_views) < threshold:
            result.append(key)
    return result
