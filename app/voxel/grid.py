from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from math import floor

from .models import VoxelCell


VoxelKey = tuple[int, int, int]


@dataclass
class SparseVoxelGrid:
    voxel_size: float = 0.15
    max_cells: int = 250_000

    def __post_init__(self) -> None:
        self._cells: OrderedDict[VoxelKey, VoxelCell] = OrderedDict()

    def world_to_voxel(self, point: tuple[float, float, float]) -> VoxelKey:
        inv = 1.0 / self.voxel_size
        return (floor(point[0] * inv), floor(point[1] * inv), floor(point[2] * inv))

    def voxel_center(self, key: VoxelKey) -> tuple[float, float, float]:
        half = self.voxel_size * 0.5
        return (
            key[0] * self.voxel_size + half,
            key[1] * self.voxel_size + half,
            key[2] * self.voxel_size + half,
        )

    def get_or_create(self, key: VoxelKey) -> VoxelCell:
        cell = self._cells.get(key)
        if cell is None:
            cell = VoxelCell()
            self._cells[key] = cell
            self._evict_if_needed()
        else:
            self._cells.move_to_end(key)
        return cell

    def mark_free(self, key: VoxelKey) -> None:
        cell = self.get_or_create(key)
        if not cell.occupied:
            cell.last_updated = cell.last_updated

    def items(self):
        return self._cells.items()

    def __len__(self) -> int:
        return len(self._cells)

    def _evict_if_needed(self) -> None:
        overflow = len(self._cells) - self.max_cells
        for _ in range(max(0, overflow)):
            self._cells.popitem(last=False)
