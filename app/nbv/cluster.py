from __future__ import annotations

from collections import deque

from ..voxel.grid import VoxelKey


def _neighbors(key: VoxelKey) -> list[VoxelKey]:
    x, y, z = key
    out: list[VoxelKey] = []
    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        out.append((x + dx, y + dy, z + dz))
    return out


def cluster_voxels(keys: list[VoxelKey], min_size: int = 4) -> list[list[VoxelKey]]:
    key_set = set(keys)
    visited: set[VoxelKey] = set()
    clusters: list[list[VoxelKey]] = []
    for start in key_set:
        if start in visited:
            continue
        queue: deque[VoxelKey] = deque([start])
        visited.add(start)
        cluster: list[VoxelKey] = []
        while queue:
            node = queue.popleft()
            cluster.append(node)
            for nb in _neighbors(node):
                if nb in key_set and nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        if len(cluster) >= min_size:
            clusters.append(cluster)
    clusters.sort(key=len, reverse=True)
    return clusters
