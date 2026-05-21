from __future__ import annotations

from dataclasses import dataclass, field
from time import time


@dataclass
class VoxelCell:
    occupied: bool = False
    confidence: float = 0.0
    seen_count: int = 0
    view_angles: list[float] = field(default_factory=list)
    last_updated: float = field(default_factory=time)
    normal: tuple[float, float, float] | None = None

    def update_observation(self, confidence_delta: float, angle_score: float, occupied_hit: bool) -> None:
        self.occupied = self.occupied or occupied_hit
        self.confidence = max(0.0, self.confidence + confidence_delta)
        self.seen_count += 1
        self.view_angles.append(angle_score)
        if len(self.view_angles) > 24:
            self.view_angles = self.view_angles[-24:]
        self.last_updated = time()
