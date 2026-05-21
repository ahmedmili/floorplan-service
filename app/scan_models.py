from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


Direction = Literal["forward", "left", "right", "forward-left", "forward-right"]


class CameraPose(BaseModel):
    position: list[float] = Field(min_length=3, max_length=3)
    rotation: list[float] = Field(min_length=4, max_length=4)


class CameraIntrinsics(BaseModel):
    fx: float = Field(gt=0)
    fy: float = Field(gt=0)
    cx: float
    cy: float
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class ScanFrame(BaseModel):
    frameId: str = Field(min_length=1)
    pose: CameraPose
    intrinsics: CameraIntrinsics
    imageUrl: str | None = None
    keypoints3d: list[list[float]] = Field(default_factory=list)


class ScanRequest(BaseModel):
    scanSessionId: str = Field(min_length=1)
    frames: list[ScanFrame] = Field(min_length=1)
    deviceProfileId: str | None = None
    voxelSize: float = Field(default=0.15, ge=0.05, le=0.25)
    requiredViews: float = Field(default=3.0, ge=1.0, le=10.0)


class NextViewResponse(BaseModel):
    next_position: list[float] = Field(min_length=3, max_length=3)
    direction: Direction
    distance: float = Field(ge=0)
    coverage: float = Field(ge=0, le=100)
    uncertain_clusters: int = Field(ge=0)
    alternatives: list[list[float]] = Field(default_factory=list)


class CoverageResponse(BaseModel):
    scanSessionId: str
    coverage: float = Field(ge=0, le=100)
    uncertain_clusters: int = Field(ge=0)
    voxel_count: int = Field(ge=0)
    phase: Literal["first_pass", "refinement", "done"]
