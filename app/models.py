from typing import Literal

from pydantic import BaseModel, Field


class FloorplanJobRequest(BaseModel):
    # Accepts either an HTTP(S) URL or a local file path (Windows/Linux).
    videoUrl: str
    fps: int = Field(default=1, ge=1, le=5)
    estimateDimensions: bool = True
    idempotencyKey: str | None = None
    qualityTier: Literal["fast", "standard", "high"] = "standard"


class FloorplanJobCreated(BaseModel):
    jobId: str
    status: str
    queuePosition: int | None = None
    createdAt: str | None = None

