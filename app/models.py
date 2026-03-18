from pydantic import BaseModel, Field


class FloorplanJobRequest(BaseModel):
    # Accepts either an HTTP(S) URL or a local file path (Windows/Linux).
    videoUrl: str
    fps: int = Field(default=1, ge=1, le=5)
    estimateDimensions: bool = True


class FloorplanJobCreated(BaseModel):
    jobId: str
    status: str

