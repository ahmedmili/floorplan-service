import os
from pathlib import Path

from fastapi import FastAPI

from .api.routes.depth import router as depth_router
from .api.routes.reconstruction import router as reconstruction_router
from .api.routes.scan import router as scan_router
from .api.routes.segmentation import router as segmentation_router
from .api.routes.spatial import router as spatial_router
from .core.config import APP_HOST, APP_PORT, APP_RELOAD
from .core.logging import configure_logging

# Optional .env loading (e.g. COLMAP_BIN)
_env_path = Path(__file__).resolve().parent.parent / ".env"
if _env_path.exists():
    for line in _env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

configure_logging()
app = FastAPI(title="Floorplan AI Service", version="0.3.0")
app.include_router(reconstruction_router)
app.include_router(scan_router)
app.include_router(depth_router)
app.include_router(segmentation_router)
app.include_router(spatial_router)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=APP_HOST, port=APP_PORT, reload=APP_RELOAD)

