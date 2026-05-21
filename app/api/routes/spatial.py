from fastapi import APIRouter

router = APIRouter(prefix="/v1/spatial", tags=["spatial"])


@router.get("/health")
async def spatial_health() -> dict[str, str]:
    return {"status": "ok", "service": "spatial"}

