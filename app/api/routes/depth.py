from fastapi import APIRouter

router = APIRouter(prefix="/v1/depth", tags=["depth"])


@router.get("/health")
async def depth_health() -> dict[str, str]:
    return {"status": "ok", "service": "depth"}

