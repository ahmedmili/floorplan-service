from fastapi import APIRouter

router = APIRouter(prefix="/v1/segmentation", tags=["segmentation"])


@router.get("/health")
async def segmentation_health() -> dict[str, str]:
    return {"status": "ok", "service": "segmentation"}

