import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from ...models import FloorplanJobCreated, FloorplanJobRequest
from ...services.job_dispatcher import dispatch_job, fetch_job, fetch_jobs, fetch_pipeline_trace, request_cancel

router = APIRouter(tags=["reconstruction"])


def _resolve_pointcloud_path(job: dict, source: str = "auto") -> Path | None:
    artifacts = (job.get("result") or {}).get("artifacts") or {}
    colmap_dir = artifacts.get("colmap_dir")
    open3d_dir = artifacts.get("open3d_dir")
    if not colmap_dir:
        return None

    mapping = {
        "fused": Path(colmap_dir) / "dense" / "fused.ply",
        "sparse": Path(colmap_dir) / "sparse_points.ply",
        "plane": Path(open3d_dir) / "plane_inliers.ply" if open3d_dir else None,
    }
    if source in mapping and mapping[source] is not None:
        candidate = mapping[source]
        return candidate if candidate.exists() else None

    for key in ("fused", "sparse", "plane"):
        candidate = mapping.get(key)
        if candidate and candidate.exists():
            return candidate
    return None


@router.post("/v1/jobs/floorplan", response_model=FloorplanJobCreated)
@router.post("/jobs/floorplan", response_model=FloorplanJobCreated)
async def create_floorplan_job(request: FloorplanJobRequest) -> FloorplanJobCreated:
    job = dispatch_job(
        video_url=str(request.videoUrl),
        fps=request.fps,
        estimate_dimensions=request.estimateDimensions,
        idempotency_key=request.idempotencyKey,
        quality_tier=request.qualityTier,
    )
    return FloorplanJobCreated(
        jobId=str(job["jobId"]),
        status=str(job.get("status") or "queued"),
        queuePosition=job.get("queuePosition"),
        createdAt=job.get("createdAt"),
    )


@router.post("/v1/jobs/floorplan/upload", response_model=FloorplanJobCreated)
@router.post("/jobs/floorplan/upload", response_model=FloorplanJobCreated)
async def create_floorplan_job_from_upload(
    video_file: UploadFile = File(...),
    fps: int = Form(3),
    estimate_dimensions: bool = Form(True),
) -> FloorplanJobCreated:
    if not video_file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded file name")
    if fps < 1 or fps > 5:
        raise HTTPException(status_code=422, detail="fps must be between 1 and 5")

    uploads_dir = Path(__file__).resolve().parents[3] / "data" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(video_file.filename).suffix or ".mp4"
    saved_path = uploads_dir / f"{uuid.uuid4().hex}{ext}"

    try:
        with saved_path.open("wb") as out_file:
            shutil.copyfileobj(video_file.file, out_file)
    finally:
        await video_file.close()

    job = dispatch_job(
        video_url=str(saved_path),
        fps=fps,
        estimate_dimensions=estimate_dimensions,
    )
    return FloorplanJobCreated(
        jobId=str(job["jobId"]),
        status=str(job.get("status") or "queued"),
        queuePosition=job.get("queuePosition"),
        createdAt=job.get("createdAt"),
    )


@router.get("/v1/jobs/{job_id}")
@router.get("/jobs/{job_id}")
async def get_floorplan_job(job_id: str) -> dict:
    job = fetch_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/v1/jobs/{job_id}/trace")
@router.get("/jobs/{job_id}/trace")
async def get_floorplan_job_trace(job_id: str, tail: int = Query(default=50, ge=1, le=500)):
    payload = fetch_pipeline_trace(job_id, tail=tail)
    if payload is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return payload


@router.get("/jobs")
async def get_floorplan_jobs(limit: int = Query(default=20, ge=1, le=100)) -> list[dict]:
    return fetch_jobs(limit=limit)


@router.post("/v1/jobs/{job_id}/cancel")
@router.post("/jobs/{job_id}/cancel")
async def cancel_floorplan_job(job_id: str) -> dict:
    job = request_cancel(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"jobId": job.get("jobId"), "status": job.get("status"), "finishedAt": job.get("finishedAt")}


@router.get("/v1/jobs/{job_id}/preview")
@router.get("/jobs/{job_id}/preview")
async def get_job_preview(job_id: str):
    job = fetch_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    png_path = Path(((job.get("result") or {}).get("plan_png") or ""))
    if not png_path.exists():
        raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(path=str(png_path), media_type="image/png", filename=png_path.name)


@router.get("/v1/jobs/{job_id}/svg")
@router.get("/jobs/{job_id}/svg")
async def get_job_svg(job_id: str):
    job = fetch_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    svg_path = Path(((job.get("result") or {}).get("plan_svg") or ""))
    if not svg_path.exists():
        raise HTTPException(status_code=404, detail="SVG not found")
    return FileResponse(path=str(svg_path), media_type="image/svg+xml", filename=svg_path.name)


@router.get("/v1/jobs/{job_id}/layout")
@router.get("/jobs/{job_id}/layout")
async def get_job_layout_json(job_id: str):
    job = fetch_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    layout_path = Path(((job.get("result") or {}).get("layout_path") or ""))
    if not layout_path.exists():
        raise HTTPException(status_code=404, detail="Layout JSON not found")
    return FileResponse(path=str(layout_path), media_type="application/json", filename=layout_path.name)


@router.get("/v1/jobs/{job_id}/dxf")
@router.get("/jobs/{job_id}/dxf")
async def get_job_dxf(job_id: str):
    job = fetch_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    dxf_path = Path(((job.get("result") or {}).get("plan_dxf") or ""))
    if not dxf_path.exists():
        raise HTTPException(status_code=404, detail="DXF not found")
    return FileResponse(path=str(dxf_path), media_type="application/dxf", filename=dxf_path.name)


@router.get("/jobs/{job_id}/pointcloud")
async def get_job_pointcloud(
    job_id: str,
    source: str = Query(default="auto", pattern="^(auto|fused|sparse|plane)$"),
):
    job = fetch_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    pointcloud_path = _resolve_pointcloud_path(job, source=source)
    if not pointcloud_path:
        raise HTTPException(status_code=404, detail=f"No point cloud found for source='{source}'")
    return FileResponse(path=str(pointcloud_path), media_type="application/octet-stream", filename=pointcloud_path.name)

