from typing import Any

from ..pipeline import create_and_run_job


def run_pipeline_now(video_url: str, fps: int, estimate_dimensions: bool) -> str:
    return create_and_run_job(video_url=video_url, fps=fps, estimate_dimensions=estimate_dimensions)


def summarize_result(job: dict[str, Any]) -> dict[str, Any]:
    result = (job.get("result") or {}) if job else {}
    return {
        "jobId": job.get("jobId"),
        "status": job.get("status"),
        "layoutVersion": result.get("layoutVersion"),
        "warnings": result.get("warnings") or [],
    }

