from typing import Any

from ..pipeline import cancel_job, get_job, get_pipeline_trace_tail, list_jobs, submit_job


def dispatch_job(
    video_url: str,
    fps: int,
    estimate_dimensions: bool,
    idempotency_key: str | None = None,
    quality_tier: str = "standard",
) -> dict[str, Any]:
    return submit_job(
        video_url=video_url,
        fps=fps,
        estimate_dimensions=estimate_dimensions,
        idempotency_key=idempotency_key,
        quality_tier=quality_tier,
    )


def fetch_job(job_id: str) -> dict[str, Any] | None:
    return get_job(job_id)


def fetch_jobs(limit: int = 20) -> list[dict[str, Any]]:
    return list_jobs(limit=limit)


def request_cancel(job_id: str) -> dict[str, Any] | None:
    return cancel_job(job_id)


def fetch_pipeline_trace(job_id: str, tail: int = 50) -> dict[str, Any] | None:
    if get_job(job_id) is None:
        return None
    return get_pipeline_trace_tail(job_id, tail=tail)

