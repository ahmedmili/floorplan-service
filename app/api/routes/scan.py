from __future__ import annotations

from fastapi import APIRouter, Query

from ...scan_models import CoverageResponse, NextViewResponse, ScanRequest
from ...services.scan_engine import scan_engine

router = APIRouter(tags=["guided-scan"])


@router.post("/scan", response_model=NextViewResponse)
@router.post("/v1/scan", response_model=NextViewResponse)
async def ingest_scan(request: ScanRequest) -> NextViewResponse:
    return scan_engine.ingest_scan(request)


@router.get("/next-view", response_model=NextViewResponse)
@router.get("/v1/next-view", response_model=NextViewResponse)
async def get_next_view(scanSessionId: str = Query(..., min_length=1)) -> NextViewResponse:
    return scan_engine.next_view(scanSessionId)


@router.get("/coverage", response_model=CoverageResponse)
@router.get("/v1/coverage", response_model=CoverageResponse)
async def get_coverage(scanSessionId: str = Query(..., min_length=1)) -> CoverageResponse:
    return scan_engine.coverage(scanSessionId)


@router.get("/v1/scan/metrics")
async def get_scan_metrics() -> dict[str, float | int]:
    return scan_engine.metrics()
