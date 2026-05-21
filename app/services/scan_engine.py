from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from ..nbv.candidate_views import generate_candidate_views
from ..nbv.cluster import cluster_voxels
from ..nbv.scoring import score_candidate
from ..nbv.uncertainty import uncertain_voxels
from ..adapters.device_profiles import normalize_point, resolve_profile
from ..scan_models import CoverageResponse, NextViewResponse, ScanRequest
from ..voxel.coverage import global_coverage
from ..voxel.grid import SparseVoxelGrid
from ..voxel.update import update_from_hit


@dataclass
class SessionState:
    grid: SparseVoxelGrid
    required_views: float = 3.0
    voxel_size: float = 0.15
    current_position: tuple[float, float, float] = (0.0, 0.0, 1.5)
    phase: str = "first_pass"
    last_clusters: list[list[tuple[int, int, int]]] = field(default_factory=list)
    last_update_ms: float = 0.0
    checkpoints: int = 0
    errors: int = 0


class ScanEngine:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._checkpoint_dir = Path(__file__).resolve().parents[2] / "data" / "scan-checkpoints"
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._metrics = {
            "scan_updates": 0,
            "avg_update_ms": 0.0,
            "scan_errors": 0,
            "retry_attempts": 0,
            "checkpoint_writes": 0,
        }

    def _state(self, scan_session_id: str, voxel_size: float, required_views: float) -> SessionState:
        state = self._sessions.get(scan_session_id)
        if state is None:
            state = SessionState(grid=SparseVoxelGrid(voxel_size=voxel_size), voxel_size=voxel_size, required_views=required_views)
            self._sessions[scan_session_id] = state
        return state

    def ingest_scan(self, req: ScanRequest) -> NextViewResponse:
        start = perf_counter()
        state = self._state(req.scanSessionId, req.voxelSize, req.requiredViews)
        state.required_views = req.requiredViews
        profile = resolve_profile(req.deviceProfileId)

        for frame in req.frames:
            origin = (frame.pose.position[0], frame.pose.position[1], frame.pose.position[2])
            state.current_position = origin
            for p in frame.keypoints3d:
                if len(p) != 3:
                    continue
                hit = normalize_point(profile, (float(p[0]), float(p[1]), float(p[2])))
                self._safe_update(state, origin, hit)

        state.last_clusters = self._compute_clusters(state)
        state.phase = self._phase(state)
        next_view = self._next_view(state)
        state.last_update_ms = (perf_counter() - start) * 1000.0
        self._metrics["scan_updates"] += 1
        n = self._metrics["scan_updates"]
        self._metrics["avg_update_ms"] = ((self._metrics["avg_update_ms"] * (n - 1)) + state.last_update_ms) / n
        self._write_checkpoint(req.scanSessionId, state)
        return next_view

    def coverage(self, scan_session_id: str) -> CoverageResponse:
        state = self._sessions.get(scan_session_id)
        if state is None:
            return CoverageResponse(
                scanSessionId=scan_session_id,
                coverage=0.0,
                uncertain_clusters=0,
                voxel_count=0,
                phase="first_pass",
            )
        coverage = global_coverage([cell for _, cell in state.grid.items()], state.required_views) * 100.0
        return CoverageResponse(
            scanSessionId=scan_session_id,
            coverage=round(coverage, 2),
            uncertain_clusters=len(state.last_clusters),
            voxel_count=len(state.grid),
            phase=self._phase(state),  # type: ignore[arg-type]
        )

    def next_view(self, scan_session_id: str) -> NextViewResponse:
        state = self._sessions.get(scan_session_id)
        if state is None:
            return NextViewResponse(
                next_position=[0.8, 0.0, 1.4],
                direction="forward",
                distance=0.8,
                coverage=0.0,
                uncertain_clusters=0,
                alternatives=[],
            )
        return self._next_view(state)

    def _compute_clusters(self, state: SessionState) -> list[list[tuple[int, int, int]]]:
        uncertain = uncertain_voxels(state.grid, required_views=state.required_views, threshold=0.4)
        return cluster_voxels(uncertain, min_size=3)

    def _phase(self, state: SessionState) -> str:
        coverage = global_coverage([cell for _, cell in state.grid.items()], state.required_views)
        if coverage >= 0.95 and not state.last_clusters:
            return "done"
        if coverage >= 0.95 and state.last_clusters:
            if state.phase != "refinement":
                state.voxel_size = max(0.08, state.voxel_size * 0.6)
                state.grid.voxel_size = state.voxel_size
            return "refinement"
        return "first_pass"

    def _next_view(self, state: SessionState) -> NextViewResponse:
        coverage = global_coverage([cell for _, cell in state.grid.items()], state.required_views) * 100.0
        clusters = state.last_clusters or self._compute_clusters(state)
        if not clusters:
            default_target = (
                state.current_position[0] + 0.9,
                state.current_position[1],
                state.current_position[2],
            )
            return NextViewResponse(
                next_position=[round(default_target[0], 3), round(default_target[1], 3), round(default_target[2], 3)],
                direction="forward",
                distance=0.9,
                coverage=round(coverage, 2),
                uncertain_clusters=0,
                alternatives=[],
            )

        best_cluster = clusters[0]
        candidates = generate_candidate_views(state.grid, best_cluster, radius=1.2 if state.phase != "refinement" else 0.9)
        ranked = sorted(
            candidates,
            key=lambda c: score_candidate(state.grid, c, best_cluster, state.current_position),
            reverse=True,
        )
        best = ranked[0]
        dx = best[0] - state.current_position[0]
        dy = best[1] - state.current_position[1]
        abs_x, abs_y = abs(dx), abs(dy)
        direction = "forward"
        if abs_x > abs_y and dx > 0:
            direction = "right"
        elif abs_x > abs_y and dx <= 0:
            direction = "left"
        elif dy > 0 and abs_x > 0.2:
            direction = "forward-right"
        elif dy > 0 and abs_x <= 0.2:
            direction = "forward"
        elif dy <= 0 and abs_x > 0.2:
            direction = "forward-left"

        distance = ((dx * dx) + (dy * dy)) ** 0.5
        return NextViewResponse(
            next_position=[round(best[0], 3), round(best[1], 3), round(best[2], 3)],
            direction=direction,  # type: ignore[arg-type]
            distance=round(distance, 3),
            coverage=round(coverage, 2),
            uncertain_clusters=len(clusters),
            alternatives=[[round(c[0], 3), round(c[1], 3), round(c[2], 3)] for c in ranked[1:4]],
        )

    def metrics(self) -> dict[str, float | int]:
        sessions = len(self._sessions)
        clusters = sum(len(s.last_clusters) for s in self._sessions.values())
        session_errors = sum(s.errors for s in self._sessions.values())
        return {
            "scan_updates": int(self._metrics["scan_updates"]),
            "avg_update_ms": round(float(self._metrics["avg_update_ms"]), 2),
            "active_sessions": sessions,
            "uncertainty_clusters": clusters,
            "scan_errors": int(self._metrics["scan_errors"]),
            "session_errors": session_errors,
            "retry_attempts": int(self._metrics["retry_attempts"]),
            "checkpoint_writes": int(self._metrics["checkpoint_writes"]),
        }

    def _safe_update(
        self,
        state: SessionState,
        origin: tuple[float, float, float],
        hit: tuple[float, float, float],
        max_retries: int = 2,
    ) -> None:
        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                if attempt > 0:
                    self._metrics["retry_attempts"] += 1
                update_from_hit(state.grid, origin=origin, hit_point=hit, required_views=state.required_views)
                return
            except Exception as exc:  # defensive retry for transient math/data failures
                last_error = exc
                continue
        state.errors += 1
        self._metrics["scan_errors"] += 1
        if last_error:
            # best effort: keep processing subsequent hits instead of failing the full scan batch
            _ = str(last_error)

    def _write_checkpoint(self, session_id: str, state: SessionState) -> None:
        payload = {
            "scanSessionId": session_id,
            "phase": state.phase,
            "requiredViews": state.required_views,
            "voxelSize": state.voxel_size,
            "voxelCount": len(state.grid),
            "uncertainClusters": len(state.last_clusters),
            "lastUpdateMs": round(state.last_update_ms, 2),
            "errors": state.errors,
        }
        path = self._checkpoint_dir / f"{session_id}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        state.checkpoints += 1
        self._metrics["checkpoint_writes"] += 1


scan_engine = ScanEngine()
