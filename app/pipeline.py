import json
import logging
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .colmap_runner import run_colmap_pipeline
from .dxf_export import write_floorplan_dxf
from .frame_analyzer import analyze_frames_for_openings
from .open3d_floorplan import extract_floorplan_from_pointcloud
from .scale_calibration import estimate_scale_from_doors
from .svg_export import write_floorplan_svg
from .vision_labeling import label_rooms


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "jobs"
JOBS: dict[str, dict[str, Any]] = {}
JOB_QUEUE: deque[str] = deque()
IDEMPOTENCY_KEYS: dict[str, str] = {}
_LOCK = threading.Lock()
_WORKER_THREAD: threading.Thread | None = None

_log = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_layout() -> dict[str, Any]:
    return {
        "rooms": [
            {
                "id": "room_1",
                "polygon": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.63], [0.2, 0.63]],
            }
        ],
        "walls": [],
        "openings": [],
    }


def _write_preview_png(output_path: Path, layout: dict[str, Any]) -> None:
    import math as _math

    size = 512
    margin = 44
    BG      = (221, 230, 242)   # #dde6f2 — fond bleu-gris clair
    ROOM    = (255, 255, 255)   # #ffffff — intérieur pièce blanc
    WALL_C  = (61,  75,  94)    # #3d4b5e — gris-bleu foncé
    WALL_W  = 10
    DETAIL  = (61, 75, 94)      # même couleur pour portes/fenêtres

    img = Image.new("RGB", (size, size), BG)
    draw = ImageDraw.Draw(img)
    room = (layout.get("rooms") or [{}])[0]
    polygon = room.get("polygon") or []
    walls: list[dict] = layout.get("walls") or []
    openings: list[dict] = layout.get("openings") or []

    def _to_px(p):
        x = max(0.0, min(1.0, float(p[0])))
        y = max(0.0, min(1.0, float(p[1])))
        return (margin + x * (size - 2 * margin), margin + (1.0 - y) * (size - 2 * margin))

    def _interp_px(a, b, t):
        return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))

    # Room fill
    if len(polygon) >= 3:
        pts = [_to_px(p) for p in polygon]
        draw.polygon(pts, fill=ROOM)

    # Polygon centroid for door direction
    if len(polygon) >= 3:
        pts_c = [_to_px(p) for p in polygon]
        poly_cx = sum(p[0] for p in pts_c) / len(pts_c)
        poly_cy = sum(p[1] for p in pts_c) / len(pts_c)
    else:
        poly_cx, poly_cy = size / 2, size / 2

    openings_by_wall: dict[str, list[dict]] = {}
    for op in openings:
        openings_by_wall.setdefault(op["wall_id"], []).append(op)

    def _gaps(wall_ops):
        raw = []
        for op in wall_ops:
            t, w = op["position"], op["width"]
            t0, t1 = max(0.05, t - w / 2), min(0.95, t + w / 2)
            if t1 > t0:
                raw.append((t0, t1))
        raw.sort()
        merged: list[list] = []
        for t0, t1 in raw:
            if merged and t0 <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], t1)
            else:
                merged.append([t0, t1])
        return [(a, b) for a, b in merged]

    dimensions: dict = layout.get("dimensions") or {}
    wall_lengths_m: dict = dimensions.get("wall_lengths_m") or {}
    width_m  = dimensions.get("width_m")
    height_m = dimensions.get("height_m")

    if walls:
        for wall in walls:
            p1 = _to_px(wall["from"])
            p2 = _to_px(wall["to"])
            wops = openings_by_wall.get(wall["id"], [])
            gaps = _gaps(wops)

            # Wall segments with gaps
            prev = 0.0
            for t0, t1 in gaps:
                if t0 > prev + 0.001:
                    draw.line([_interp_px(p1, p2, prev), _interp_px(p1, p2, t0)],
                               fill=WALL_C, width=WALL_W)
                prev = t1
            if prev < 0.999:
                draw.line([_interp_px(p1, p2, prev), p2], fill=WALL_C, width=WALL_W)

            # Door / window symbols
            for gap in gaps:
                t0, t1 = gap
                t_mid = (t0 + t1) / 2
                matching = min(wops, key=lambda o: abs(o["position"] - t_mid), default=None)
                if matching is None:
                    continue

                g0 = _interp_px(p1, p2, t0)
                g1 = _interp_px(p1, p2, t1)
                dx, dy = p2[0] - p1[0], p2[1] - p1[1]
                length = _math.hypot(dx, dy)
                if length < 1e-6:
                    continue

                if matching["type"] == "door":
                    r = _math.hypot(g1[0] - g0[0], g1[1] - g0[1])
                    nx, ny = -dy / length, dx / length
                    mid = _interp_px(p1, p2, t_mid)
                    if (poly_cx - mid[0]) * nx + (poly_cy - mid[1]) * ny < 0:
                        nx, ny = -nx, -ny
                    arc_end = (g0[0] + nx * r, g0[1] + ny * r)
                    draw.line([g0, arc_end], fill=DETAIL, width=2)
                    import math as m
                    angle_start = m.atan2(g1[1] - g0[1], g1[0] - g0[0])
                    angle_end = m.atan2(arc_end[1] - g0[1], arc_end[0] - g0[0])
                    arc_pts = [
                        (g0[0] + r * m.cos(angle_start + (angle_end - angle_start) * i / 12),
                         g0[1] + r * m.sin(angle_start + (angle_end - angle_start) * i / 12))
                        for i in range(13)
                    ]
                    for i in range(len(arc_pts) - 1):
                        draw.line([arc_pts[i], arc_pts[i + 1]], fill=DETAIL, width=2)

                elif matching["type"] == "window":
                    nx, ny = -dy / length, dx / length
                    for off in (-3.5, 0.0, 3.5):
                        ox, oy = nx * off, ny * off
                        draw.line(
                            [(g0[0] + ox, g0[1] + oy), (g1[0] + ox, g1[1] + oy)],
                            fill=DETAIL, width=2,
                        )
    elif len(polygon) >= 3:
        pts = [_to_px(p) for p in polygon]
        draw.line(pts + [pts[0]], fill=WALL_C, width=WALL_W)
    else:
        draw.text((170, 250), "no floorplan polygon", fill=(150, 150, 150))

    # Dimension label color (lighter than walls so it doesn't clash)
    DIM_TEXT = (100, 120, 145)

    # Per-wall dimension labels near each wall midpoint
    for wall in walls:
        len_m = wall_lengths_m.get(wall["id"])
        if len_m is None:
            continue
        p1 = _to_px(wall["from"])
        p2 = _to_px(wall["to"])
        mx = (p1[0] + p2[0]) / 2
        my = (p1[1] + p2[1]) / 2
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = _math.hypot(dx, dy)
        if length > 1e-6:
            nx, ny = -dy / length, dx / length
            dot = (poly_cx - mx) * nx + (poly_cy - my) * ny
            ex, ey = (-nx, -ny) if dot > 0 else (nx, ny)
            lx = int(mx + ex * 16) - 10
            ly = int(my + ey * 16) - 5
            draw.text((lx, ly), f"{len_m:.1f}m", fill=DIM_TEXT)

    # Room centre label
    if width_m is not None and height_m is not None and len(polygon) >= 3:
        draw.text((int(poly_cx) - 14, int(poly_cy) - 14), "ROOM", fill=DIM_TEXT)
        draw.text((int(poly_cx) - 28, int(poly_cy) + 2),
                  f"~{width_m:.1f}m x {height_m:.1f}m", fill=DIM_TEXT)

    img.save(output_path)


def _append_trace(trace_path: Path, step: str, status: str, details: dict[str, Any]) -> None:
    entry = {
        "ts": _now_iso(),
        "step": step,
        "status": status,
        "details": details,
    }
    with trace_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _persist_input_video(video_url: str, input_dir: Path) -> dict[str, Any]:
    """
    Persist input source for debugging.
    - If local path exists: copy as input video.
    - Else: store source as external URL/path reference.
    """
    src = Path(video_url)
    if src.exists() and src.is_file():
        dst = input_dir / "video_input.mp4"
        shutil.copy2(src, dst)
        return {
            "source_type": "local_file",
            "source_path": str(src),
            "saved_path": str(dst),
            "size_bytes": dst.stat().st_size,
        }
    source_txt = input_dir / "source.txt"
    source_txt.write_text(video_url, encoding="utf-8")
    return {
        "source_type": "external_reference",
        "source_path": video_url,
        "saved_path": str(source_txt),
    }


def _extract_frames_ffmpeg(video_path: Path, frames_dir: Path, fps: int) -> dict[str, Any]:
    output_pattern = frames_dir / "frame_%04d.jpg"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps}",
        str(output_pattern),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return {
            "status": "error",
            "message": "ffmpeg executable not found in PATH.",
            "command": cmd,
        }

    frames = sorted(frames_dir.glob("frame_*.jpg"))
    if proc.returncode != 0:
        return {
            "status": "error",
            "message": "ffmpeg command failed.",
            "returncode": proc.returncode,
            "stderr": (proc.stderr or "").strip(),
            "stdout": (proc.stdout or "").strip(),
            "command": cmd,
            "frames_count": len(frames),
        }

    return {
        "status": "ok",
        "message": "Frames extracted with ffmpeg.",
        "frames_count": len(frames),
        "first_frame": str(frames[0]) if frames else None,
        "last_frame": str(frames[-1]) if frames else None,
        "command": cmd,
    }


def _queue_position(job_id: str) -> int | None:
    with _LOCK:
        try:
            return list(JOB_QUEUE).index(job_id) + 1
        except ValueError:
            return None


def _update_job(job_id: str, **fields: Any) -> None:
    with _LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job.update(fields)
        job["updatedAt"] = _now_iso()


_DEFAULT_RETRY_ACTION = "Re-capture with slower motion, more overlap, and stable lighting."

_ERROR_RECOMMENDED_ACTIONS: dict[str, str] = {
    "FAILED_SFM": "Structure-from-motion failed: use slower movement, more overlapping views, and brighter, even lighting.",
    "FAILED_FRAME_EXTRACTION": "Video could not be decoded: confirm the file is a supported format and ffmpeg is installed.",
    "FAILED_GEOMETRY_EXTRACTION": "No usable 3D geometry from the scan: re-film with more texture and baseline between frames.",
    "FAILED_INTERNAL": "Pipeline error: retry once; if it persists, use a shorter clip or lower FPS.",
}


def _mark_failed(job_id: str, code: str, message: str, retryable: bool = False) -> None:
    _log.error("job_id=%s FAILED code=%s retryable=%s msg=%s", job_id, code, retryable, message)
    action = _ERROR_RECOMMENDED_ACTIONS.get(code, _DEFAULT_RETRY_ACTION)
    _update_job(
        job_id,
        status="failed",
        finishedAt=_now_iso(),
        progress={"stage": "failed", "percent": 100},
        error={
            "code": code,
            "message": message,
            "retryable": retryable,
            "recommendedAction": action,
        },
    )


def _is_cancel_requested(job_id: str) -> bool:
    with _LOCK:
        job = JOBS.get(job_id) or {}
        return job.get("status") == "cancelling"


def submit_job(
    video_url: str,
    fps: int,
    estimate_dimensions: bool,
    idempotency_key: str | None = None,
    quality_tier: str = "standard",
) -> dict[str, Any]:
    with _LOCK:
        if idempotency_key and idempotency_key in IDEMPOTENCY_KEYS:
            existing = JOBS.get(IDEMPOTENCY_KEYS[idempotency_key])
            if existing:
                return existing

        job_id = uuid.uuid4().hex[:12]
        job = {
            "jobId": job_id,
            "status": "queued",
            "createdAt": _now_iso(),
            "updatedAt": _now_iso(),
            "videoUrl": video_url,
            "fps": fps,
            "estimateDimensions": estimate_dimensions,
            "qualityTier": quality_tier,
            "idempotencyKey": idempotency_key,
            "attempt": 1,
            "maxAttempts": 3,
            "progress": {"stage": "queued", "percent": 0},
            "result": None,
        }
        JOBS[job_id] = job
        JOB_QUEUE.append(job_id)
        if idempotency_key:
            IDEMPOTENCY_KEYS[idempotency_key] = job_id

    ensure_worker_started()
    _log.info("job_id=%s queued scan_session trace will be at %s", job_id, DATA_DIR / job_id / "pipeline_trace.jsonl")
    request_path = DATA_DIR / job_id / "request.json"
    _save_json(
        request_path,
        {
            "videoUrl": video_url,
            "fps": fps,
            "estimateDimensions": estimate_dimensions,
            "qualityTier": quality_tier,
            "idempotencyKey": idempotency_key,
        },
    )
    _update_job(job_id, queuePosition=_queue_position(job_id))
    return JOBS[job_id]


def cancel_job(job_id: str) -> dict[str, Any] | None:
    with _LOCK:
        job = JOBS.get(job_id)
        if not job:
            return None
        status = job.get("status")
        if status in {"done", "failed", "cancelled"}:
            return job
        if status == "queued":
            filtered = [x for x in JOB_QUEUE if x != job_id]
            JOB_QUEUE.clear()
            JOB_QUEUE.extend(filtered)
            job["status"] = "cancelled"
            job["finishedAt"] = _now_iso()
            job["progress"] = {"stage": "cancelled", "percent": 100}
            return job
        if status == "processing":
            job["status"] = "cancelling"
            return job
        return job


def _run_job(job_id: str) -> None:
    job = JOBS.get(job_id)
    if not job:
        return

    _log.info("job_id=%s pipeline START worker_thread=%s", job_id, threading.current_thread().name)
    video_url = str(job.get("videoUrl") or "")
    fps = int(job.get("fps") or 1)
    estimate_dimensions = bool(job.get("estimateDimensions"))

    job_dir = DATA_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_dir = job_dir / "01_input"
    frames_dir = job_dir / "02_frames"
    colmap_dir = job_dir / "03_colmap"
    open3d_dir = job_dir / "04_open3d"
    output_dir = job_dir / "05_output"
    for d in (input_dir, frames_dir, colmap_dir, open3d_dir, output_dir):
        d.mkdir(parents=True, exist_ok=True)
    trace_path = job_dir / "pipeline_trace.jsonl"

    _update_job(job_id, status="processing", startedAt=_now_iso(), progress={"stage": "persist_input", "percent": 5})
    _append_trace(trace_path, "job_init", "ok", {"job_dir": str(job_dir)})
    _log.info("job_id=%s stage=persist_input algorithm=file_copy_or_reference", job_id)

    input_info = _persist_input_video(video_url, input_dir)
    _save_json(input_dir / "input_info.json", input_info)
    _append_trace(trace_path, "input_persist", "ok", input_info)
    _log.info("job_id=%s input_persist source_type=%s", job_id, input_info.get("source_type"))
    if _is_cancel_requested(job_id):
        _update_job(job_id, status="cancelled", finishedAt=_now_iso(), progress={"stage": "cancelled", "percent": 100})
        return

    copied_video = input_dir / "video_input.mp4"
    _update_job(job_id, progress={"stage": "ffmpeg_extract", "percent": 15})
    _log.info("job_id=%s stage=ffmpeg_extract algorithm=ffmpeg fps=%s", job_id, fps)
    if copied_video.exists():
        frame_step = _extract_frames_ffmpeg(copied_video, frames_dir, fps=fps)
        frame_step["target_dir"] = str(frames_dir)
    else:
        frame_step = {
            "status": "skipped",
            "message": "No local input video file available for ffmpeg extraction.",
            "target_dir": str(frames_dir),
        }
    _save_json(frames_dir / "step_status.json", frame_step)
    _append_trace(trace_path, "frame_extraction", frame_step["status"], frame_step)
    _log.info(
        "job_id=%s frame_extraction status=%s frames_count=%s",
        job_id,
        frame_step.get("status"),
        frame_step.get("frames_count"),
    )
    if frame_step.get("status") == "error":
        _mark_failed(job_id, "FAILED_FRAME_EXTRACTION", str(frame_step.get("message") or "Frame extraction failed."), retryable=False)
        return
    if _is_cancel_requested(job_id):
        _update_job(job_id, status="cancelled", finishedAt=_now_iso(), progress={"stage": "cancelled", "percent": 100})
        return

    _update_job(job_id, progress={"stage": "colmap_dense", "percent": 40})
    _log.info("job_id=%s stage=colmap_dense algorithm=COLMAP_SfM_MVS", job_id)
    if frame_step.get("status") == "ok" and frame_step.get("frames_count", 0) >= 2:
        colmap_step = run_colmap_pipeline(frames_dir=frames_dir, colmap_dir=colmap_dir)
        colmap_step["target_dir"] = str(colmap_dir)
    else:
        colmap_step = {
            "status": "skipped",
            "message": "COLMAP skipped because frame extraction failed or produced <2 frames.",
            "target_dir": str(colmap_dir),
        }
    _save_json(colmap_dir / "step_status.json", colmap_step)
    _append_trace(trace_path, "colmap_reconstruction", colmap_step.get("status", "unknown"), colmap_step)
    _log.info("job_id=%s colmap_reconstruction status=%s", job_id, colmap_step.get("status"))
    if colmap_step.get("status") == "error":
        _mark_failed(
            job_id,
            "FAILED_SFM",
            str(colmap_step.get("message") or "COLMAP reconstruction failed."),
            retryable=True,
        )
        return
    if _is_cancel_requested(job_id):
        _update_job(job_id, status="cancelled", finishedAt=_now_iso(), progress={"stage": "cancelled", "percent": 100})
        return

    _update_job(job_id, progress={"stage": "open3d_floorplan", "percent": 65})
    _log.info("job_id=%s stage=open3d_floorplan algorithm=Open3D_plane_RANSAC pointcloud_selection", job_id)
    pointcloud_candidate = None
    for key in ("fused_ply", "sparse_ply"):
        candidate = colmap_step.get(key)
        if candidate and Path(candidate).exists():
            pointcloud_candidate = candidate
            break

    if pointcloud_candidate:
        open3d_step = extract_floorplan_from_pointcloud(pointcloud_path=pointcloud_candidate, output_dir=open3d_dir)
        open3d_step["target_dir"] = str(open3d_dir)
    else:
        open3d_step = {
            "status": "skipped",
            "message": "No usable pointcloud found from COLMAP (fused/sparse).",
            "target_dir": str(open3d_dir),
            "input_pointcloud": colmap_step.get("fused_ply") or colmap_step.get("sparse_ply"),
        }
    _save_json(open3d_dir / "step_status.json", open3d_step)
    _append_trace(trace_path, "open3d_extraction", open3d_step.get("status", "unknown"), open3d_step)
    _log.info("job_id=%s open3d_extraction status=%s", job_id, open3d_step.get("status"))

    detected_openings: list[dict[str, Any]] = []
    if frame_step.get("status") == "ok" and frame_step.get("frames_count", 0) >= 4:
        _log.info("job_id=%s stage=frame_analysis algorithm=OpenCV_contours_openings num_walls=4", job_id)
        detected_openings = analyze_frames_for_openings(frames_dir, num_walls=4)
    _save_json(frames_dir / "openings_detected.json", {"openings": detected_openings, "count": len(detected_openings)})
    _append_trace(trace_path, "frame_analysis", "ok", {"openings_detected": len(detected_openings), "openings": detected_openings})
    _log.info("job_id=%s frame_analysis openings_detected=%s", job_id, len(detected_openings))

    layout = open3d_step.get("layout") or _default_layout()
    layout["openings"] = detected_openings

    _update_job(job_id, progress={"stage": "scale_calibration", "percent": 78})
    _log.info("job_id=%s stage=scale_calibration algorithm=door_span_heuristic", job_id)
    calibration = estimate_scale_from_doors(
        detected_openings,
        default_span_scale=(layout.get("dimensions") or {}).get("scale_m_per_unit"),
    )
    layout_dimensions = layout.setdefault("dimensions", {})
    if calibration.get("status") == "calibrated":
        calibrated_scale = float(calibration["scale_m_per_unit"])
        layout_dimensions["scale_m_per_unit"] = round(calibrated_scale, 4)
        wall_lengths_m: dict[str, float] = {}
        for wall in layout.get("walls") or []:
            wf = wall.get("from") or [0.0, 0.0]
            wt = wall.get("to") or [0.0, 0.0]
            dx = float(wt[0]) - float(wf[0])
            dy = float(wt[1]) - float(wf[1])
            wall_lengths_m[wall["id"]] = round((dx * dx + dy * dy) ** 0.5 * calibrated_scale, 2)
        layout_dimensions["wall_lengths_m"] = wall_lengths_m
    layout["calibration"] = calibration
    _save_json(open3d_dir / "calibration.json", calibration)
    _append_trace(trace_path, "scale_calibration", calibration.get("status", "unknown"), calibration)

    _update_job(job_id, progress={"stage": "vision_labeling", "percent": 85})
    _log.info("job_id=%s stage=vision_labeling algorithm=room_label_heuristic samples=%s", job_id, 5)
    sampled_frames = [str(p) for p in sorted(frames_dir.glob("frame_*.jpg"))[::10][:5]]
    labeled_layout, label_info = label_rooms(layout, sampled_frames=sampled_frames)
    layout = labeled_layout
    _save_json(output_dir / "labeling_status.json", label_info)
    _append_trace(trace_path, "vision_labeling", label_info.get("status", "unknown"), label_info)

    _update_job(job_id, progress={"stage": "export_floorplan", "percent": 95})
    _log.info("job_id=%s stage=export_floorplan algorithm=SVG_PNG_DXF_export", job_id)
    layout_path = output_dir / "layout.json"
    svg_path = output_dir / "floorplan.svg"
    png_path = output_dir / "floorplan.png"
    dxf_path = output_dir / "floorplan.dxf"
    layout_path.write_text(json.dumps(layout, indent=2), encoding="utf-8")
    write_floorplan_svg(svg_path, layout)
    _write_preview_png(png_path, layout)
    dxf_status = {"status": "skipped", "reason": "not_attempted"}
    try:
        write_floorplan_dxf(dxf_path, layout)
        dxf_status = {"status": "ok", "path": str(dxf_path)}
    except Exception as e:
        dxf_status = {"status": "error", "error": str(e), "path": str(dxf_path)}
    _save_json(output_dir / "dxf_status.json", dxf_status)
    _append_trace(trace_path, "dxf_export", dxf_status.get("status", "unknown"), dxf_status)

    final_status = "done"
    warnings: list[str] = []
    if colmap_step.get("status") in {"partial"}:
        final_status = "partial"
        warnings.append("dense_reconstruction_unavailable_sparse_fallback_used")
    if open3d_step.get("status") in {"partial"}:
        final_status = "partial"
        warnings.append("open3d_partial_extraction")
    if open3d_step.get("status") == "skipped":
        _mark_failed(
            job_id,
            "FAILED_GEOMETRY_EXTRACTION",
            "No usable point cloud available for geometry extraction.",
            retryable=False,
        )
        return

    degradation_reason = "; ".join(warnings) if warnings else None
    _update_job(
        job_id,
        status=final_status,
        finishedAt=_now_iso(),
        progress={"stage": "completed", "percent": 100},
        result={
            "artifactBundleId": job_id,
            "layoutVersion": "2.0.0",
            "qualityTierProduced": job.get("qualityTier", "standard"),
            "warnings": warnings,
            "degradationReason": degradation_reason,
            "plan_png": str(png_path),
            "plan_svg": str(svg_path),
            "plan_dxf": str(dxf_path) if dxf_status.get("status") == "ok" else None,
            "layout_path": str(layout_path),
            "layout": layout,
            "artifacts": {
                "request": str(job_dir / "request.json"),
                "trace": str(trace_path),
                "input_dir": str(input_dir),
                "frames_dir": str(frames_dir),
                "colmap_dir": str(colmap_dir),
                "open3d_dir": str(open3d_dir),
                "output_dir": str(output_dir),
                "calibration": str(open3d_dir / "calibration.json"),
                "labeling_status": str(output_dir / "labeling_status.json"),
                "dxf_status": str(output_dir / "dxf_status.json"),
            },
        },
    )
    _append_trace(trace_path, "job_done", final_status, {"job_id": job_id, "status": final_status})
    _log.info("job_id=%s pipeline DONE status=%s warnings=%s", job_id, final_status, warnings)


def _worker_loop() -> None:
    while True:
        job_id = None
        with _LOCK:
            if JOB_QUEUE:
                job_id = JOB_QUEUE.popleft()
                for index, pending_id in enumerate(JOB_QUEUE, start=1):
                    if pending_id in JOBS:
                        JOBS[pending_id]["queuePosition"] = index
        if not job_id:
            time.sleep(0.25)
            continue
        try:
            _run_job(job_id)
        except Exception as exc:
            _log.exception("job_id=%s worker_loop unexpected error", job_id)
            _mark_failed(job_id, "FAILED_INTERNAL", str(exc), retryable=False)


def ensure_worker_started() -> None:
    global _WORKER_THREAD
    if _WORKER_THREAD and _WORKER_THREAD.is_alive():
        return
    _WORKER_THREAD = threading.Thread(target=_worker_loop, name="floorplan-worker", daemon=True)
    _WORKER_THREAD.start()


def create_and_run_job(video_url: str, fps: int, estimate_dimensions: bool) -> str:
    job = submit_job(video_url=video_url, fps=fps, estimate_dimensions=estimate_dimensions)
    job_id = str(job["jobId"])
    with _LOCK:
        filtered = [x for x in JOB_QUEUE if x != job_id]
        JOB_QUEUE.clear()
        JOB_QUEUE.extend(filtered)
    _run_job(job_id)
    return job_id


def get_job(job_id: str) -> dict[str, Any] | None:
    job = JOBS.get(job_id)
    if job:
        return job

    # Fallback: recover historical jobs from disk after service restart
    job_dir = DATA_DIR / job_id
    if not job_dir.exists():
        return None

    request_path = job_dir / "request.json"
    if not request_path.exists():
        return None

    try:
        request_payload = json.loads(request_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    output_dir = job_dir / "05_output"
    layout_path = output_dir / "layout.json"
    svg_path = output_dir / "floorplan.svg"
    png_path = output_dir / "floorplan.png"
    trace_path = job_dir / "pipeline_trace.jsonl"

    layout = None
    if layout_path.exists():
        try:
            layout = json.loads(layout_path.read_text(encoding="utf-8"))
        except Exception:
            layout = None

    recovered = {
        "jobId": job_id,
        "status": "done",
        "createdAt": None,
        "updatedAt": datetime.fromtimestamp(layout_path.stat().st_mtime, tz=timezone.utc).isoformat()
        if layout_path.exists()
        else _now_iso(),
        "attempt": 1,
        "maxAttempts": 3,
        "progress": {"stage": "completed", "percent": 100},
        "videoUrl": request_payload.get("videoUrl"),
        "fps": request_payload.get("fps"),
        "estimateDimensions": request_payload.get("estimateDimensions"),
        "result": {
            "artifactBundleId": job_id,
            "layoutVersion": "2.0.0",
            "qualityTierProduced": request_payload.get("qualityTier") or "standard",
            "warnings": [],
            "plan_png": str(png_path),
            "plan_svg": str(svg_path),
            "plan_dxf": str(output_dir / "floorplan.dxf") if (output_dir / "floorplan.dxf").exists() else None,
            "layout_path": str(layout_path),
            "layout": layout or _default_layout(),
            "artifacts": {
                "request": str(request_path),
                "trace": str(trace_path),
                "input_dir": str(job_dir / "01_input"),
                "frames_dir": str(job_dir / "02_frames"),
                "colmap_dir": str(job_dir / "03_colmap"),
                "open3d_dir": str(job_dir / "04_open3d"),
                "output_dir": str(output_dir),
                "calibration": str(job_dir / "04_open3d" / "calibration.json"),
                "labeling_status": str(output_dir / "labeling_status.json"),
                "dxf_status": str(output_dir / "dxf_status.json"),
            },
        },
    }
    JOBS[job_id] = recovered
    return recovered


def list_jobs(limit: int = 20) -> list[dict[str, Any]]:
    if not DATA_DIR.exists():
        return []

    job_dirs = [p for p in DATA_DIR.iterdir() if p.is_dir()]
    job_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    items: list[dict[str, Any]] = []
    for job_dir in job_dirs[: max(1, limit)]:
        job = get_job(job_dir.name)
        if job:
            items.append(job)
    return items


def get_pipeline_trace_tail(job_id: str, tail: int = 50) -> dict[str, Any]:
    """Last N JSONL records from pipeline_trace.jsonl (operator / debug UI)."""
    n = max(1, min(int(tail), 500))
    trace_path = DATA_DIR / job_id / "pipeline_trace.jsonl"
    if not trace_path.exists():
        return {
            "jobId": job_id,
            "tail": n,
            "totalLines": 0,
            "entries": [],
            "tracePath": str(trace_path),
        }
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    chunk = lines[-n:]
    entries: list[Any] = []
    for line in chunk:
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            entries.append({"raw": line[:800], "parse_error": True})
    return {
        "jobId": job_id,
        "tail": n,
        "totalLines": len(lines),
        "entries": entries,
        "tracePath": str(trace_path),
    }

