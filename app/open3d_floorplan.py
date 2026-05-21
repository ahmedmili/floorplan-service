from pathlib import Path
from typing import Any

import json
import logging
import math
import os

_log = logging.getLogger(__name__)

# Assumption: the longest wall in the room equals this many metres.
# Adjustable via env var FLOORPLAN_SPAN_M.
_DEFAULT_SPAN_M = 5.0


def _compute_dimensions(
    walls: list[dict],
    polygons: list[list[list[float]]],
    forced_scale: float | None = None,
    scale_note: str | None = None,
) -> dict:
    """
    Estimates real-world dimensions from normalised coordinates.
    Scale is derived by assuming the longest wall ≈ FLOORPLAN_SPAN_M metres.
    """
    span_m = float(os.getenv("FLOORPLAN_SPAN_M", str(_DEFAULT_SPAN_M)))

    lengths_norm: dict[str, float] = {}
    for w in walls:
        d = math.hypot(w["to"][0] - w["from"][0], w["to"][1] - w["from"][1])
        lengths_norm[w["id"]] = d

    max_len = max(lengths_norm.values(), default=1.0)
    if forced_scale is not None and forced_scale > 0:
        scale = forced_scale
        note = scale_note or "calibrated scale"
    else:
        scale = span_m / max(max_len, 1e-6)
        note = "estimated – no absolute scale reference"

    wall_lengths_m = {wid: round(d * scale, 2) for wid, d in lengths_norm.items()}

    xs = [float(p[0]) for poly in polygons for p in poly]
    ys = [float(p[1]) for poly in polygons for p in poly]
    width_m  = round((max(xs) - min(xs)) * scale, 2) if xs else 0.0
    height_m = round((max(ys) - min(ys)) * scale, 2) if ys else 0.0

    return {
        "scale_m_per_unit": round(scale, 4),
        "assumed_span_m": span_m,
        "width_m": width_m,
        "height_m": height_m,
        "wall_lengths_m": wall_lengths_m,
        "note": note,
    }


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _fallback_rectangle_layout(pts2d, cv2) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rect = cv2.minAreaRect(pts2d.reshape(-1, 1, 2))
    rect_pts = cv2.boxPoints(rect).astype("float32")
    min_xy = rect_pts.min(axis=0)
    max_xy = rect_pts.max(axis=0)
    span = max_xy - min_xy
    span[span == 0] = 1.0
    norm_hull = (rect_pts - min_xy) / span
    polygon = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in norm_hull]
    rooms = [{"id": "room_1", "polygon": polygon}]
    walls: list[dict[str, Any]] = []
    for i in range(len(polygon)):
        walls.append(
            {
                "id": f"wall_{i + 1}",
                "from": polygon[i],
                "to": polygon[(i + 1) % len(polygon)],
                "thickness": 0.15,
                "wall_type": "external",
            }
        )
    return rooms, walls


def extract_floorplan_from_pointcloud(pointcloud_path: str, output_dir: Path) -> dict[str, Any]:
    """
    Minimal Open3D extraction:
    - load point cloud (.ply)
    - detect dominant plane (RANSAC)
    - project inlier points to 2D
    - build convex hull as room polygon (normalized)
    """
    try:
        import open3d as o3d
    except Exception as e:
        return {
            "status": "error",
            "message": "open3d package is not installed.",
            "error": str(e),
        }
    try:
        import numpy as np
    except Exception as e:
        return {
            "status": "error",
            "message": "numpy package is not installed.",
            "error": str(e),
        }
    try:
        import cv2
    except Exception as e:
        return {
            "status": "error",
            "message": "opencv-python package is not installed.",
            "error": str(e),
        }

    pcd_path = Path(pointcloud_path)
    if not pcd_path.exists():
        return {"status": "error", "message": "Point cloud file does not exist.", "path": str(pcd_path)}

    output_dir.mkdir(parents=True, exist_ok=True)
    _log.info("Open3D floorplan extract ply=%s", pcd_path)
    pcd = o3d.io.read_point_cloud(str(pcd_path))
    if pcd.is_empty():
        return {"status": "error", "message": "Point cloud is empty.", "path": str(pcd_path)}

    down = pcd.voxel_down_sample(voxel_size=0.05)
    if down.is_empty():
        return {"status": "error", "message": "Downsampled cloud is empty.", "path": str(pcd_path)}

    plane_model, inliers = down.segment_plane(
        distance_threshold=0.05,
        ransac_n=3,
        num_iterations=1500,
    )
    _log.info("Open3D algorithm=segment_plane_RANSAC inliers=%s voxel_down_sample=0.05", len(inliers))
    if not inliers:
        return {"status": "error", "message": "No dominant plane detected by RANSAC."}

    inlier_cloud = down.select_by_index(inliers)
    o3d.io.write_point_cloud(str(output_dir / "plane_inliers.ply"), inlier_cloud)

    points = np.asarray(inlier_cloud.points)
    normal = np.array(plane_model[:3], dtype=float)
    normal_norm = np.linalg.norm(normal)
    if normal_norm == 0:
        return {"status": "error", "message": "Invalid plane normal."}
    normal /= normal_norm

    # Build 2D basis vectors on plane
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(normal, ref)) > 0.95:
        ref = np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, ref)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    v /= np.linalg.norm(v)

    origin = points.mean(axis=0)
    rel = points - origin
    x2d = rel @ u
    y2d = rel @ v
    pts2d = np.column_stack([x2d, y2d]).astype(np.float32)

    if pts2d.shape[0] < 3:
        return {"status": "error", "message": "Not enough projected points for hull."}

    min_xy = pts2d.min(axis=0)
    max_xy = pts2d.max(axis=0)
    span = max_xy - min_xy
    span[span == 0] = 1.0
    norm_pts = (pts2d - min_xy) / span

    canvas_size = 768
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    pix = (norm_pts * (canvas_size - 1)).astype(np.int32)
    pix[:, 1] = (canvas_size - 1) - pix[:, 1]
    canvas[pix[:, 1], pix[:, 0]] = 255

    kernel = np.ones((5, 5), np.uint8)
    canvas = cv2.dilate(canvas, kernel, iterations=2)
    canvas = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, kernel, iterations=2)

    num_labels, labels = cv2.connectedComponents(canvas)
    rooms: list[dict[str, Any]] = []
    walls: list[dict[str, Any]] = []
    wall_idx = 1
    component_contours = []

    for label_id in range(1, num_labels):
        mask = np.where(labels == label_id, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < canvas_size * canvas_size * 0.01:
            continue
        epsilon = 0.01 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) < 3:
            continue
        poly = []
        for p in approx[:, 0, :]:
            x = float(p[0]) / (canvas_size - 1)
            y = 1.0 - float(p[1]) / (canvas_size - 1)
            poly.append([round(max(0.0, min(1.0, x)), 4), round(max(0.0, min(1.0, y)), 4)])
        rooms.append({"id": f"room_{len(rooms) + 1}", "polygon": poly})
        component_contours.append(contour)
        for i in range(len(poly)):
            walls.append(
                {
                    "id": f"wall_{wall_idx}",
                    "from": poly[i],
                    "to": poly[(i + 1) % len(poly)],
                    "thickness": 0.15,
                    "wall_type": "external",
                }
            )
            wall_idx += 1

    # Interior wall candidates from Hough lines on occupancy edges.
    edges = cv2.Canny(canvas, 50, 140)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=85, minLineLength=70, maxLineGap=18)
    if lines is not None:
        added = 0
        for line in lines[:60]:
            x1, y1, x2, y2 = line[0]
            dx = x2 - x1
            dy = y2 - y1
            length = math.hypot(dx, dy)
            if length < 90:
                continue
            p1 = [round(x1 / (canvas_size - 1), 4), round(1.0 - y1 / (canvas_size - 1), 4)]
            p2 = [round(x2 / (canvas_size - 1), 4), round(1.0 - y2 / (canvas_size - 1), 4)]
            if any(math.hypot(p1[0] - w["from"][0], p1[1] - w["from"][1]) < 0.02 for w in walls):
                continue
            walls.append(
                {
                    "id": f"wall_{wall_idx}",
                    "from": p1,
                    "to": p2,
                    "thickness": 0.1,
                    "wall_type": "interior",
                }
            )
            wall_idx += 1
            added += 1
            if added >= 8:
                break

    used_fallback = False
    if not rooms or not walls:
        rooms, walls = _fallback_rectangle_layout(pts2d, cv2)
        used_fallback = True

    polygons = [r["polygon"] for r in rooms]
    dimensions = _compute_dimensions(
        walls,
        polygons,
    )

    layout = {
        "rooms": rooms,
        "walls": walls,
        "openings": [],
        "dimensions": dimensions,
    }

    _save_json(output_dir / "layout_open3d.json", layout)
    _save_json(
        output_dir / "plane_model.json",
        {
            "plane_model": [float(x) for x in plane_model],
            "inliers_count": int(len(inliers)),
            "pointcloud_path": str(pcd_path),
            "rooms_detected": len(rooms),
            "walls_detected": len(walls),
            "fallback_used": used_fallback,
        },
    )

    min_inliers = int(os.getenv("OPEN3D_MIN_INLIERS", "80"))
    if int(len(inliers)) < min_inliers:
        return {
            "status": "partial",
            "message": "Open3D extraction finished but quality is low (insufficient inliers).",
            "input_pointcloud": str(pcd_path),
            "plane_inliers_ply": str(output_dir / "plane_inliers.ply"),
            "layout_path": str(output_dir / "layout_open3d.json"),
            "plane_model_path": str(output_dir / "plane_model.json"),
            "inliers_count": int(len(inliers)),
            "min_inliers_required": min_inliers,
            "layout": layout,
        }

    return {
        "status": "ok",
        "message": "Open3D extraction finished.",
        "input_pointcloud": str(pcd_path),
        "plane_inliers_ply": str(output_dir / "plane_inliers.ply"),
        "layout_path": str(output_dir / "layout_open3d.json"),
        "plane_model_path": str(output_dir / "plane_model.json"),
        "inliers_count": int(len(inliers)),
        "min_inliers_required": min_inliers,
        "layout": layout,
    }

