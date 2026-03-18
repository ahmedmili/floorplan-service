from pathlib import Path
from typing import Any

import json
import math
import os

# Assumption: the longest wall in the room equals this many metres.
# Adjustable via env var FLOORPLAN_SPAN_M.
_DEFAULT_SPAN_M = 5.0


def _compute_dimensions(walls: list[dict], polygon: list) -> dict:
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
    scale = span_m / max(max_len, 1e-6)

    wall_lengths_m = {wid: round(d * scale, 2) for wid, d in lengths_norm.items()}

    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]
    width_m  = round((max(xs) - min(xs)) * scale, 2) if xs else 0.0
    height_m = round((max(ys) - min(ys)) * scale, 2) if ys else 0.0

    return {
        "scale_m_per_unit": round(scale, 4),
        "assumed_span_m": span_m,
        "width_m": width_m,
        "height_m": height_m,
        "wall_lengths_m": wall_lengths_m,
        "note": "estimated – no absolute scale reference",
    }


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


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

    # Use a stable oriented rectangle footprint instead of raw convex hull.
    # This gives cleaner floorplan geometry for early versions.
    rect = cv2.minAreaRect(pts2d.reshape(-1, 1, 2))
    rect_pts = cv2.boxPoints(rect).astype(np.float32)
    min_xy = rect_pts.min(axis=0)
    max_xy = rect_pts.max(axis=0)
    span = max_xy - min_xy
    span[span == 0] = 1.0
    norm_hull = (rect_pts - min_xy) / span

    polygon = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in norm_hull]

    # Derive 4 walls from the 4 corners of the rectangle (consecutive segments)
    walls = []
    n = len(polygon)
    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]
        walls.append({
            "id": f"wall_{i + 1}",
            "from": a,
            "to": b,
            "thickness": 0.15,
        })

    dimensions = _compute_dimensions(walls, polygon)

    layout = {
        "rooms": [{"id": "room_1", "polygon": polygon}],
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

