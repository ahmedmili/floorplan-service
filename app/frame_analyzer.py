"""
Analyse les frames extraites de la vidéo pour détecter des candidates
portes et fenêtres par analyse de contours OpenCV.

Heuristique :
- Frames divisées en N segments (un par mur).
- Dans chaque segment, on cherche des contours rectangulaires :
    - Porte : rectangle portrait (aspect 0.25-0.9), tiers inférieur du frame.
    - Fenêtre : rectangle paysage (aspect 1.5-6.0), moitié supérieure/centrale.
- La position horizontale (cx) du contour dans le frame approx.
  la position le long du mur correspondant.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)


def analyze_frames_for_openings(
    frames_dir: Path,
    num_walls: int = 4,
) -> list[dict[str, Any]]:
    """
    Returns a list of detected openings::

        [
          {"type": "door"|"window", "wall_id": "wall_1".."wall_4",
           "position": 0.0-1.0, "width": float},
          ...
        ]

    Returns empty list if cv2/numpy are missing or no frames found.
    """
    _log.info("OpenCV opening detection frames_dir=%s num_walls=%s", frames_dir, num_walls)
    try:
        import cv2
        import numpy as np
    except ImportError:
        return []

    frame_files = sorted(frames_dir.glob("frame_*.jpg"))
    if len(frame_files) < num_walls:
        return []

    n = len(frame_files)
    seg_size = max(1, n // num_walls)
    openings: list[dict[str, Any]] = []

    for wall_idx in range(num_walls):
        wall_id = f"wall_{wall_idx + 1}"
        seg_start = wall_idx * seg_size
        seg_end = min(seg_start + seg_size, n)
        seg_frames = frame_files[seg_start:seg_end]

        step = max(1, len(seg_frames) // 5)
        sampled = seg_frames[::step][:5]

        door_samples: list[dict[str, float]] = []
        window_samples: list[dict[str, float]] = []

        for fp in sampled:
            img = cv2.imread(str(fp))
            if img is None:
                continue
            h, w = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blur, 30, 120)
            kernel = np.ones((3, 3), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=1)

            contours, _ = cv2.findContours(
                edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < h * w * 0.015:
                    continue
                bx, by, bw_c, bh_c = cv2.boundingRect(cnt)
                if bw_c < 15 or bh_c < 15:
                    continue
                aspect = bw_c / bh_c
                cx = (bx + bw_c / 2) / w   # 0→1 horizontal position in frame
                cy = (by + bh_c / 2) / h   # 0→1 vertical position in frame

                # Door: taller than wide, lower 65% of frame
                if 0.25 < aspect < 0.9 and cy > 0.35 and bh_c > h * 0.3:
                    door_samples.append(
                        {
                            "x": cx,
                            "width_norm": max(0.06, min(0.28, bw_c / max(1, w))),
                            "height_norm": max(0.2, min(0.95, bh_c / max(1, h))),
                            "area_ratio": area / max(1.0, (h * w)),
                            "frame_idx": float(seg_start),
                        }
                    )

                # Window: wider than tall, upper/mid frame
                elif 1.5 < aspect < 6.0 and 0.1 < cy < 0.6 and bw_c > w * 0.1:
                    window_samples.append(
                        {
                            "x": cx,
                            "width_norm": max(0.08, min(0.35, bw_c / max(1, w))),
                            "height_norm": max(0.05, min(0.5, bh_c / max(1, h))),
                            "area_ratio": area / max(1.0, (h * w)),
                            "frame_idx": float(seg_start),
                        }
                    )

        if door_samples:
            xs = [s["x"] for s in door_samples]
            ws = [s["width_norm"] for s in door_samples]
            hs = [s["height_norm"] for s in door_samples]
            conf = min(1.0, len(door_samples) / 5.0)
            pos = float(np.median(xs))
            openings.append({
                "type": "door",
                "wall_id": wall_id,
                "position": round(pos, 3),
                "width": round(float(np.median(ws)), 3),
                "height_norm": round(float(np.median(hs)), 3),
                "confidence": round(0.45 + conf * 0.45, 3),
                "samples": len(door_samples),
            })

        if window_samples:
            xs = [s["x"] for s in window_samples]
            ws = [s["width_norm"] for s in window_samples]
            hs = [s["height_norm"] for s in window_samples]
            conf = min(1.0, len(window_samples) / 5.0)
            pos = float(np.median(xs))
            openings.append({
                "type": "window",
                "wall_id": wall_id,
                "position": round(pos, 3),
                "width": round(float(np.median(ws)), 3),
                "height_norm": round(float(np.median(hs)), 3),
                "confidence": round(0.4 + conf * 0.4, 3),
                "samples": len(window_samples),
            })

    _log.info("OpenCV opening detection done total_openings=%s", len(openings))
    return openings
