from __future__ import annotations

from statistics import median
from typing import Any


def estimate_scale_from_doors(
    openings: list[dict[str, Any]],
    default_span_scale: float | None = None,
    min_confidence: float = 0.45,
) -> dict[str, Any]:
    """
    Estimate absolute scale (m/unit) from detected door widths.

    Uses a 0.9m prior for standard door width and robust median aggregation.
    """
    door_width_prior_m = 0.9
    candidates: list[float] = []
    confidences: list[float] = []

    for op in openings:
        if op.get("type") != "door":
            continue
        width_norm = float(op.get("width", 0.0) or 0.0)
        if width_norm <= 1e-6:
            continue
        cand_scale = door_width_prior_m / width_norm
        if 1.0 <= cand_scale <= 20.0:
            candidates.append(cand_scale)
            confidences.append(float(op.get("confidence", 0.5) or 0.5))

    if not candidates:
        return {
            "status": "fallback",
            "reason": "no_door_candidates",
            "scale_m_per_unit": default_span_scale,
            "confidence": 0.0,
            "samples": 0,
        }

    scale = float(median(candidates))
    confidence = sum(confidences) / max(1, len(confidences))

    if confidence < min_confidence:
        return {
            "status": "fallback",
            "reason": "low_confidence",
            "scale_m_per_unit": default_span_scale,
            "confidence": round(confidence, 3),
            "samples": len(candidates),
            "estimated_scale_m_per_unit": round(scale, 4),
        }

    return {
        "status": "calibrated",
        "reason": "door_width_prior",
        "scale_m_per_unit": round(scale, 4),
        "confidence": round(confidence, 3),
        "samples": len(candidates),
        "door_width_prior_m": door_width_prior_m,
    }

