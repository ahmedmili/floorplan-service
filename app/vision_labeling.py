from __future__ import annotations

import json
import logging
import os
from collections import Counter
from pathlib import Path
from typing import Any
from urllib import error, request

_log = logging.getLogger(__name__)


def _heuristic_room_labels(rooms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labeled = []
    areas: list[tuple[int, float]] = []
    for i, room in enumerate(rooms):
        poly = room.get("polygon") or []
        if len(poly) < 3:
            areas.append((i, 0.0))
            continue
        area = 0.0
        for k in range(len(poly)):
            x1, y1 = poly[k]
            x2, y2 = poly[(k + 1) % len(poly)]
            area += x1 * y2 - x2 * y1
        areas.append((i, abs(area) / 2.0))

    order = sorted(areas, key=lambda x: x[1], reverse=True)
    default_names = ["living_room", "bedroom", "kitchen", "bathroom", "room"]
    by_index: dict[int, str] = {}
    for rank, (idx, _) in enumerate(order):
        by_index[idx] = default_names[min(rank, len(default_names) - 1)]

    for i, room in enumerate(rooms):
        enriched = dict(room)
        enriched["label"] = by_index.get(i, "room")
        enriched["label_confidence"] = 0.35
        enriched["label_source"] = "heuristic"
        labeled.append(enriched)
    return labeled


def _map_caption_to_label(caption: str) -> str:
    text = caption.lower()
    if any(k in text for k in ("toilet", "bath", "shower", "sink", "bathtub")):
        return "bathroom"
    if any(k in text for k in ("kitchen", "oven", "fridge", "microwave", "counter")):
        return "kitchen"
    if any(k in text for k in ("bed", "bedroom", "wardrobe", "nightstand")):
        return "bedroom"
    if any(k in text for k in ("sofa", "living room", "tv", "couch", "dining")):
        return "living_room"
    return "room"


def _hf_caption_for_image(image_path: str, token: str, model: str, timeout_s: float = 25.0) -> str | None:
    img = Path(image_path)
    if not img.exists():
        return None
    url = f"https://api-inference.huggingface.co/models/{model}"
    data = img.read_bytes()
    req = request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/octet-stream",
        },
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
    except error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", errors="ignore")
            payload = json.loads(detail)
            # Model can be warming up; treat as soft failure.
            if isinstance(payload, dict) and payload.get("error"):
                return None
        except Exception:
            pass
        return None
    except Exception:
        return None

    try:
        payload = json.loads(body)
    except Exception:
        return None

    if isinstance(payload, list) and payload:
        item = payload[0]
        if isinstance(item, dict):
            return str(item.get("generated_text") or "").strip() or None
    if isinstance(payload, dict):
        if "generated_text" in payload:
            return str(payload["generated_text"]).strip() or None
    return None


def _huggingface_room_labels(
    rooms: list[dict[str, Any]],
    sampled_frames: list[str],
) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
    token = os.getenv("VISION_API_KEY", "").strip()
    model = os.getenv("HF_MODEL", "Salesforce/blip-image-captioning-base").strip()
    if not token:
        return None, {
            "status": "fallback",
            "reason": "missing_vision_api_key",
            "provider": "huggingface",
            "model": model,
        }

    frames = [p for p in sampled_frames if Path(p).exists()][:3]
    if not frames:
        return None, {
            "status": "fallback",
            "reason": "no_sampled_frames",
            "provider": "huggingface",
            "model": model,
        }

    captions: list[str] = []
    for fp in frames:
        caption = _hf_caption_for_image(fp, token=token, model=model)
        if caption:
            captions.append(caption)

    if not captions:
        return None, {
            "status": "fallback",
            "reason": "no_hf_caption",
            "provider": "huggingface",
            "model": model,
            "frames_considered": len(frames),
        }

    inferred = [_map_caption_to_label(c) for c in captions]
    dominant = Counter(inferred).most_common(1)[0][0]
    heuristic_rooms = _heuristic_room_labels(rooms)
    labeled_rooms: list[dict[str, Any]] = []
    for i, room in enumerate(heuristic_rooms):
        enriched = dict(room)
        if i == 0:
            enriched["label"] = dominant
            enriched["label_confidence"] = 0.62
        else:
            enriched["label_confidence"] = max(0.35, float(enriched.get("label_confidence", 0.35)) - 0.05)
        enriched["label_source"] = "vision_huggingface"
        labeled_rooms.append(enriched)

    return labeled_rooms, {
        "status": "ok",
        "reason": "huggingface_caption_labeling",
        "provider": "huggingface",
        "model": model,
        "frames_considered": len(frames),
        "captions": captions,
    }


def label_rooms(
    layout: dict[str, Any],
    sampled_frames: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Optional room labeling adapter.
    - Disabled by default (VISION_ENABLED=0).
    - Heuristic fallback is used when enabled but no provider integration is configured.
    """
    enabled = os.getenv("VISION_ENABLED", "0").lower() in {"1", "true", "yes", "on"}
    provider = os.getenv("VISION_PROVIDER", "heuristic").lower()
    _log.info("vision_labeling enabled=%s provider=%s frames_sampled=%s", enabled, provider, len(sampled_frames or []))

    if not enabled:
        return layout, {
            "status": "skipped",
            "reason": "vision_disabled",
            "provider": provider,
        }

    rooms = layout.get("rooms") or []
    if not rooms:
        return layout, {
            "status": "skipped",
            "reason": "no_rooms",
            "provider": provider,
        }

    sampled = sampled_frames or []
    if provider == "huggingface":
        labeled_rooms, info = _huggingface_room_labels(rooms, sampled)
        if labeled_rooms is None:
            labeled_rooms = _heuristic_room_labels(rooms)
            info["fallback_label_source"] = "heuristic"
            labeled_layout = dict(layout)
            labeled_layout["rooms"] = labeled_rooms
            return labeled_layout, info
        labeled_layout = dict(layout)
        labeled_layout["rooms"] = labeled_rooms
        return labeled_layout, info

    labeled_rooms = _heuristic_room_labels(rooms)
    labeled_layout = dict(layout)
    labeled_layout["rooms"] = labeled_rooms
    return labeled_layout, {
        "status": "ok",
        "reason": "heuristic_room_labeling",
        "provider": provider,
        "frames_considered": len(sampled),
    }

