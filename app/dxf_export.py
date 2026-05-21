from __future__ import annotations

from pathlib import Path
from typing import Any


def _to_world(p: list[float], scale_m_per_unit: float) -> tuple[float, float]:
    return float(p[0]) * scale_m_per_unit, float(p[1]) * scale_m_per_unit


def write_floorplan_dxf(output_path: Path, layout: dict[str, Any]) -> None:
    try:
        import ezdxf
    except Exception as exc:
        raise RuntimeError("ezdxf is required for DXF export") from exc

    doc = ezdxf.new(setup=True)
    msp = doc.modelspace()

    for layer in ("WALLS", "DOORS", "WINDOWS", "ROOM_LABELS", "DIMENSIONS"):
        if layer not in doc.layers:
            doc.layers.new(name=layer)

    dimensions = layout.get("dimensions") or {}
    scale = float(dimensions.get("scale_m_per_unit") or 1.0)
    walls = layout.get("walls") or []
    rooms = layout.get("rooms") or []
    openings = layout.get("openings") or []
    wall_lengths = dimensions.get("wall_lengths_m") or {}
    walls_by_id = {w.get("id"): w for w in walls}

    for wall in walls:
        p1 = wall.get("from")
        p2 = wall.get("to")
        if not p1 or not p2:
            continue
        msp.add_line(_to_world(p1, scale), _to_world(p2, scale), dxfattribs={"layer": "WALLS"})

    for op in openings:
        wall = walls_by_id.get(op.get("wall_id"))
        if not wall:
            continue
        p1 = wall.get("from")
        p2 = wall.get("to")
        if not p1 or not p2:
            continue
        pos = float(op.get("position") or 0.5)
        width = float(op.get("width") or 0.12)
        t0 = max(0.05, pos - width / 2)
        t1 = min(0.95, pos + width / 2)
        g0 = [p1[0] + (p2[0] - p1[0]) * t0, p1[1] + (p2[1] - p1[1]) * t0]
        g1 = [p1[0] + (p2[0] - p1[0]) * t1, p1[1] + (p2[1] - p1[1]) * t1]
        layer = "DOORS" if op.get("type") == "door" else "WINDOWS"
        msp.add_line(_to_world(g0, scale), _to_world(g1, scale), dxfattribs={"layer": layer})

    for room in rooms:
        poly = room.get("polygon") or []
        if not poly:
            continue
        cx = sum(float(p[0]) for p in poly) / len(poly)
        cy = sum(float(p[1]) for p in poly) / len(poly)
        label = room.get("label") or room.get("id") or "room"
        msp.add_text(
            str(label),
            dxfattribs={"height": 0.25, "layer": "ROOM_LABELS"},
        ).set_placement(_to_world([cx, cy], scale))

    for wall in walls:
        wid = wall.get("id")
        if wid not in wall_lengths:
            continue
        p1 = wall.get("from")
        p2 = wall.get("to")
        if not p1 or not p2:
            continue
        mx = (float(p1[0]) + float(p2[0])) / 2
        my = (float(p1[1]) + float(p2[1])) / 2
        msp.add_text(
            f"{float(wall_lengths[wid]):.2f}m",
            dxfattribs={"height": 0.18, "layer": "DIMENSIONS"},
        ).set_placement(_to_world([mx, my], scale))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(output_path))

