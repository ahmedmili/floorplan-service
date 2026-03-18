"""
SVG export pour le plan de sol 2D.
Symboles architecturaux standards :
  - Porte  : gap dans le mur + ligne feuille + arc de balayage (quart de cercle)
  - Fenêtre : gap dans le mur + 3 lignes parallèles représentant le vitrage
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any


# ── helpers géométriques ──────────────────────────────────────────────────────

def _to_canvas(p: list, size: int, margin: int) -> tuple[float, float]:
    x = max(0.0, min(1.0, float(p[0])))
    y = max(0.0, min(1.0, float(p[1])))
    return (
        margin + x * (size - 2 * margin),
        margin + (1.0 - y) * (size - 2 * margin),
    )


def _interp(p1: tuple[float, float], p2: tuple[float, float], t: float) -> tuple[float, float]:
    return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))


def _wall_gaps(openings_on_wall: list[dict]) -> list[tuple[float, float]]:
    """Retourne les intervalles [t0, t1] le long du mur à laisser ouverts (triés et fusionnés)."""
    raw: list[tuple[float, float]] = []
    for op in openings_on_wall:
        t = op["position"]
        w = op["width"]
        t0 = max(0.05, t - w / 2)
        t1 = min(0.95, t + w / 2)
        if t1 > t0:
            raw.append((t0, t1))
    raw.sort()
    merged: list[list[float]] = []
    for t0, t1 in raw:
        if merged and t0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], t1)
        else:
            merged.append([t0, t1])
    return [(a, b) for a, b in merged]


# ── segments de mur avec trouées ─────────────────────────────────────────────

def _wall_lines(
    px1: float, py1: float, px2: float, py2: float,
    gaps: list[tuple[float, float]],
    stroke: str,
    sw: int,
) -> list[str]:
    elems: list[str] = []
    prev = 0.0
    for t0, t1 in gaps:
        if t0 > prev + 0.001:
            s = _interp((px1, py1), (px2, py2), prev)
            e = _interp((px1, py1), (px2, py2), t0)
            elems.append(
                f'  <line x1="{s[0]:.1f}" y1="{s[1]:.1f}" x2="{e[0]:.1f}" y2="{e[1]:.1f}"'
                f' stroke="{stroke}" stroke-width="{sw}" stroke-linecap="square"/>'
            )
        prev = t1
    if prev < 0.999:
        s = _interp((px1, py1), (px2, py2), prev)
        elems.append(
            f'  <line x1="{s[0]:.1f}" y1="{s[1]:.1f}" x2="{px2:.1f}" y2="{py2:.1f}"'
            f' stroke="{stroke}" stroke-width="{sw}" stroke-linecap="square"/>'
        )
    return elems


# ── symbole porte ─────────────────────────────────────────────────────────────

def _door_elems(
    px1: float, py1: float, px2: float, py2: float,
    gap: tuple[float, float],
    poly_cx: float, poly_cy: float,
    color: str = "#3d4b5e",
    sw: float = 1.5,
) -> list[str]:
    """
    Symbole architectural porte :
      - feuille de porte (tiret) de la charnière jusqu'à la position ouverte
      - arc de balayage quart-de-cercle depuis la position fermée
    La charnière est au début du gap (t0), la porte s'ouvre vers l'intérieur.
    """
    t0, t1 = gap
    g0 = _interp((px1, py1), (px2, py2), t0)  # charnière
    g1 = _interp((px1, py1), (px2, py2), t1)  # bord libre (fermé)

    r = math.hypot(g1[0] - g0[0], g1[1] - g0[1])
    if r < 4:
        return []

    dx, dy = px2 - px1, py2 - py1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return []

    # Perpendiculaire (vers l'intérieur de la pièce)
    nx, ny = -dy / length, dx / length
    mid = _interp((px1, py1), (px2, py2), (t0 + t1) / 2)
    if (poly_cx - mid[0]) * nx + (poly_cy - mid[1]) * ny < 0:
        nx, ny = -nx, -ny

    arc_end = (g0[0] + nx * r, g0[1] + ny * r)

    # sweep-flag=0 : sens horaire en SVG (y vers le bas)
    # On recalcule le flag pour que l'arc balaye vers arc_end correctement
    # cross product du vecteur g0→g1 avec g0→arc_end
    v1x, v1y = g1[0] - g0[0], g1[1] - g0[1]
    v2x, v2y = arc_end[0] - g0[0], arc_end[1] - g0[1]
    cross = v1x * v2y - v1y * v2x
    sweep = 0 if cross >= 0 else 1

    return [
        # Feuille de porte ouverte
        f'  <line x1="{g0[0]:.1f}" y1="{g0[1]:.1f}"'
        f' x2="{arc_end[0]:.1f}" y2="{arc_end[1]:.1f}"'
        f' stroke="{color}" stroke-width="{sw}"/>',
        # Arc de balayage
        f'  <path d="M {g1[0]:.1f},{g1[1]:.1f}'
        f' A {r:.1f},{r:.1f} 0 0,{sweep} {arc_end[0]:.1f},{arc_end[1]:.1f}"'
        f' stroke="{color}" stroke-width="{sw}" fill="none"/>',
    ]


# ── symbole fenêtre ───────────────────────────────────────────────────────────

def _window_elems(
    px1: float, py1: float, px2: float, py2: float,
    gap: tuple[float, float],
    color: str = "#3d4b5e",
    sw: float = 1.5,
) -> list[str]:
    """
    Symbole architectural fenêtre :
      3 lignes parallèles au mur dans le gap, décalées perpendiculairement
      (représente cadre + vitrage).
    """
    t0, t1 = gap
    g0 = _interp((px1, py1), (px2, py2), t0)
    g1 = _interp((px1, py1), (px2, py2), t1)

    dx, dy = px2 - px1, py2 - py1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return []
    nx, ny = -dy / length, dx / length  # perpendiculaire

    elems: list[str] = []
    offsets = [-3.5, 0.0, 3.5]  # pixels perpendiculaires au mur
    for off in offsets:
        ox, oy = nx * off, ny * off
        elems.append(
            f'  <line x1="{g0[0]+ox:.1f}" y1="{g0[1]+oy:.1f}"'
            f' x2="{g1[0]+ox:.1f}" y2="{g1[1]+oy:.1f}"'
            f' stroke="{color}" stroke-width="{sw}" stroke-linecap="butt"/>'
        )
    return elems


# ── lignes de cote (dimension annotations) ───────────────────────────────────

def _dimension_line_elems(
    px1: float, py1: float, px2: float, py2: float,
    label: str,
    poly_cx: float, poly_cy: float,
    color: str = "#3d4b5e",
    offset: float = 16.0,
) -> list[str]:
    """
    Ligne de cote architecturale extérieure au mur :
      ← serifs ──── label ──── serifs →
    Décalée vers l'extérieur de la pièce de `offset` pixels.
    """
    dx, dy = px2 - px1, py2 - py1
    length = math.hypot(dx, dy)
    if length < 8:
        return []

    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux  # perpendiculaire gauche

    # Direction extérieure (opposée au centroïde)
    mid_x, mid_y = (px1 + px2) / 2, (py1 + py2) / 2
    dot = (poly_cx - mid_x) * nx + (poly_cy - mid_y) * ny
    ex, ey = (-nx, -ny) if dot > 0 else (nx, ny)

    d1x, d1y = px1 + ex * offset, py1 + ey * offset
    d2x, d2y = px2 + ex * offset, py2 + ey * offset

    tx, ty = (d1x + d2x) / 2, (d1y + d2y) / 2
    angle = math.degrees(math.atan2(dy, dx))
    if angle > 90 or angle < -90:
        angle += 180

    serif = 4.0
    return [
        # Ligne principale
        f'  <line x1="{d1x:.1f}" y1="{d1y:.1f}" x2="{d2x:.1f}" y2="{d2y:.1f}"'
        f' stroke="{color}" stroke-width="0.9" opacity="0.75"/>',
        # Serif extrémité 1
        f'  <line x1="{px1 + ex*(offset-serif):.1f}" y1="{py1 + ey*(offset-serif):.1f}"'
        f' x2="{px1 + ex*(offset+serif):.1f}" y2="{py1 + ey*(offset+serif):.1f}"'
        f' stroke="{color}" stroke-width="0.9" opacity="0.75"/>',
        # Serif extrémité 2
        f'  <line x1="{px2 + ex*(offset-serif):.1f}" y1="{py2 + ey*(offset-serif):.1f}"'
        f' x2="{px2 + ex*(offset+serif):.1f}" y2="{py2 + ey*(offset+serif):.1f}"'
        f' stroke="{color}" stroke-width="0.9" opacity="0.75"/>',
        # Texte
        f'  <text x="{tx:.1f}" y="{ty:.1f}"'
        f' transform="rotate({angle:.1f},{tx:.1f},{ty:.1f})"'
        f' text-anchor="middle" dominant-baseline="middle"'
        f' font-size="8.5" font-family="Arial,sans-serif"'
        f' fill="{color}" opacity="0.85" dy="-5">{label}</text>',
    ]


# ── export principal ──────────────────────────────────────────────────────────

def write_floorplan_svg(output_path: Path, layout: dict[str, Any]) -> None:
    SIZE = 512
    MARGIN = 50        # larger margin to leave room for dimension annotations

    # ── palette référence ────────────────────────────────────────────────────
    BG_COLOR     = "#dde6f2"
    ROOM_FILL    = "#ffffff"
    WALL_COLOR   = "#3d4b5e"
    WALL_WIDTH   = 10
    DETAIL_WIDTH = 1.5
    DIM_OFFSET   = 15          # px — décalage des lignes de cote

    room = (layout.get("rooms") or [{}])[0]
    polygon = room.get("polygon") or []
    walls: list[dict] = layout.get("walls") or []
    openings: list[dict] = layout.get("openings") or []
    dimensions: dict = layout.get("dimensions") or {}
    wall_lengths_m: dict[str, float] = dimensions.get("wall_lengths_m") or {}
    width_m  = dimensions.get("width_m")
    height_m = dimensions.get("height_m")

    if not polygon and not walls:
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}"'
            f' viewBox="0 0 {SIZE} {SIZE}">\n'
            f'  <rect x="0" y="0" width="{SIZE}" height="{SIZE}" fill="{BG_COLOR}"/>\n'
            f'  <text x="256" y="256" text-anchor="middle" font-size="16" fill="#555">'
            f'no floorplan polygon</text>\n</svg>'
        )
        output_path.write_text(svg, encoding="utf-8")
        return

    # Index openings par wall_id
    openings_by_wall: dict[str, list[dict]] = {}
    for op in openings:
        openings_by_wall.setdefault(op["wall_id"], []).append(op)

    # Centroïde pour orientation portes vers intérieur
    if len(polygon) >= 3:
        pts_canvas = [_to_canvas(p, SIZE, MARGIN) for p in polygon]
        poly_cx = sum(p[0] for p in pts_canvas) / len(pts_canvas)
        poly_cy = sum(p[1] for p in pts_canvas) / len(pts_canvas)
    else:
        poly_cx, poly_cy = SIZE / 2, SIZE / 2

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}"'
        f' viewBox="0 0 {SIZE} {SIZE}">',
        f'  <rect x="0" y="0" width="{SIZE}" height="{SIZE}" fill="{BG_COLOR}"/>',
    ]

    # Remplissage de la pièce (blanc)
    if len(polygon) >= 3:
        pts_str = " ".join(
            f"{_to_canvas(p, SIZE, MARGIN)[0]:.1f},{_to_canvas(p, SIZE, MARGIN)[1]:.1f}"
            for p in polygon
        )
        lines.append(f'  <polygon points="{pts_str}" fill="{ROOM_FILL}" stroke="none"/>')

    # Murs + symboles
    door_elems: list[str] = []
    window_elems: list[str] = []

    for wall in walls:
        wid = wall["id"]
        px1, py1 = _to_canvas(wall["from"], SIZE, MARGIN)
        px2, py2 = _to_canvas(wall["to"], SIZE, MARGIN)

        wall_openings = openings_by_wall.get(wid, [])
        gaps = _wall_gaps(wall_openings)

        lines.extend(_wall_lines(px1, py1, px2, py2, gaps, WALL_COLOR, WALL_WIDTH))

        for gap in gaps:
            t_mid = (gap[0] + gap[1]) / 2
            matching = min(
                wall_openings,
                key=lambda o: abs(o["position"] - t_mid),
                default=None,
            )
            if matching is None:
                continue
            if matching["type"] == "door":
                door_elems.extend(
                    _door_elems(px1, py1, px2, py2, gap, poly_cx, poly_cy,
                                color=WALL_COLOR, sw=DETAIL_WIDTH)
                )
            else:
                window_elems.extend(
                    _window_elems(px1, py1, px2, py2, gap,
                                  color=WALL_COLOR, sw=DETAIL_WIDTH)
                )

    # Fallback sans walls
    if not walls and len(polygon) >= 3:
        pts = [_to_canvas(p, SIZE, MARGIN) for p in polygon]
        n = len(pts)
        for i in range(n):
            p1, p2 = pts[i], pts[(i + 1) % n]
            lines.append(
                f'  <line x1="{p1[0]:.1f}" y1="{p1[1]:.1f}"'
                f' x2="{p2[0]:.1f}" y2="{p2[1]:.1f}"'
                f' stroke="{WALL_COLOR}" stroke-width="{WALL_WIDTH}"/>'
            )

    # Couche fenêtres puis portes
    lines.extend(window_elems)
    lines.extend(door_elems)

    # ── lignes de cote par mur ────────────────────────────────────────────────
    for wall in walls:
        wid = wall["id"]
        len_m = wall_lengths_m.get(wid)
        if len_m is None:
            continue
        px1, py1 = _to_canvas(wall["from"], SIZE, MARGIN)
        px2, py2 = _to_canvas(wall["to"], SIZE, MARGIN)
        label = f"{len_m:.1f}m"
        lines.extend(
            _dimension_line_elems(px1, py1, px2, py2, label, poly_cx, poly_cy,
                                   color=WALL_COLOR, offset=DIM_OFFSET)
        )

    # ── label de la pièce au centre ───────────────────────────────────────────
    if width_m is not None and height_m is not None:
        lines.append(
            f'  <text x="{poly_cx:.1f}" y="{poly_cy - 6:.1f}"'
            f' text-anchor="middle" font-size="11" font-family="Arial,sans-serif"'
            f' fill="{WALL_COLOR}" opacity="0.5" font-weight="bold">ROOM</text>'
        )
        lines.append(
            f'  <text x="{poly_cx:.1f}" y="{poly_cy + 9:.1f}"'
            f' text-anchor="middle" font-size="9.5" font-family="Arial,sans-serif"'
            f' fill="{WALL_COLOR}" opacity="0.45">~{width_m:.1f}m × {height_m:.1f}m</text>'
        )
        lines.append(
            f'  <text x="{SIZE - MARGIN:.1f}" y="{SIZE - 8:.1f}"'
            f' text-anchor="end" font-size="7.5" font-family="Arial,sans-serif"'
            f' fill="{WALL_COLOR}" opacity="0.4" font-style="italic">estimated dimensions</text>'
        )

    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")
