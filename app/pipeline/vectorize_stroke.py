"""Centerline single-stroke vectorizer for editable stroke thickness and positions."""

from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.morphology import skeletonize

from app.pipeline.preprocess import PreprocessResult
from app.pipeline.svg_utils import build_svg_document

_NEIGHBOR_OFFSETS = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
]


def _edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    return (a, b) if a <= b else (b, a)


def _turn_angle_deg(
    prev_pt: tuple[int, int],
    curr_pt: tuple[int, int],
    next_pt: tuple[int, int],
) -> float:
    """Angle in degrees between incoming direction (curr - prev) and outgoing (next - curr)."""
    vx1 = curr_pt[0] - prev_pt[0]
    vy1 = curr_pt[1] - prev_pt[1]
    vx2 = next_pt[0] - curr_pt[0]
    vy2 = next_pt[1] - curr_pt[1]
    n1 = math.hypot(vx1, vy1)
    n2 = math.hypot(vx2, vy2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_a = max(-1.0, min(1.0, (vx1 * vx2 + vy1 * vy2) / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


def _build_skeleton_graph(
    skel: np.ndarray,
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Build an 8-connected adjacency map over True pixels in a skeleton bitmap."""
    ys, xs = np.where(skel)
    if len(xs) == 0:
        return {}

    pixel_set = set(zip(xs.tolist(), ys.tolist()))
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x, y in pixel_set:
        nbrs = []
        for dx, dy in _NEIGHBOR_OFFSETS:
            nb = (x + dx, y + dy)
            if nb in pixel_set:
                nbrs.append(nb)
        adj[(x, y)] = nbrs
    return adj


def _trace_skeleton_polylines(
    adj: dict[tuple[int, int], list[tuple[int, int]]],
) -> list[tuple[list[tuple[int, int]], bool]]:
    """Trace an 8-connected skeleton graph into ordered polylines + closed flag."""
    if not adj:
        return []

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    polylines: list[tuple[list[tuple[int, int]], bool]] = []

    def walk(start: tuple[int, int], first_next: tuple[int, int]) -> tuple[list[tuple[int, int]], bool]:
        pts = [start, first_next]
        visited_edges.add(_edge_key(start, first_next))
        prev = start
        curr = first_next

        while True:
            if curr == start:
                return pts, True

            unvisited = [nb for nb in adj[curr] if _edge_key(curr, nb) not in visited_edges]
            if not unvisited:
                return pts, False

            deg = len(adj[curr])
            if deg == 2:
                nxt = unvisited[0]
            elif deg >= 3:
                # At a junction, continue only if a branch is nearly collinear (< 45 deg turn)
                best_nb = min(unvisited, key=lambda nb: _turn_angle_deg(prev, curr, nb))
                if _turn_angle_deg(prev, curr, best_nb) < 45.0:
                    nxt = best_nb
                else:
                    return pts, False
            else:
                return pts, False

            visited_edges.add(_edge_key(curr, nxt))
            pts.append(nxt)
            prev = curr
            curr = nxt

    # 1. Start from endpoints (deg == 1) first, then junctions (deg >= 3)
    endpoints = sorted([pt for pt, nbrs in adj.items() if len(nbrs) == 1])
    junctions = sorted([pt for pt, nbrs in adj.items() if len(nbrs) >= 3])

    for start in endpoints + junctions:
        for nb in adj[start]:
            if _edge_key(start, nb) in visited_edges:
                continue
            pts, is_closed = walk(start, nb)
            # Prune tiny 1-2 px spurs originating at junctions unless isolated
            if len(pts) <= 2 and len(adj[start]) >= 3 and len(adj[pts[-1]]) >= 3:
                continue
            if len(pts) == 2 and (len(adj[start]) >= 3 or len(adj[pts[-1]]) >= 3):
                # Keep only if not a tiny junction spur
                if len(adj[start]) >= 3 and len(adj[pts[-1]]) == 1:
                    continue
                if len(adj[pts[-1]]) >= 3 and len(adj[start]) == 1:
                    continue
            polylines.append((pts, is_closed))

    # 2. Trace remaining degree-2 closed loops
    for start in sorted(adj.keys()):
        for nb in adj[start]:
            if _edge_key(start, nb) in visited_edges:
                continue
            pts, is_closed = walk(start, nb)
            if len(pts) >= 3:
                polylines.append((pts, is_closed))

    return polylines


def _simplify_polyline(
    pts: list[tuple[int, int]],
    closed: bool,
    epsilon: float,
) -> list[tuple[float, float]]:
    """Simplify polyline with Douglas-Peucker while preserving open endpoints."""
    if len(pts) <= 2:
        return [(float(x), float(y)) for x, y in pts]

    arr = np.array(pts, dtype=np.float32).reshape((-1, 1, 2))
    approx = cv2.approxPolyDP(arr, max(0.35, float(epsilon)), closed)
    simplified = [(float(p[0][0]), float(p[0][1])) for p in approx]

    if not closed and len(simplified) >= 2:
        simplified[0] = (float(pts[0][0]), float(pts[0][1]))
        simplified[-1] = (float(pts[-1][0]), float(pts[-1][1]))
    return simplified


def _catmull_rom_to_svg_d(pts: list[tuple[float, float]], closed: bool) -> str:
    """Convert simplified polyline into a smooth SVG path, keeping sharp corners crisp."""
    n = len(pts)
    if n == 0:
        return ""
    if n == 1:
        x, y = pts[0]
        return f"M{x:.1f} {y:.1f} L{x + 0.1:.1f} {y:.1f}"
    if n == 2:
        (x0, y0), (x1, y1) = pts
        d = f"M{x0:.1f} {y0:.1f} L{x1:.1f} {y1:.1f}"
        return f"{d} Z" if closed else d

    # For closed loops, remove duplicate closing point if present
    work = list(pts)
    if closed and math.hypot(work[0][0] - work[-1][0], work[0][1] - work[-1][1]) < 1.5 and len(work) > 3:
        work.pop()
    m = len(work)

    # Precompute sharp-corner flags (interior turn > 65 degrees -> keep sharp line segments)
    sharp = [False] * m
    for i in range(m):
        if not closed and (i == 0 or i == m - 1):
            continue
        p_prev = work[(i - 1) % m]
        p_curr = work[i]
        p_next = work[(i + 1) % m]
        v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if n1 > 1e-4 and n2 > 1e-4:
            cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
            if math.degrees(math.acos(cos_a)) > 65.0:
                sharp[i] = True

    parts = [f"M{work[0][0]:.1f} {work[0][1]:.1f}"]
    seg_count = m if closed else m - 1
    tension = 6.0  # Standard Catmull-Rom / 6 factor

    for i in range(seg_count):
        p1 = work[i]
        p2 = work[(i + 1) % m]

        if sharp[i] and sharp[(i + 1) % m]:
            parts.append(f"L{p2[0]:.1f} {p2[1]:.1f}")
            continue

        p0 = work[(i - 1) % m] if (closed or i > 0) else p1
        p3 = work[(i + 2) % m] if (closed or i + 2 < m) else p2

        if sharp[i]:
            c1x, c1y = p1[0] + (p2[0] - p1[0]) / 3.0, p1[1] + (p2[1] - p1[1]) / 3.0
        else:
            c1x = p1[0] + (p2[0] - p0[0]) / tension
            c1y = p1[1] + (p2[1] - p0[1]) / tension

        idx_next = (i + 1) % m
        if sharp[idx_next]:
            c2x, c2y = p2[0] - (p2[0] - p1[0]) / 3.0, p2[1] - (p2[1] - p1[1]) / 3.0
        else:
            c2x = p2[0] - (p3[0] - p1[0]) / tension
            c2y = p2[1] - (p3[1] - p1[1]) / tension

        parts.append(
            f"C{c1x:.1f} {c1y:.1f} {c2x:.1f} {c2y:.1f} {p2[0]:.1f} {p2[1]:.1f}"
        )

    if closed:
        parts.append("Z")
    return " ".join(parts)


def vectorize_centerline(
    prep: PreprocessResult,
    smoothing: float = 1.6,
    stroke_scale: float = 1.0,
) -> tuple[str, int, list[str]]:
    """Trace each color layer into editable single-stroke SVG paths."""
    path_elements: list[dict[str, str]] = []
    colors_used: list[str] = []
    stroke_idx = 1

    for color_idx, (hex_color, layer_mask) in enumerate(prep.color_layers):
        if not np.any(layer_mask):
            continue

        colors_used.append(hex_color)
        dist = cv2.distanceTransform(layer_mask, cv2.DIST_L2, 5)
        num_cc, cc_labels, cc_stats, cc_centroids = cv2.connectedComponentsWithStats(
            layer_mask, connectivity=8
        )

        # Skeletonize once for the entire color layer, then process per connected component
        full_skel = skeletonize(layer_mask > 0)

        for cc_id in range(1, num_cc):
            x0 = int(cc_stats[cc_id, cv2.CC_STAT_LEFT])
            y0 = int(cc_stats[cc_id, cv2.CC_STAT_TOP])
            bw = int(cc_stats[cc_id, cv2.CC_STAT_WIDTH])
            bh = int(cc_stats[cc_id, cv2.CC_STAT_HEIGHT])
            area = int(cc_stats[cc_id, cv2.CC_STAT_AREA])
            group_id = f"g-{color_idx}-{cc_id}"

            comp_skel = full_skel[y0 : y0 + bh, x0 : x0 + bw] & (
                cc_labels[y0 : y0 + bh, x0 : x0 + bw] == cc_id
            )
            skel_count = int(np.sum(comp_skel))

            # Tiny dot components (periods, i-dots, punctuation)
            if (bw <= 7 and bh <= 7) or skel_count <= 2:
                cx, cy = cc_centroids[cc_id]
                est_diam = max(1.5, 2.0 * math.sqrt(area / math.pi)) * stroke_scale
                sw = max(1.0, min(40.0, est_diam))
                path_elements.append(
                    {
                        "id": f"s-{stroke_idx}",
                        "data-engine": "centerline",
                        "data-group": group_id,
                        "fill": "none",
                        "stroke": hex_color,
                        "stroke-width": f"{sw:.2f}",
                        "stroke-linecap": "round",
                        "stroke-linejoin": "round",
                        "d": f"M{cx:.1f} {cy:.1f} L{cx + 0.1:.1f} {cy:.1f}",
                    }
                )
                stroke_idx += 1
                continue

            adj = _build_skeleton_graph(comp_skel)
            polylines = _trace_skeleton_polylines(adj)

            for pts_local, is_closed in polylines:
                if len(pts_local) < 2 and not is_closed:
                    continue

                # Offset back to full-image coordinates
                pts = [(lx + x0, ly + y0) for lx, ly in pts_local]

                radii = [float(dist[py, px]) for px, py in pts]
                median_r = float(np.median(radii)) if radii else 1.5
                sw = max(1.0, min(40.0, 2.0 * median_r * stroke_scale))

                simplified = _simplify_polyline(pts, is_closed, epsilon=smoothing)
                d_str = _catmull_rom_to_svg_d(simplified, is_closed)
                if not d_str:
                    continue

                path_elements.append(
                    {
                        "id": f"s-{stroke_idx}",
                        "data-engine": "centerline",
                        "data-group": group_id,
                        "fill": "none",
                        "stroke": hex_color,
                        "stroke-width": f"{sw:.2f}",
                        "stroke-linecap": "round",
                        "stroke-linejoin": "round",
                        "d": d_str,
                    }
                )
                stroke_idx += 1

    svg_doc = build_svg_document(
        prep.width,
        prep.height,
        path_elements,
        engine="centerline",
    )
    return svg_doc, len(path_elements), colors_used
