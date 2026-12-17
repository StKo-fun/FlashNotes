"""Centerline single-stroke vectorizer with sub-pixel ridge refinement and centripetal Catmull-Rom splines."""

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


def _vector_angle_deg(vx1: float, vy1: float, vx2: float, vy2: float) -> float:
    n1 = math.hypot(vx1, vy1)
    n2 = math.hypot(vx2, vy2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_a = max(-1.0, min(1.0, (vx1 * vx2 + vy1 * vy2) / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


def _lookahead_branch_vector(
    adj: dict[tuple[int, int], list[tuple[int, int]]],
    junction: tuple[int, int],
    first_step: tuple[int, int],
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]],
    max_steps: int = 4,
) -> tuple[float, float]:
    """Walk up to max_steps along a branch to measure its true outgoing direction."""
    prev = junction
    curr = first_step
    local_visited = {_edge_key(junction, first_step)}
    for _ in range(max_steps - 1):
        nbrs = [
            nb
            for nb in adj[curr]
            if _edge_key(curr, nb) not in visited_edges and _edge_key(curr, nb) not in local_visited
        ]
        if len(adj[curr]) != 2 or not nbrs:
            break
        nxt = nbrs[0]
        local_visited.add(_edge_key(curr, nxt))
        prev = curr
        curr = nxt
    return (float(curr[0] - junction[0]), float(curr[1] - junction[1]))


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
    """Trace an 8-connected skeleton graph using multi-pixel tangent lookback at junctions."""
    if not adj:
        return []

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    polylines: list[tuple[list[tuple[int, int]], bool]] = []

    def walk(start: tuple[int, int], first_next: tuple[int, int]) -> tuple[list[tuple[int, int]], bool]:
        pts = [start, first_next]
        visited_edges.add(_edge_key(start, first_next))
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
                lookback = min(5, len(pts) - 1)
                anchor = pts[-1 - lookback]
                in_vx = float(curr[0] - anchor[0])
                in_vy = float(curr[1] - anchor[1])

                best_nb = None
                best_angle = 180.0
                for nb in unvisited:
                    out_vx, out_vy = _lookahead_branch_vector(adj, curr, nb, visited_edges)
                    ang = _vector_angle_deg(in_vx, in_vy, out_vx, out_vy)
                    if ang < best_angle:
                        best_angle = ang
                        best_nb = nb

                if best_nb is not None and best_angle < 38.0:
                    nxt = best_nb
                else:
                    return pts, False
            else:
                return pts, False

            visited_edges.add(_edge_key(curr, nxt))
            pts.append(nxt)
            curr = nxt

    endpoints = sorted([pt for pt, nbrs in adj.items() if len(nbrs) == 1])
    junctions = sorted([pt for pt, nbrs in adj.items() if len(nbrs) >= 3])

    for start in endpoints + junctions:
        for nb in adj[start]:
            if _edge_key(start, nb) in visited_edges:
                continue
            pts, is_closed = walk(start, nb)
            if len(pts) <= 2 and len(adj[start]) >= 3 and len(adj[pts[-1]]) >= 3:
                continue
            if len(pts) == 2 and (len(adj[start]) >= 3 or len(adj[pts[-1]]) >= 3):
                if len(adj[start]) >= 3 and len(adj[pts[-1]]) == 1:
                    continue
                if len(adj[pts[-1]]) >= 3 and len(adj[start]) == 1:
                    continue
            polylines.append((pts, is_closed))

    for start in sorted(adj.keys()):
        for nb in adj[start]:
            if _edge_key(start, nb) in visited_edges:
                continue
            pts, is_closed = walk(start, nb)
            if len(pts) >= 3:
                polylines.append((pts, is_closed))

    return polylines


def _refine_subpixel_ridge(
    pts: list[tuple[int, int]],
    dist: np.ndarray,
    closed: bool,
    adj_local: dict[tuple[int, int], list[tuple[int, int]]],
    offset_x: int,
    offset_y: int,
) -> list[tuple[float, float]]:
    """Nudge skeleton pixels up to +-0.45 px toward the distance-transform ridge center."""
    h, w = dist.shape
    n = len(pts)
    refined: list[tuple[float, float]] = []
    for idx, (x, y) in enumerate(pts):
        is_end = (not closed) and (idx == 0 or idx == n - 1)
        local_pt = (x - offset_x, y - offset_y)
        is_junction = len(adj_local.get(local_pt, ())) >= 3
        if is_end or is_junction or x <= 0 or y <= 0 or x >= w - 1 or y >= h - 1:
            refined.append((float(x), float(y)))
            continue

        patch = dist[y - 1 : y + 2, x - 1 : x + 2]
        total = float(np.sum(patch))
        if total <= 1e-6:
            refined.append((float(x), float(y)))
            continue

        # Weighted centroid relative to center (dx, dy in [-1, 1])
        dx = float(np.sum(patch[:, 2]) - np.sum(patch[:, 0])) / total
        dy = float(np.sum(patch[2, :]) - np.sum(patch[0, :])) / total
        dx = max(-0.45, min(0.45, dx))
        dy = max(-0.45, min(0.45, dy))
        refined.append((float(x) + dx, float(y) + dy))
    return refined


def _laplacian_smooth_preserve_corners(
    pts: list[tuple[float, float]],
    closed: bool,
) -> list[tuple[float, float]]:
    """One pass of corner-preserving weighted Laplacian smoothing."""
    n = len(pts)
    if n <= 3:
        return pts

    out = list(pts)
    for i in range(n):
        if not closed and (i == 0 or i == n - 1):
            continue
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        turn = _vector_angle_deg(
            p_curr[0] - p_prev[0],
            p_curr[1] - p_prev[1],
            p_next[0] - p_curr[0],
            p_next[1] - p_curr[1],
        )
        if turn > 60.0:
            continue
        out[i] = (
            0.2 * p_prev[0] + 0.6 * p_curr[0] + 0.2 * p_next[0],
            0.2 * p_prev[1] + 0.6 * p_curr[1] + 0.2 * p_next[1],
        )
    return out


def _simplify_polyline(
    pts: list[tuple[float, float]],
    closed: bool,
    epsilon: float,
) -> list[tuple[float, float]]:
    """Simplify polyline with Douglas-Peucker while keeping endpoints exact."""
    if len(pts) <= 2:
        return list(pts)

    arr = np.array(pts, dtype=np.float32).reshape((-1, 1, 2))
    approx = cv2.approxPolyDP(arr, max(0.3, float(epsilon)), closed)
    simplified = [(float(p[0][0]), float(p[0][1])) for p in approx]

    if not closed and len(simplified) >= 2:
        simplified[0] = pts[0]
        simplified[-1] = pts[-1]
    return simplified


def _centripetal_catmull_rom_to_svg_d(pts: list[tuple[float, float]], closed: bool) -> str:
    """Convert simplified polyline into smooth Centripetal Catmull-Rom (alpha=0.5) SVG path."""
    n = len(pts)
    if n == 0:
        return ""
    if n == 1:
        x, y = pts[0]
        return f"M{x:.2f} {y:.2f} L{x + 0.1:.2f} {y:.2f}"
    if n == 2:
        (x0, y0), (x1, y1) = pts
        d = f"M{x0:.2f} {y0:.2f} L{x1:.2f} {y1:.2f}"
        return f"{d} Z" if closed else d

    work = list(pts)
    if closed and math.hypot(work[0][0] - work[-1][0], work[0][1] - work[-1][1]) < 1.5 and len(work) > 3:
        work.pop()
    m = len(work)

    sharp = [False] * m
    for i in range(m):
        if not closed and (i == 0 or i == m - 1):
            continue
        p_prev = work[(i - 1) % m]
        p_curr = work[i]
        p_next = work[(i + 1) % m]
        turn = _vector_angle_deg(
            p_curr[0] - p_prev[0],
            p_curr[1] - p_prev[1],
            p_next[0] - p_curr[0],
            p_next[1] - p_curr[1],
        )
        if turn > 62.0:
            sharp[i] = True

    def knot_step(a: tuple[float, float], b: tuple[float, float]) -> float:
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        return max(1e-3, math.sqrt(d))  # alpha = 0.5 -> d^0.5

    parts = [f"M{work[0][0]:.2f} {work[0][1]:.2f}"]
    seg_count = m if closed else m - 1

    for i in range(seg_count):
        p1 = work[i]
        idx2 = (i + 1) % m
        p2 = work[idx2]

        if sharp[i] and sharp[idx2]:
            parts.append(f"L{p2[0]:.2f} {p2[1]:.2f}")
            continue

        if closed or i > 0:
            p0 = work[(i - 1) % m]
        else:
            p0 = (2.0 * p1[0] - p2[0], 2.0 * p1[1] - p2[1])

        if closed or i + 2 < m:
            p3 = work[(i + 2) % m]
        else:
            p3 = (2.0 * p2[0] - p1[0], 2.0 * p2[1] - p1[1])

        dt01 = knot_step(p0, p1)
        dt12 = knot_step(p1, p2)
        dt23 = knot_step(p2, p3)

        if sharp[i]:
            c1x = p1[0] + (p2[0] - p1[0]) / 3.0
            c1y = p1[1] + (p2[1] - p1[1]) / 3.0
        else:
            m1x = dt12 * (
                (p1[0] - p0[0]) / dt01
                - (p2[0] - p0[0]) / (dt01 + dt12)
                + (p2[0] - p1[0]) / dt12
            )
            m1y = dt12 * (
                (p1[1] - p0[1]) / dt01
                - (p2[1] - p0[1]) / (dt01 + dt12)
                + (p2[1] - p1[1]) / dt12
            )
            c1x = p1[0] + m1x / 3.0
            c1y = p1[1] + m1y / 3.0

        if sharp[idx2]:
            c2x = p2[0] - (p2[0] - p1[0]) / 3.0
            c2y = p2[1] - (p2[1] - p1[1]) / 3.0
        else:
            m2x = dt12 * (
                (p2[0] - p1[0]) / dt12
                - (p3[0] - p1[0]) / (dt12 + dt23)
                + (p3[0] - p2[0]) / dt23
            )
            m2y = dt12 * (
                (p2[1] - p1[1]) / dt12
                - (p3[1] - p1[1]) / (dt12 + dt23)
                + (p3[1] - p2[1]) / dt23
            )
            c2x = p2[0] - m2x / 3.0
            c2y = p2[1] - m2y / 3.0

        parts.append(
            f"C{c1x:.2f} {c1y:.2f} {c2x:.2f} {c2y:.2f} {p2[0]:.2f} {p2[1]:.2f}"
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
                        "d": f"M{cx:.2f} {cy:.2f} L{cx + 0.1:.2f} {cy:.2f}",
                    }
                )
                stroke_idx += 1
                continue

            adj = _build_skeleton_graph(comp_skel)
            polylines = _trace_skeleton_polylines(adj)

            for pts_local, is_closed in polylines:
                if len(pts_local) < 2 and not is_closed:
                    continue

                pts_full = [(lx + x0, ly + y0) for lx, ly in pts_local]
                radii = [float(dist[py, px]) for px, py in pts_full]
                median_r = float(np.median(radii)) if radii else 1.5
                sw = max(1.0, min(40.0, 2.0 * median_r * stroke_scale))

                refined = _refine_subpixel_ridge(pts_full, dist, is_closed, adj, x0, y0)
                smoothed = _laplacian_smooth_preserve_corners(refined, is_closed)
                simplified = _simplify_polyline(smoothed, is_closed, epsilon=smoothing)
                d_str = _centripetal_catmull_rom_to_svg_d(simplified, is_closed)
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
