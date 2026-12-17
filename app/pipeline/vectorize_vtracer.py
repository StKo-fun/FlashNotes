"""Per-layer supersampled VTracer spline vectorizer for smooth, jagged-free SVG output."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import vtracer

from app.pipeline.preprocess import PreprocessResult
from app.pipeline.svg_utils import (
    build_svg_document,
    is_near_white,
    transform_path_d,
)

_TRANSLATE_RE = re.compile(
    r"translate\(\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?:[\s,]+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?))?\s*\)"
)


def _parse_translate(transform: str | None) -> tuple[float, float]:
    if not transform:
        return (0.0, 0.0)
    match = _TRANSLATE_RE.search(transform)
    if not match:
        return (0.0, 0.0)
    tx = float(match.group(1))
    ty = float(match.group(2)) if match.group(2) is not None else 0.0
    return (tx, ty)


def vectorize_vtracer(
    prep: PreprocessResult,
    color_mode: str = "color",
    filter_speckle: int = 1,
    smoothing: float = 1.2,
    max_colors: int = 5,
) -> tuple[str, int, list[str]]:
    """Trace each smooth supersampled color layer independently using bw spline fitting."""
    use_hi_layers = bool(prep.hi_color_layers) and prep.hi_width > 0 and prep.hi_height > 0
    if use_hi_layers:
        hi_scale = prep.hi_scale
        src_w = prep.hi_width
        src_h = prep.hi_height
        layers = list(prep.hi_color_layers)
    elif prep.color_layers:
        hi_scale = 1
        src_w = prep.width
        src_h = prep.height
        layers = list(prep.color_layers)
    else:
        svg_empty = build_svg_document(prep.width, prep.height, [], engine="vtracer")
        return svg_empty, 0, []

    if color_mode == "monochrome" and len(layers) > 1:
        merged = np.zeros((src_h, src_w), dtype=np.uint8)
        for _, m in layers:
            merged = np.maximum(merged, m)
        layers = [(layers[0][0], merged)]

    # Draw lighter/chromatic layers first and dark ink last so crisp black strokes stay on top
    layers = list(reversed(layers))

    is_low_res_doc = min(prep.width, prep.height) < 1150
    scale_factor = max(1.0, float(hi_scale) / 2.0)
    length_threshold = max(3.5, min(8.5, (2.3 + float(smoothing) * 0.95) * (scale_factor * 0.72 if hi_scale >= 3 else 1.0)))
    if is_low_res_doc:
        length_threshold = min(length_threshold, 3.8)
    corner_threshold = int(round(max(35.0, min(80.0, 36.0 + float(smoothing) * 8.0))))
    splice_threshold = int(round(max(45.0, min(78.0, 38.0 + float(smoothing) * 8.0))))
    speckle_hi = max(1, min(6, int(round(filter_speckle))))
    path_precision = 2 if (hi_scale >= 3 or is_low_res_doc) else 1

    cfg = vtracer.Config(
        clustering="bw",
        hierarchical="stacked",
        mode="spline",
        filter_speckle=speckle_hi,
        corner_threshold=corner_threshold,
        length_threshold=length_threshold,
        max_iterations=15,
        splice_threshold=splice_threshold,
        path_precision=path_precision,
        optimize=2,
    )

    inv_scale = 1.0 / float(hi_scale)
    path_elements: list[dict[str, str]] = []
    colors_seen: list[str] = []
    colors_set: set[str] = set()
    idx = 1

    for hex_color, layer_mask in layers:
        pts = cv2.findNonZero(layer_mask)
        if pts is None:
            continue
        bx, by, bw, bh = cv2.boundingRect(pts)
        pad = 4 * hi_scale
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(src_w, bx + bw + pad)
        y1 = min(src_h, by + bh + pad)
        cw, ch = x1 - x0, y1 - y0
        if cw <= 0 or ch <= 0:
            continue

        norm_color = hex_color.strip().lower()
        sub_mask = layer_mask[y0:y1, x0:x1]
        bw_rgba = np.empty((ch, cw, 4), dtype=np.uint8)
        bw_rgba[:, :] = (255, 255, 255, 0)
        bw_rgba[sub_mask > 0] = (0, 0, 0, 255)

        raw_svg = vtracer.convert_pixels(bw_rgba.tobytes(), cw, ch, config=cfg)
        root = ET.fromstring(raw_svg)

        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag != "path":
                continue
            d_val = (elem.attrib.get("d") or "").strip()
            if not d_val:
                continue

            fill_val = (elem.attrib.get("fill") or "").strip()
            if fill_val.lower() == "none" or is_near_white(fill_val):
                continue

            tx, ty = _parse_translate(elem.attrib.get("transform"))
            d_scaled = transform_path_d(
                d_val,
                scale=inv_scale,
                tx=(x0 + tx) * inv_scale,
                ty=(y0 + ty) * inv_scale,
            )

            if norm_color not in colors_set:
                colors_set.add(norm_color)
                colors_seen.append(norm_color)

            path_elements.append(
                {
                    "id": f"vt-{idx}",
                    "data-engine": "vtracer",
                    "fill": norm_color,
                    "stroke": norm_color,
                    "stroke-width": "0",
                    "stroke-linecap": "round",
                    "stroke-linejoin": "round",
                    "paint-order": "stroke fill",
                    "d": d_scaled,
                }
            )
            idx += 1

    svg_doc = build_svg_document(
        prep.width,
        prep.height,
        path_elements,
        engine="vtracer",
    )
    return svg_doc, len(path_elements), colors_seen
