"""VTracer outline vectorizer with clean transparent output and editable attributes."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np
import vtracer

from app.pipeline.preprocess import PreprocessResult
from app.pipeline.svg_utils import (
    bake_translate_into_path_d,
    build_svg_document,
    is_near_white,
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
    filter_speckle: int = 4,
    smoothing: float = 1.6,
    max_colors: int = 5,
) -> tuple[str, int, list[str]]:
    """Run VTracer on the cleaned RGBA image and normalize into an editable SVG."""
    if not np.any(prep.ink_mask):
        svg_empty = build_svg_document(prep.width, prep.height, [], engine="vtracer")
        return svg_empty, 0, []

    # Map smoothing (0.5..5.0) to VTracer length_threshold / corner_threshold
    length_threshold = max(3.5, min(10.0, 2.5 + float(smoothing) * 1.4))
    corner_threshold = int(round(max(30.0, min(90.0, 45.0 + float(smoothing) * 9.0))))

    if color_mode == "monochrome":
        # VTracer clustering='bw' works on luminance, so pass white background for bw
        # or pass color-cluster on single-color RGBA. Passing RGBA with color-cluster
        # guarantees exact mono_color preservation & zero white background!
        cfg = vtracer.Config(
            clustering="color-cluster",
            hierarchical="stacked",
            mode="spline",
            filter_speckle=max(0, int(filter_speckle)),
            color_precision=6,
            layer_difference=16,
            corner_threshold=corner_threshold,
            length_threshold=length_threshold,
            max_iterations=10,
            splice_threshold=45,
            path_precision=2,
            max_colors=2,
        )
    else:
        cfg = vtracer.Config(
            clustering="color-cluster",
            hierarchical="stacked",
            mode="spline",
            filter_speckle=max(0, int(filter_speckle)),
            color_precision=6,
            layer_difference=16,
            corner_threshold=corner_threshold,
            length_threshold=length_threshold,
            max_iterations=10,
            splice_threshold=45,
            path_precision=2,
            max_colors=max(2, min(16, int(max_colors))),
        )

    raw_svg = vtracer.convert_pixels(
        prep.cleaned_rgba.tobytes(),
        prep.width,
        prep.height,
        config=cfg,
    )

    root = ET.fromstring(raw_svg)
    path_elements: list[dict[str, str]] = []
    colors_seen: list[str] = []
    colors_set: set[str] = set()
    idx = 1

    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag != "path":
            continue
        d_val = (elem.attrib.get("d") or "").strip()
        if not d_val:
            continue

        fill_val = (elem.attrib.get("fill") or "#1a1a2e").strip()
        if fill_val.lower() == "none" or is_near_white(fill_val):
            continue

        tx, ty = _parse_translate(elem.attrib.get("transform"))
        if abs(tx) > 1e-6 or abs(ty) > 1e-6:
            d_val = bake_translate_into_path_d(d_val, tx, ty)

        norm_color = fill_val.lower()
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
                "d": d_val,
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
