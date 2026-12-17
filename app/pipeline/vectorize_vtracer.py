"""Supersampled VTracer outline vectorizer for crisp kanji, printed text, and handwritten notes."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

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
    filter_speckle: int = 2,
    smoothing: float = 1.6,
    max_colors: int = 5,
) -> tuple[str, int, list[str]]:
    """Trace 3x supersampled ink buffers with VTracer and map paths cleanly back to 1x coordinates."""
    use_hi = prep.hi_width > 0 and prep.hi_height > 0 and np.any(prep.hi_ink_mask)
    if not use_hi and not np.any(prep.ink_mask):
        svg_empty = build_svg_document(prep.width, prep.height, [], engine="vtracer")
        return svg_empty, 0, []

    hi_scale = prep.hi_scale if use_hi else 1
    src_w = prep.hi_width if use_hi else prep.width
    src_h = prep.hi_height if use_hi else prep.height
    src_mask = prep.hi_ink_mask if use_hi else prep.ink_mask
    palette = list(prep.hi_palette) if prep.hi_palette else [c for c, _ in prep.color_layers]
    if color_mode == "monochrome" and palette:
        palette = [palette[0]]

    # Tune curve fitting for crisp text corners & smooth 4x splines without dropping punctuation
    length_threshold = max(3.5, min(8.5, 2.2 + float(smoothing) * 0.9))
    corner_threshold = int(round(max(32.0, min(82.0, 33.0 + float(smoothing) * 8.0))))
    speckle_hi = max(1, min(6, int(round(filter_speckle)))) if hi_scale >= 3 else max(1, int(round(filter_speckle)))

    is_mono = len(palette) <= 1
    if is_mono:
        mono_hex = (palette[0] if palette else "#111827").lower()
        # Feed crisp pure black-on-transparent RGBA for bw clustering, then recolor to mono_hex
        bw_rgba = np.full((src_h, src_w, 4), (255, 255, 255, 0), dtype=np.uint8)
        bw_rgba[src_mask > 0] = (0, 0, 0, 255)
        cfg = vtracer.Config(
            clustering="bw",
            hierarchical="stacked",
            mode="spline",
            filter_speckle=speckle_hi,
            corner_threshold=corner_threshold,
            length_threshold=length_threshold,
            max_iterations=10,
            splice_threshold=45,
            path_precision=1,
            optimize=2,
        )
        raw_svg = vtracer.convert_pixels(bw_rgba.tobytes(), src_w, src_h, config=cfg)
    else:
        src_rgba = prep.hi_rgba if use_hi else prep.cleaned_rgba
        cfg = vtracer.Config(
            clustering="color-cluster",
            hierarchical="stacked",
            mode="spline",
            filter_speckle=speckle_hi,
            color_precision=6,
            layer_difference=16,
            corner_threshold=corner_threshold,
            length_threshold=length_threshold,
            max_iterations=10,
            splice_threshold=45,
            path_precision=1,
            palette=palette,
            optimize=2,
        )
        raw_svg = vtracer.convert_pixels(src_rgba.tobytes(), src_w, src_h, config=cfg)

    inv_scale = 1.0 / float(hi_scale)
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

        fill_val = (elem.attrib.get("fill") or "#111827").strip()
        if fill_val.lower() == "none" or is_near_white(fill_val):
            continue

        norm_color = mono_hex if is_mono else fill_val.lower()
        tx, ty = _parse_translate(elem.attrib.get("transform"))
        d_scaled = transform_path_d(
            d_val,
            scale=inv_scale,
            tx=tx * inv_scale,
            ty=ty * inv_scale,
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
