"""Tests for 3x supersampled VTracer, centerline vectorizer, and SVG path scaling."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import cv2
import numpy as np

from app.pipeline.preprocess import PreprocessOptions, preprocess_image
from app.pipeline.svg_utils import bake_translate_into_path_d, is_near_white, transform_path_d
from app.pipeline.vectorize_stroke import vectorize_centerline
from app.pipeline.vectorize_vtracer import vectorize_vtracer
from tests.test_preprocess import make_synthetic_note_png


def test_bake_translate_into_path_d() -> None:
    d = "M10 20 L30 40 H50 V60 C1 2 3 4 5 6 Z"
    shifted = bake_translate_into_path_d(d, 100.0, -10.0)
    assert shifted == "M110 10L130 30H150V50C101 -8 103 -6 105 -4Z"


def test_transform_path_d_scales_and_shifts() -> None:
    d = "M30 60 c3 6 9 12 15 18 l6 9 Z"
    scaled = transform_path_d(d, scale=1.0 / 3.0, tx=0.0, ty=0.0)
    assert scaled == "M10 20c1 2 3 4 5 6l2 3Z"


def test_centerline_vectorizer_produces_editable_strokes() -> None:
    png_bytes = make_synthetic_note_png()
    prep = preprocess_image(
        png_bytes,
        PreprocessOptions(
            quality_mode="high",
            color_mode="color",
            max_colors=5,
            sensitivity=55,
            remove_lines=True,
            auto_crop=False,
        ),
    )
    svg_str, count, colors = vectorize_centerline(prep, smoothing=1.6, stroke_scale=1.0)

    assert count >= 3
    assert len(colors) >= 3
    root = ET.fromstring(svg_str)
    assert root.attrib["viewBox"] == f"0 0 {prep.width} {prep.height}"

    paths = [e for e in root.iter() if e.tag.split("}")[-1] == "path"]
    assert len(paths) == count
    for p in paths:
        assert p.attrib.get("fill") == "none"
        sw = float(p.attrib.get("stroke-width", "0"))
        assert sw >= 1.0
        assert not is_near_white(p.attrib.get("stroke"))


def test_centerline_crossing_lines_stay_smooth_and_continuous() -> None:
    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    cv2.line(img, (40, 150), (260, 150), (20, 20, 25), 7, cv2.LINE_AA)
    cv2.line(img, (150, 40), (150, 260), (20, 20, 25), 7, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    prep = preprocess_image(buf.tobytes(), PreprocessOptions(quality_mode="high", auto_crop=False))
    svg_str, count, _ = vectorize_centerline(prep, smoothing=1.4)
    assert 2 <= count <= 5
    root = ET.fromstring(svg_str)
    paths = [e for e in root.iter() if e.tag.split("}")[-1] == "path"]
    assert all(p.attrib.get("d", "").startswith("M") for p in paths)


def test_centerline_monochrome_uses_single_color() -> None:
    png_bytes = make_synthetic_note_png()
    prep = preprocess_image(
        png_bytes,
        PreprocessOptions(color_mode="monochrome", mono_color="#1d3557", remove_lines=True, auto_crop=False),
    )
    svg_str, count, colors = vectorize_centerline(prep)
    assert count >= 2
    assert colors == ["#1d3557"]
    root = ET.fromstring(svg_str)
    paths = [e for e in root.iter() if e.tag.split("}")[-1] == "path"]
    assert all(p.attrib["stroke"] == "#1d3557" for p in paths)


def test_vtracer_supersampled_palette_locked_produces_clean_native_svg() -> None:
    png_bytes = make_synthetic_note_png()
    prep = preprocess_image(
        png_bytes,
        PreprocessOptions(
            quality_mode="high",
            color_mode="color",
            max_colors=5,
            sensitivity=55,
            remove_lines=True,
            auto_crop=False,
        ),
    )
    assert prep.hi_scale == 4
    assert len(prep.hi_color_layers) >= 3
    svg_str, count, colors = vectorize_vtracer(prep, color_mode="color", max_colors=5)

    assert count >= 3
    assert len(colors) >= 2
    expected_palette = {hex_col.lower() for hex_col, _ in prep.color_layers}
    assert set(colors).issubset(expected_palette)

    root = ET.fromstring(svg_str)
    assert root.attrib["viewBox"] == f"0 0 {prep.width} {prep.height}"

    paths = [e for e in root.iter() if e.tag.split("}")[-1] == "path"]
    assert len(paths) == count
    for p in paths:
        assert "transform" not in p.attrib
        assert not is_near_white(p.attrib.get("fill"))
        assert p.attrib.get("paint-order") == "stroke fill"
