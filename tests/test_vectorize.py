"""Tests for centerline and VTracer SVG vectorizers and SVG path utilities."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from app.pipeline.preprocess import PreprocessOptions, preprocess_image
from app.pipeline.svg_utils import bake_translate_into_path_d, is_near_white
from app.pipeline.vectorize_stroke import vectorize_centerline
from app.pipeline.vectorize_vtracer import vectorize_vtracer
from tests.test_preprocess import make_synthetic_note_png


def test_bake_translate_into_path_d() -> None:
    d = "M10 20 L30 40 H50 V60 C1 2 3 4 5 6 Z"
    shifted = bake_translate_into_path_d(d, 100.0, -10.0)
    assert shifted == "M110 10L130 30H150V50C101 -8 103 -6 105 -4Z"


def test_centerline_vectorizer_produces_editable_strokes() -> None:
    png_bytes = make_synthetic_note_png()
    prep = preprocess_image(
        png_bytes,
        PreprocessOptions(color_mode="color", max_colors=5, sensitivity=55, remove_lines=True),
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


def test_centerline_monochrome_uses_single_color() -> None:
    png_bytes = make_synthetic_note_png()
    prep = preprocess_image(
        png_bytes,
        PreprocessOptions(color_mode="monochrome", mono_color="#1d3557", remove_lines=True),
    )
    svg_str, count, colors = vectorize_centerline(prep)
    assert count >= 2
    assert colors == ["#1d3557"]
    root = ET.fromstring(svg_str)
    paths = [e for e in root.iter() if e.tag.split("}")[-1] == "path"]
    assert all(p.attrib["stroke"] == "#1d3557" for p in paths)


def test_vtracer_vectorizer_produces_clean_transparent_svg() -> None:
    png_bytes = make_synthetic_note_png()
    prep = preprocess_image(
        png_bytes,
        PreprocessOptions(color_mode="color", max_colors=5, sensitivity=55, remove_lines=True),
    )
    svg_str, count, colors = vectorize_vtracer(prep, color_mode="color", max_colors=5)

    assert count >= 3
    assert len(colors) >= 2
    root = ET.fromstring(svg_str)
    assert root.attrib["viewBox"] == f"0 0 {prep.width} {prep.height}"

    paths = [e for e in root.iter() if e.tag.split("}")[-1] == "path"]
    assert len(paths) == count
    for p in paths:
        assert "transform" not in p.attrib
        assert not is_near_white(p.attrib.get("fill"))
        assert p.attrib.get("paint-order") == "stroke fill"
