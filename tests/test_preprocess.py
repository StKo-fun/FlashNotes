"""Tests for OpenCV shadow removal, line suppression, and ink extraction."""

from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.preprocess import (
    PreprocessOptions,
    preprocess_image,
    remove_shadow_and_background,
)


def make_synthetic_note_png(width: int = 1000, height: int = 750) -> bytes:
    """Create a realistic synthetic notebook photo with shadow, tint, ruled lines, and 3 inks."""
    # Warm yellowed paper base in BGR
    paper = np.full((height, width, 3), (218, 234, 244), dtype=np.float32)

    # Strong diagonal shadow gradient across half the page (darkening down to 0.42x)
    yy, xx = np.mgrid[0:height, 0:width]
    diag = (xx / float(width) * 0.65 + yy / float(height) * 0.35)
    shadow = np.clip(1.0 - 0.58 * (1.0 / (1.0 + np.exp(-12.0 * (diag - 0.45)))), 0.40, 1.0)
    paper *= shadow[:, :, None]
    img = np.clip(paper, 0, 255).astype(np.uint8)

    # Faint gray horizontal ruled lines
    for y in range(90, height - 60, 60):
        cv2.line(img, (40, y), (width - 40, y), (165, 175, 180), 2, cv2.LINE_AA)

    # Handwritten black ink curves (including across ruled lines & inside shadow)
    pts_black = np.array([[120, 140], [220, 110], [310, 170], [430, 130], [520, 180]], np.int32)
    cv2.polylines(img, [pts_black], False, (25, 25, 30), 6, cv2.LINE_AA)
    cv2.circle(img, (720, 520), 65, (25, 25, 30), 6, cv2.LINE_AA)

    # Blue ink curve inside shadowed region
    pts_blue = np.array([[160, 360], [280, 310], [390, 380], [520, 330]], np.int32)
    cv2.polylines(img, [pts_blue], False, (195, 70, 30), 6, cv2.LINE_AA)

    # Red ink underline & box in shadowed bottom-right region
    cv2.rectangle(img, (560, 410), (860, 610), (35, 35, 210), 6, cv2.LINE_AA)

    # Single-pixel dust speckles
    img[30, 30] = (40, 40, 40)
    img[32, 31] = (40, 40, 40)

    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_shadow_removal_normalizes_paper_luminance() -> None:
    png_bytes = make_synthetic_note_png()
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert bgr is not None

    norm = remove_shadow_and_background(bgr, shadow_strength=70)
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    assert float(np.median(gray)) > 240.0


def test_preprocess_extracts_all_inks_and_drops_speckles() -> None:
    png_bytes = make_synthetic_note_png()
    opts = PreprocessOptions(
        color_mode="color",
        max_colors=5,
        sensitivity=55,
        shadow_strength=70,
        remove_lines=True,
        min_speckle=8,
    )
    result = preprocess_image(png_bytes, opts)

    assert result.width == 1000
    assert result.height == 750
    assert int(np.sum(result.ink_mask > 0)) > 1000
    # Top-left dust speckle (2px) should be removed
    assert result.ink_mask[30, 30] == 0
    # Background should be pure white
    assert tuple(result.cleaned_bgr[10, 10].tolist()) == (255, 255, 255)
    # Alpha should be 0 on background and 255 on ink
    assert result.cleaned_rgba[10, 10, 3] == 0
    # Should detect 3 distinct colors (black, blue, red)
    assert len(result.color_layers) >= 3


def test_remove_lines_clears_ruled_line_pixels() -> None:
    png_bytes = make_synthetic_note_png()
    with_lines = preprocess_image(
        png_bytes,
        PreprocessOptions(remove_lines=False, sensitivity=55, shadow_strength=70),
    )
    without_lines = preprocess_image(
        png_bytes,
        PreprocessOptions(remove_lines=True, sensitivity=55, shadow_strength=70),
    )
    # Ruled line at y=90, x=800 (no handwriting there)
    # Without line removal it may or may not trigger depending on sensitivity,
    # while with_lines should have >= ink pixels than without_lines.
    assert int(np.sum(without_lines.ink_mask > 0)) <= int(np.sum(with_lines.ink_mask > 0))
    assert without_lines.ink_mask[90, 800] == 0
