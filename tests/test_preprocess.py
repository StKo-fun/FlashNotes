"""Tests for 3x supersampled OpenCV preprocessing, page quad detection, and ink extraction."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.pipeline.preprocess import (
    PreprocessOptions,
    QualityMode,
    deskew_document,
    detect_page_corners,
    preprocess_image,
    remove_shadow_and_background,
    warp_page_quad,
)


def make_synthetic_note_png(width: int = 1000, height: int = 750) -> bytes:
    """Create a realistic synthetic notebook photo with shadow, tint, ruled lines, and 3 inks."""
    paper = np.full((height, width, 3), (218, 234, 244), dtype=np.float32)

    yy, xx = np.mgrid[0:height, 0:width]
    diag = (xx / float(width) * 0.65 + yy / float(height) * 0.35)
    shadow = np.clip(1.0 - 0.58 * (1.0 / (1.0 + np.exp(-12.0 * (diag - 0.45)))), 0.40, 1.0)
    paper *= shadow[:, :, None]
    img = np.clip(paper, 0, 255).astype(np.uint8)

    for y in range(90, height - 60, 60):
        cv2.line(img, (40, y), (width - 40, y), (165, 175, 180), 2, cv2.LINE_AA)

    pts_black = np.array([[120, 140], [220, 110], [310, 170], [430, 130], [520, 180]], np.int32)
    cv2.polylines(img, [pts_black], False, (25, 25, 30), 6, cv2.LINE_AA)
    cv2.circle(img, (720, 520), 65, (25, 25, 30), 6, cv2.LINE_AA)

    pts_blue = np.array([[160, 360], [280, 310], [390, 380], [520, 330]], np.int32)
    cv2.polylines(img, [pts_blue], False, (195, 70, 30), 6, cv2.LINE_AA)

    cv2.rectangle(img, (560, 410), (860, 610), (35, 35, 210), 6, cv2.LINE_AA)

    # Single-pixel dust speckles
    img[30, 30] = (40, 40, 40)
    img[32, 31] = (40, 40, 40)

    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def make_faint_pencil_shadow_png() -> bytes:
    """Create a low-contrast pencil sketch inside a dark cast shadow."""
    w, h = 640, 480
    paper = np.full((h, w, 3), (235, 238, 240), dtype=np.float32)
    _, xx = np.mgrid[0:h, 0:w]
    shadow = 1.0 - 0.50 * (xx / float(w))
    img = np.clip(paper * shadow[:, :, None], 0, 255).astype(np.uint8)

    pts = np.array([[340, 140], [410, 200], [480, 160], [540, 260]], dtype=np.int32)
    for x, y in zip(range(340, 540), np.linspace(140, 260, 200, dtype=int)):
        bg_val = int(img[y, x, 0])
        cv2.circle(img, (x, y), 1, (bg_val - 48, bg_val - 48, bg_val - 48), -1)
    cv2.polylines(img, [pts], False, (88, 90, 92), 2, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def make_desk_bordered_bw_doc_png() -> bytes:
    """Create a B&W document sheet surrounded by a dark noisy desk border."""
    w, h = 800, 1000
    rng = np.random.default_rng(12)
    # Dark desk with chromatic JPEG-like noise
    img = rng.integers(15, 42, size=(h, w, 3), dtype=np.uint8)
    # Bright paper sheet inside
    pts = np.array([[70, 60], [740, 80], [730, 940], [60, 920]], dtype=np.int32)
    cv2.fillConvexPoly(img, pts, (220, 224, 226))
    cv2.putText(img, "Physics Exam Q3", (140, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (28, 28, 32), 4, cv2.LINE_AA)
    cv2.putText(img, "U = B^2 / 2u", (140, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (28, 28, 32), 3, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_shadow_removal_normalizes_paper_luminance() -> None:
    png_bytes = make_synthetic_note_png()
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert bgr is not None

    norm, _ = remove_shadow_and_background(bgr, shadow_strength=70)
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    assert float(np.median(gray)) > 245.0


def test_detect_page_corners_and_warp_removes_dark_desk() -> None:
    png_bytes = make_desk_bordered_bw_doc_png()
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert bgr is not None

    corners, detected = detect_page_corners(bgr)
    assert detected is True
    assert len(corners) == 4
    warped = warp_page_quad(bgr, corners)
    assert warped.shape[0] > 700 and warped.shape[1] > 550
    # Dark desk border should be gone
    assert float(np.median(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))) > 200.0


def test_auto_monochrome_rejects_desk_chroma_noise() -> None:
    png_bytes = make_desk_bordered_bw_doc_png()
    result = preprocess_image(
        png_bytes,
        PreprocessOptions(quality_mode="high", color_mode="color", auto_crop=True),
    )
    # B&W document must collapse cleanly to a single dark ink color
    assert len(result.color_layers) == 1
    assert result.hi_palette == ["#111827"]


@pytest.mark.parametrize("quality_mode", ["high", "balanced", "pencil"])
def test_quality_modes_extract_all_inks_and_drop_speckles(quality_mode: QualityMode) -> None:
    png_bytes = make_synthetic_note_png()
    opts = PreprocessOptions(
        quality_mode=quality_mode,
        color_mode="color",
        max_colors=5,
        sensitivity=55,
        shadow_strength=70,
        remove_lines=True,
        auto_crop=False,
        min_speckle=8,
    )
    result = preprocess_image(png_bytes, opts)

    assert result.width == 1000
    assert result.height == 750
    assert result.hi_scale >= 2
    assert int(np.sum(result.ink_mask > 0)) > 1000
    assert result.ink_mask[30, 30] == 0
    assert tuple(result.cleaned_bgr[10, 10].tolist()) == (255, 255, 255)
    assert result.cleaned_rgba[10, 10, 3] == 0
    assert len(result.color_layers) >= 3


def test_pencil_mode_recovers_faint_shadowed_strokes() -> None:
    png_bytes = make_faint_pencil_shadow_png()
    opts = PreprocessOptions(
        quality_mode="pencil",
        color_mode="monochrome",
        sensitivity=55,
        shadow_strength=70,
        auto_crop=False,
        min_speckle=4,
    )
    result = preprocess_image(png_bytes, opts)
    ink_pixels = int(np.sum(result.ink_mask > 0))
    assert 200 < ink_pixels < 15000
    assert result.ink_mask[20, 20] == 0
    assert result.ink_mask[450, 610] == 0


def test_remove_lines_clears_ruled_line_pixels_and_keeps_crossings() -> None:
    png_bytes = make_synthetic_note_png()
    without_lines = preprocess_image(
        png_bytes,
        PreprocessOptions(remove_lines=True, sensitivity=55, shadow_strength=70, auto_crop=False),
    )
    assert without_lines.ink_mask[90, 800] == 0
    assert np.any(without_lines.ink_mask[410:425, 650:700] > 0)


def test_deskew_document_levels_tilted_text() -> None:
    w, h = 700, 500
    base = np.full((h, w, 3), 255, dtype=np.uint8)
    for y in range(100, 420, 48):
        cv2.line(base, (120, y), (580, y), (20, 20, 25), 4, cv2.LINE_AA)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 2.5, 1.0)
    tilted = cv2.warpAffine(base, mat, (w, h), borderValue=(255, 255, 255))

    _, leveled, angle = deskew_document(tilted, tilted)
    assert abs(angle) >= 2.0
    assert leveled.shape == tilted.shape


def test_clean_margins_removes_edge_sliver_and_keeps_punctuation() -> None:
    w, h = 700, 700
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Stray edge-hugging shadow strip along the bottom
    cv2.rectangle(img, (20, h - 18), (520, h - 1), (30, 30, 30), -1)
    # Small punctuation dots near the middle (colon / period)
    cv2.circle(img, (350, 350), 3, (20, 20, 25), -1)
    cv2.circle(img, (350, 366), 3, (20, 20, 25), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = preprocess_image(
        buf.tobytes(),
        PreprocessOptions(
            quality_mode="high",
            auto_crop=False,
            auto_deskew=False,
            clean_margins=True,
            min_speckle=1,
        ),
    )
    assert res.hi_scale == 4
    assert np.sum(res.ink_mask[h - 20 :, :] > 0) == 0
    assert np.any(res.ink_mask[345:372, 345:356] > 0)


def test_open_notebook_spine_and_book_arch_removal() -> None:
    w, h = 1000, 750
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    # Dotted faint Campus ruled lines across both pages
    for y in range(100, 660, 48):
        for x in range(40, 960, 14):
            cv2.circle(img, (x, y), 1, (205, 208, 212), -1)
    # Center vertical binding stitch / crease
    for y in range(15, h - 15, 16):
        cv2.line(img, (500, y), (500, min(h - 1, y + 8)), (150, 152, 156), 2)
    # Bottom curved book-edge arch inside outer 9%
    cv2.line(img, (40, h - 38), (500, h - 22), (35, 35, 38), 5)
    cv2.line(img, (500, h - 22), (960, h - 38), (35, 35, 38), 5)
    # Real handwritten stroke on left page
    cv2.line(img, (160, 200), (360, 240), (20, 20, 25), 5, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = preprocess_image(
        buf.tobytes(),
        PreprocessOptions(
            quality_mode="high",
            remove_lines=True,
            auto_crop=False,
            auto_deskew=False,
            clean_margins=True,
        ),
    )
    # Center binding stitch removed
    assert np.sum(res.ink_mask[100:650, 494:507] > 0) == 0
    # Bottom book-edge arch removed
    assert np.sum(res.ink_mask[h - 50 :, :] > 0) == 0
    # Handwritten stroke preserved
    assert np.sum(res.ink_mask[190:250, 155:365] > 0) > 400


def test_hue_angle_merges_pink_halo_into_single_red_layer() -> None:
    w, h = 600, 400
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Red handwritten curve with anti-aliased pink edge + black title
    cv2.putText(img, "Title", (80, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 25), 5, cv2.LINE_AA)
    cv2.circle(img, (380, 220), 60, (60, 60, 215), 5, cv2.LINE_AA)
    cv2.line(img, (300, 220), (460, 220), (130, 130, 230), 3, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = preprocess_image(
        buf.tobytes(),
        PreprocessOptions(quality_mode="high", color_mode="color", max_colors=5, auto_crop=False),
    )
    # Should produce 1 black layer + 1 unified red layer (NOT separate pink halo layers)
    assert len(res.hi_color_layers) == 2
    assert len(res.color_layers) == 2


def test_local_ridge_preserves_tiny_character_holes() -> None:
    """Tiny kanji/box strokes must keep interior holes open without crushing."""
    w, h = 400, 300
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Draw a 14x14 small square with an interior white hole (like kanji '口'/'日')
    cv2.rectangle(img, (180, 140), (194, 154), (25, 25, 30), 2)
    cv2.line(img, (180, 147), (194, 147), (25, 25, 30), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = preprocess_image(
        buf.tobytes(),
        PreprocessOptions(quality_mode="high", auto_crop=False, auto_deskew=False, remove_lines=False),
    )
    # Center of upper and lower half-holes at hi_scale must remain white (0)
    s = res.hi_scale
    assert res.hi_ink_mask[144 * s, 187 * s] == 0
    assert res.hi_ink_mask[151 * s, 187 * s] == 0
    # Outer edges must be extracted as ink (255)
    assert res.hi_ink_mask[140 * s, 187 * s] == 255


def test_faint_yellow_orange_ink_recovery() -> None:
    """Faint high-luminance orange/amber pen labels alongside black text must be recovered."""
    w, h = 600, 400
    img = np.full((h, w, 3), 250, dtype=np.uint8)
    cv2.putText(img, "Circuit", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (25, 25, 30), 4, cv2.LINE_AA)
    # Faint warm amber/yellow-orange label (BGR: ~115, 200, 238 -> high L, moderate chroma)
    cv2.putText(img, "SL", (320, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (115, 200, 238), 3, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = preprocess_image(
        buf.tobytes(),
        PreprocessOptions(quality_mode="high", color_mode="color", auto_crop=False, auto_deskew=False),
    )
    assert len(res.hi_color_layers) == 2
    assert np.any(res.ink_mask[115:160, 315:390] > 0)


def test_ruled_line_removal_preserves_circuit_wires() -> None:
    """Horizontal dark handwritten circuit wires & underlines must not be erased by ruled-line removal."""
    w, h = 900, 600
    img = np.full((h, w, 3), 252, dtype=np.uint8)
    # Faint gray Campus ruled line
    cv2.line(img, (30, 150), (870, 150), (218, 220, 224), 1)
    # Handwritten dark horizontal circuit wire & underline
    cv2.line(img, (180, 260), (480, 260), (35, 35, 42), 3, cv2.LINE_AA)
    cv2.rectangle(img, (280, 248), (360, 272), (35, 35, 42), 3, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = preprocess_image(
        buf.tobytes(),
        PreprocessOptions(quality_mode="high", remove_lines=True, auto_crop=False, auto_deskew=False),
    )
    # Ruled line erased
    assert np.sum(res.ink_mask[148:153, 600:800] > 0) == 0
    # Horizontal wire completely preserved
    assert np.sum(res.ink_mask[258:263, 185:275] > 0) > 150


def test_faint_pencil_and_low_res_text_recovered_in_default_high_mode() -> None:
    """Low-contrast faint mechanical pencil & fine low-res glyphs must extract cleanly as dark #111827."""
    w, h = 800, 1000
    rng = np.random.default_rng(19)
    paper = np.full((h, w, 3), 251.0, dtype=np.float32) + rng.normal(0.0, 1.4, size=(h, w, 1))
    img = np.clip(paper, 0, 255).astype(np.uint8)

    # Small printed box & thin glyph
    cv2.rectangle(img, (60, 60), (260, 110), (145, 145, 148), 1)
    cv2.putText(img, "E = -dlogZ/dB", (72, 93), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 152), 1, cv2.LINE_AA)

    # Faint mechanical pencil handwriting (gray ~208-216 on ~251 paper)
    pts_pencil = np.array([[180, 520], [260, 515], [340, 540], [430, 525]], dtype=np.int32)
    cv2.polylines(img, [pts_pencil], False, (210, 210, 212), 2, cv2.LINE_AA)
    cv2.line(img, (210, 560), (350, 560), (212, 212, 214), 2, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = preprocess_image(
        buf.tobytes(),
        PreprocessOptions(quality_mode="high", remove_lines=True, auto_crop=False, auto_deskew=False),
    )
    assert res.hi_scale == 4
    # Must snap to dark #111827 instead of pale washed-out gray
    assert res.hi_palette == ["#111827"]
    # Faint pencil curves and horizontal fraction/equals bars extracted cleanly
    assert np.sum(res.ink_mask[505:570, 175:440] > 0) > 250
    # Printed 1px table border & text extracted
    assert np.sum(res.ink_mask[58:112, 58:262] > 0) > 250
    # Empty paper corner stays completely clean
    assert np.sum(res.ink_mask[750:900, 100:350] > 0) == 0


def test_ruled_line_removal_preserves_faint_pencil_on_lined_notebook() -> None:
    """Periodic notebook ruled lines must vanish while crossing faint pencil strokes survive."""
    w, h = 900, 700
    img = np.full((h, w, 3), 251, dtype=np.uint8)
    for y in range(100, 620, 52):
        cv2.line(img, (40, y), (860, y), (218, 220, 224), 1)
    # Faint non-horizontal pencil stroke crossing multiple ruled lines
    cv2.line(img, (220, 240), (340, 390), (202, 204, 206), 2, cv2.LINE_AA)
    cv2.line(img, (340, 240), (220, 390), (202, 204, 206), 2, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = preprocess_image(
        buf.tobytes(),
        PreprocessOptions(quality_mode="high", remove_lines=True, auto_crop=False, auto_deskew=False),
    )
    assert res.hi_palette == ["#111827"]
    # Empty right-side ruled lines erased
    assert np.sum(res.ink_mask[98:622, 550:820] > 0) == 0
    # Crossing faint pencil strokes preserved
    assert np.sum(res.ink_mask[245:385, 225:335] > 0) > 180


def test_unlined_exam_preserves_answer_underlines_and_box_borders() -> None:
    """Short printed answer blanks (______) on exam sheets must NOT be erased by remove_lines=True."""
    w, h = 810, 1050
    img = np.full((h, w, 3), 252, dtype=np.uint8)
    # Exam header table borders & short answer underlines (< 42% of page width)
    cv2.rectangle(img, (50, 50), (320, 130), (195, 195, 198), 1)
    cv2.line(img, (120, 480), (280, 480), (200, 200, 204), 2)
    cv2.line(img, (360, 480), (520, 480), (200, 200, 204), 2)

    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = preprocess_image(
        buf.tobytes(),
        PreprocessOptions(quality_mode="high", remove_lines=True, auto_crop=False, auto_deskew=False),
    )
    assert np.sum(res.ink_mask[476:484, 120:280] > 0) >= 120
    assert np.sum(res.ink_mask[476:484, 360:520] > 0) >= 120
    assert np.sum(res.ink_mask[48:53, 50:320] > 0) >= 150


def test_open_notebook_on_light_gray_desk_skips_false_half_crop() -> None:
    """Open two-page spreads over a light-gray desk must keep the entire spread uncropped."""
    w, h = 1000, 750
    img = np.full((h, w, 3), 185, dtype=np.uint8)
    # Brighter right page, slightly shaded left page (no dark desk borders!)
    cv2.rectangle(img, (25, 25), (495, 725), (170, 172, 175), -1)
    cv2.rectangle(img, (502, 25), (975, 725), (218, 220, 222), -1)
    cv2.putText(img, "Left Page Note", (80, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (22, 22, 26), 3)
    cv2.putText(img, "Right Page Note", (550, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (22, 22, 26), 3)

    _, detected = detect_page_corners(img)
    assert detected is False


def test_angled_spine_segmented_arch_and_1px_circuit_wires() -> None:
    """Angled/partial spine and segmented bottom book arches vanish while 1px circuit wires stay intact."""
    w, h = 1000, 750
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    for y in range(80, 660, 48):
        cv2.line(img, (35, y), (965, y), (222, 224, 228), 1)
    # Angled partial center gutter crease (does not touch top 20% margin!)
    cv2.line(img, (496, 210), (508, 690), (145, 148, 152), 2)
    # Segmented bottom book-edge arch blobs in bottom margin
    cv2.rectangle(img, (180, int(0.955 * h)), (320, int(0.968 * h)), (35, 35, 40), -1)
    cv2.rectangle(img, (540, int(0.952 * h)), (720, int(0.965 * h)), (35, 35, 40), -1)
    # Thin 1px dark-gray horizontal circuit wire & resistor box
    cv2.line(img, (620, 230), (760, 230), (115, 118, 122), 1)
    cv2.rectangle(img, (660, 215), (720, 245), (35, 35, 40), 2)
    # Washed-out pale orange pen annotation
    cv2.putText(img, "F(s)", (160, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (125, 208, 245), 3, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", img)
    assert ok

    res = preprocess_image(
        buf.tobytes(),
        PreprocessOptions(quality_mode="high", remove_lines=True, auto_crop=True, auto_deskew=False, clean_margins=True),
    )
    # Spine crease removed, segmented bottom edge arches removed, thin wire intact, vivid orange hex
    assert np.sum(res.ink_mask[220:670, 492:512] > 0) == 0
    assert np.sum(res.ink_mask[int(0.945 * h) :, :] > 0) == 0
    assert np.sum(res.ink_mask[228:233, 622:658] > 0) >= 28
    orange_hexes = [c for c in res.hi_palette if c != "#111827"]
    assert len(orange_hexes) == 1
    r_val = int(orange_hexes[0][1:3], 16)
    g_val = int(orange_hexes[0][3:5], 16)
    b_val = int(orange_hexes[0][5:7], 16)
    # Must be vivid & darker/legible on white (not pale cream with b_val > 140)
    assert r_val > g_val > b_val
    assert b_val < 110


def test_jpeg_420_small_colored_kanji_holes_and_ruled_line_crossings() -> None:
    """Small JPEG-compressed colored characters keep interior holes open and crossing strokes survive line removal."""
    w, h = 900, 650
    img = np.full((h, w, 3), 252, dtype=np.uint8)
    for y in range(90, 580, 48):
        cv2.line(img, (30, y), (870, y), (224, 226, 229), 1)
    # Dark pen text so notebook enters dark-pen lined mode
    cv2.putText(img, "Circuit Analysis", (80, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (28, 28, 32), 3, cv2.LINE_AA)
    # Lightly written vertical/diagonal character stroke (gray ~206) crossing ruled line at y=234
    cv2.line(img, (260, 218), (272, 250), (204, 205, 208), 2, cv2.LINE_AA)
    # Tiny 14x16 orange box-with-crossbar (like small orange kanji '日'/'時')
    cv2.rectangle(img, (520, 310), (533, 326), (55, 145, 232), 2)
    cv2.line(img, (520, 318), (533, 318), (55, 145, 232), 2)

    # Encode as real JPEG (4:2:0 chroma subsampling smears chroma into the 5x6 interior white holes!)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    assert ok

    res = preprocess_image(
        buf.tobytes(),
        PreprocessOptions(quality_mode="high", color_mode="color", remove_lines=True, auto_crop=False, auto_deskew=False),
    )
    s = res.hi_scale
    # Upper and lower counters inside tiny JPEG orange glyph must stay open (0), while border is ink (255)
    assert res.hi_ink_mask[314 * s, 526 * s] == 0
    assert res.hi_ink_mask[322 * s, 526 * s] == 0
    assert res.hi_ink_mask[310 * s, 526 * s] == 255
    # Crossing light stroke at y=234 survives while bare ruled line at x=700 vanishes
    assert np.sum(res.ink_mask[231:238, 262:271] > 0) >= 6
    assert np.sum(res.ink_mask[231:238, 680:780] > 0) == 0
