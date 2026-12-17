"""Print-grade OpenCV + 4x Dual-Sigma optical deconvolution & notebook background removal."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.filters import threshold_sauvola

QualityMode = Literal["high", "balanced", "pencil"]

_QUALITY_MAX_DIM: dict[str, int] = {
    "high": 2400,
    "pencil": 2200,
    "balanced": 1800,
}


@dataclass(slots=True)
class PreprocessOptions:
    """Configuration options for note/document image preprocessing."""

    quality_mode: QualityMode = "high"
    color_mode: Literal["color", "monochrome"] = "color"
    mono_color: str = "#111827"
    max_colors: int = 5
    sensitivity: int = 50  # 0..100
    shadow_strength: int = 65  # 0..100
    remove_lines: bool = True
    auto_crop: bool = True
    auto_deskew: bool = True
    clean_margins: bool = True
    min_speckle: int = 1
    thickness_adjust: int = 0  # -3..+3
    max_dimension: int = 0  # 0 = auto from quality_mode
    corners: list[list[float]] | None = None  # optional normalized [[x,y], ...]


@dataclass(slots=True)
class PreprocessResult:
    """Processed native and supersampled buffers for vectorization and previews."""

    width: int
    height: int
    cropped_bgr: np.ndarray
    normalized_bgr: np.ndarray
    ink_mask: np.ndarray  # native 1x uint8 0/255
    cleaned_bgr: np.ndarray
    cleaned_rgba: np.ndarray
    color_layers: list[tuple[str, np.ndarray]]
    used_corners: list[list[float]] = field(default_factory=list)
    deskew_angle: float = 0.0
    hi_scale: int = 1
    hi_width: int = 0
    hi_height: int = 0
    hi_rgba: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 4), dtype=np.uint8))
    hi_ink_mask: np.ndarray = field(default_factory=lambda: np.zeros((1, 1), dtype=np.uint8))
    hi_palette: list[str] = field(default_factory=list)
    hi_color_layers: list[tuple[str, np.ndarray]] = field(default_factory=list)


def _resolve_max_dimension(options: PreprocessOptions) -> int:
    if options.max_dimension > 0:
        return options.max_dimension
    return _QUALITY_MAX_DIM.get(options.quality_mode, 2400)


def _bgr_to_hex(bgr_color: np.ndarray | tuple[int, int, int]) -> str:
    b, g, r = (int(bgr_color[0]), int(bgr_color[1]), int(bgr_color[2]))
    return f"#{r:02x}{g:02x}{b:02x}"


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(c * 2 for c in cleaned)
    if len(cleaned) != 6:
        return (39, 24, 17)
    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
        return (b, g, r)
    except ValueError:
        return (39, 24, 17)


def load_image_from_bytes(data: bytes, max_dimension: int = 2400) -> np.ndarray:
    """Decode uploaded image bytes, apply EXIF orientation, and cap dimensions."""
    with Image.open(io.BytesIO(data)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode == "RGBA":
            bg = Image.new("RGB", pil_img.size, (255, 255, 255))
            bg.paste(pil_img, mask=pil_img.split()[3])
            rgb = np.array(bg, dtype=np.uint8)
        else:
            rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    max_dim = max(h, w)
    if max_dimension > 0 and max_dim > max_dimension:
        scale = max_dimension / float(max_dim)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return bgr


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_page_corners(bgr: np.ndarray) -> tuple[list[list[float]], bool]:
    """Detect the bright paper sheet quadrilateral inside a photo, returning normalized [0..1] corners."""
    full_corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    h, w = bgr.shape[:2]
    img_area = float(h * w)
    if img_area <= 0 or min(h, w) < 60:
        return full_corners, False

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (11, 11), 0)
    t_otsu, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    dark_ratio = float(np.mean(gray < min(115.0, float(t_otsu))))
    if dark_ratio < 0.04:
        return full_corners, False

    closed = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)),
    )
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_cc <= 1:
        return full_corners, False

    best_cc = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    paper_mask = np.where(labels == best_cc, np.uint8(255), np.uint8(0))
    contours, _ = cv2.findContours(paper_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return full_corners, False

    cnt = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    area_ratio = float(cv2.contourArea(hull)) / img_area
    if area_ratio < 0.25 or area_ratio > 0.96:
        return full_corners, False

    peri = cv2.arcLength(hull, True)
    quad: np.ndarray | None = None
    for eps in (0.015, 0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = approx.reshape(4, 2).astype(np.float32)
            break

    if quad is None:
        rect = cv2.minAreaRect(hull)
        quad = cv2.boxPoints(rect).astype(np.float32)

    ordered = _order_quad_points(quad)
    center = np.mean(ordered, axis=0, keepdims=True)
    inset = ordered + (center - ordered) * 0.018

    norm_corners = [
        [
            float(np.clip(pt[0] / float(w), 0.0, 1.0)),
            float(np.clip(pt[1] / float(h), 0.0, 1.0)),
        ]
        for pt in inset
    ]
    return norm_corners, True


def warp_page_quad(bgr: np.ndarray, norm_corners: list[list[float]]) -> np.ndarray:
    """Warp perspective using normalized [0..1] quad corners `(TL, TR, BR, BL)`."""
    if len(norm_corners) != 4:
        return bgr
    h, w = bgr.shape[:2]
    pts = np.array(
        [[float(pt[0]) * w, float(pt[1]) * h] for pt in norm_corners],
        dtype=np.float32,
    )
    ordered = _order_quad_points(pts)
    tl, tr, br, bl = ordered

    width_top = float(np.linalg.norm(tr - tl))
    width_bot = float(np.linalg.norm(br - bl))
    height_right = float(np.linalg.norm(br - tr))
    height_left = float(np.linalg.norm(bl - tl))

    target_w = int(round(max(width_top, width_bot)))
    target_h = int(round(max(height_right, height_left)))
    if target_w < 80 or target_h < 80:
        return bgr

    dst = np.array(
        [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered, dst)
    return cv2.warpPerspective(bgr, matrix, (target_w, target_h), flags=cv2.INTER_CUBIC)


def auto_crop_page(bgr: np.ndarray) -> np.ndarray:
    """Detect the bright paper sheet and warp it upright if detected."""
    corners, detected = detect_page_corners(bgr)
    if not detected:
        return bgr
    return warp_page_quad(bgr, corners)


def remove_shadow_and_background(bgr: np.ndarray, shadow_strength: int = 65) -> tuple[np.ndarray, np.ndarray]:
    """Normalize paper illumination without pre-blurring text and without amplifying dark borders."""
    strength = int(np.clip(shadow_strength, 0, 100))
    if strength == 0:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return bgr.copy(), gray

    h, w = bgr.shape[:2]
    small_w = max(16, w // 4)
    small_h = max(16, h // 4)
    small = cv2.resize(bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)

    k_broad = int(round(11 + (strength / 100.0) * 26))
    k_broad = max(7, min(k_broad, min(small_w, small_h) | 1))
    if k_broad % 2 == 0:
        k_broad += 1

    k_local = max(7, (k_broad // 2) | 1)
    broad_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_broad, k_broad))
    local_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_local, k_local))
    median_k = max(5, (k_broad // 2) | 1)
    blur_broad_k = max(5, (k_broad // 2) | 1)
    blur_local_k = max(5, (k_local // 2) | 1)

    bg_channels: list[np.ndarray] = []
    for ch in cv2.split(small):
        closed_broad = cv2.morphologyEx(
            ch, cv2.MORPH_CLOSE, broad_kernel, borderType=cv2.BORDER_REPLICATE
        )
        bg_broad = cv2.medianBlur(closed_broad, median_k)
        bg_broad = cv2.GaussianBlur(
            bg_broad, (blur_broad_k, blur_broad_k), 0, borderType=cv2.BORDER_REPLICATE
        )

        closed_local = cv2.morphologyEx(
            ch, cv2.MORPH_CLOSE, local_kernel, borderType=cv2.BORDER_REPLICATE
        )
        bg_local = cv2.GaussianBlur(
            closed_local, (blur_local_k, blur_local_k), 0, borderType=cv2.BORDER_REPLICATE
        )

        blended = (0.65 * bg_broad.astype(np.float32) + 0.35 * bg_local.astype(np.float32)).astype(
            np.uint8
        )
        bg_channels.append(cv2.resize(blended, (w, h), interpolation=cv2.INTER_LINEAR))

    bg = cv2.merge(bg_channels).astype(np.float32)
    bg_gray = 0.114 * bg[:, :, 0] + 0.587 * bg[:, :, 1] + 0.299 * bg[:, :, 2]

    bg_safe = np.maximum(bg, 75.0)
    divided = (bgr.astype(np.float32) / bg_safe) * 255.0

    div_gray = 0.114 * divided[:, :, 0] + 0.587 * divided[:, :, 1] + 0.299 * divided[:, :, 2]
    paper_vals = div_gray[div_gray > 140.0]
    if paper_vals.size > 100:
        p90 = float(np.percentile(paper_vals, 90))
        if 210.0 <= p90 < 254.0:
            divided *= 255.0 / p90

    return np.clip(divided, 0, 255).astype(np.uint8), bg_gray


def deskew_document(
    cropped_bgr: np.ndarray,
    normalized_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Detect residual page tilt (+-5.5 deg) via projection-profile variance and level both buffers."""
    h, w = normalized_bgr.shape[:2]
    if min(h, w) < 120:
        return cropped_bgr, normalized_bgr, 0.0

    gray = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)
    sw, sh = max(64, w // 2), max(64, h // 2)
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)

    ink = np.clip(255.0 - small.astype(np.float32), 0.0, 255.0)
    ink[ink < 45.0] = 0.0
    ink[: int(sh * 0.06), :] = 0.0
    ink[int(sh * 0.92) :, :] = 0.0
    ink[:, : int(sw * 0.12)] = 0.0
    ink[:, int(sw * 0.95) :] = 0.0

    if float(np.sum(ink > 0)) < 80.0:
        return cropped_bgr, normalized_bgr, 0.0

    zero_score = float(np.var(np.sum(ink, axis=1)))
    best_ang = 0.0
    best_score = zero_score

    center_small = (sw / 2.0, sh / 2.0)
    for ang in np.linspace(-5.5, 5.5, 45):
        if abs(ang) < 1e-6:
            continue
        mat = cv2.getRotationMatrix2D(center_small, float(ang), 1.0)
        rot = cv2.warpAffine(ink, mat, (sw, sh), flags=cv2.INTER_LINEAR)
        score = float(np.var(np.sum(rot, axis=1)))
        if score > best_score:
            best_score = score
            best_ang = float(ang)

    for ang in np.linspace(best_ang - 0.3, best_ang + 0.3, 13):
        mat = cv2.getRotationMatrix2D(center_small, float(ang), 1.0)
        rot = cv2.warpAffine(ink, mat, (sw, sh), flags=cv2.INTER_LINEAR)
        score = float(np.var(np.sum(rot, axis=1)))
        if score > best_score:
            best_score = score
            best_ang = float(ang)

    if abs(best_ang) < 0.25 or best_score < zero_score * 1.03:
        return cropped_bgr, normalized_bgr, 0.0

    mat_full = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), best_ang, 1.0)
    norm_rot = cv2.warpAffine(
        normalized_bgr,
        mat_full,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    crop_rot = cv2.warpAffine(
        cropped_bgr,
        mat_full,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return crop_rot, norm_rot, round(best_ang, 2)


def _remove_center_binding_spine(
    out_bgr: np.ndarray,
    gray: np.ndarray,
    chroma: np.ndarray,
) -> None:
    """Detect and erase the vertical binding stitch/crease on open two-page notebook spreads."""
    h, w = gray.shape
    if w <= h * 1.05 or w < 300:
        return

    x_start = int(w * 0.45)
    x_end = int(w * 0.55)
    gutter_mask = (gray[:, x_start:x_end] < 234) & (chroma[:, x_start:x_end] < 24.0)
    counts = np.sum(gutter_mask, axis=0)
    if counts.size == 0:
        return

    best_dx = int(np.argmax(counts))
    peak = int(counts[best_dx])
    med = float(np.median(counts))
    if peak < max(int(0.14 * h), int(med * 2.5)) or med >= 0.16 * h:
        return

    # Confirm the stitch spans from near the top to near the bottom of the spread
    c_l = max(0, best_dx - 2)
    c_r = min(gutter_mask.shape[1], best_dx + 3)
    has_top = int(np.sum(gutter_mask[: int(h * 0.20), c_l:c_r])) >= 6
    has_bot = int(np.sum(gutter_mask[int(h * 0.80) :, c_l:c_r])) >= 6
    if not (has_top and has_bot):
        return

    sx = x_start + best_dx
    x0 = max(0, sx - 7)
    x1 = min(w, sx + 8)

    # Protect horizontal pen lines that cross across the gutter
    cross_ink = ((gray <= 155) | (chroma >= 22.0)).astype(np.uint8) * 255
    horiz_cross = cv2.morphologyEx(cross_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 1)))
    horiz_cross = cv2.dilate(horiz_cross, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    erase_band = (chroma[:, x0:x1] < 24.0) & (horiz_cross[:, x0:x1] == 0)
    out_bgr[:, x0:x1][erase_band] = (255, 255, 255)


def suppress_ruled_lines(normalized_bgr: np.ndarray) -> np.ndarray:
    """Remove curved/dotted notebook ruled lines, grid lines, and center binding spine."""
    h, w = normalized_bgr.shape[:2]
    gray = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

    # Tier 1: Very faint curved & dotted Campus ruled/grid lines (186 < gray < 252)
    faint1 = ((gray > 186) & (gray < 252) & (chroma < 22.0)).astype(np.uint8) * 255
    b1_h = cv2.morphologyEx(faint1, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
    t1_h = cv2.dilate(b1_h, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)
    h1 = cv2.morphologyEx(t1_h, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 26), 1)))
    h1 = cv2.dilate(h1, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)

    b1_v = cv2.morphologyEx(faint1, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))
    t1_v = cv2.dilate(b1_v, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=1)
    v1 = cv2.morphologyEx(t1_v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 26))))
    v1 = cv2.dilate(v1, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=1)

    ink1 = ((gray <= 184) | (chroma >= 20.0)).astype(np.uint8) * 255
    p1_h = cv2.dilate(ink1, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)), iterations=1)
    p1_v = cv2.dilate(ink1, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)), iterations=1)
    erase1 = ((h1 > 0) & (p1_h == 0)) | ((v1 > 0) & (p1_v == 0))

    # Tier 2: Medium-faint long straight solid ruled/grid lines (protects short fraction bars < 90px)
    faint2 = ((gray > 130) & (gray < 246) & (chroma < 26.0)).astype(np.uint8) * 255
    hlen2 = max(90, w // 8)
    vlen2 = max(90, h // 8)
    h2 = cv2.morphologyEx(faint2, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hlen2, 1)))
    v2 = cv2.morphologyEx(faint2, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vlen2)))
    h2 = cv2.dilate(h2, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)
    v2 = cv2.dilate(v2, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=1)

    strong2 = ((gray <= 125) | (chroma >= 24.0)).astype(np.uint8) * 255
    vb = cv2.dilate(strong2, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)), iterations=1)
    hb = cv2.dilate(strong2, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)), iterations=1)
    erase2 = (((h2 > 0) & (vb == 0)) | ((v2 > 0) & (hb == 0))) & (strong2 == 0)

    out = normalized_bgr.copy()
    out[erase1 | erase2] = (255, 255, 255)

    # Tier 3: Center binding stitch / gutter crease on open two-page spreads
    _remove_center_binding_spine(out, gray, chroma)
    return out


def _choose_supersample_scale(w: int, h: int, quality_mode: QualityMode) -> int:
    if quality_mode in ("high", "pencil"):
        if min(w, h) <= 1250 and max(w, h) <= 1750:
            return 4
        if max(w, h) <= 2100:
            return 3
        if max(w, h) <= 2800:
            return 2
        return 1
    return 2 if max(w, h) <= 2400 else 1


def _filter_small_speckles(mask: np.ndarray, min_speckle: int) -> np.ndarray:
    if min_speckle <= 1 or not np.any(mask):
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.zeros(num_labels, dtype=bool)
    keep[1:] = areas[1:] >= min_speckle
    return np.where(keep[labels], np.uint8(255), np.uint8(0))


def _smooth_hi_contours_preserve_dots(mask: np.ndarray, hi_scale: int) -> np.ndarray:
    """Nyquist-scale Gaussian anti-staircasing at 2x/3x/4x while preserving tiny dots & hairlines."""
    if hi_scale < 2 or not np.any(mask):
        return mask

    k = 2 * hi_scale + 1
    sigma = 0.48 * hi_scale
    blurred = cv2.GaussianBlur(mask, (k, k), sigma)
    smoothed = np.where(blurred >= 124, np.uint8(255), np.uint8(0))

    # Protect tiny isolated punctuation dots and ensure no small component vanishes
    dot_area_limit = 5 * hi_scale * hi_scale
    check_limit = 12 * hi_scale * hi_scale
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        restore_ids: list[int] = []
        for cid in range(1, num_labels):
            a = int(areas[cid])
            if a <= dot_area_limit:
                restore_ids.append(cid)
            elif a <= check_limit:
                x0 = int(stats[cid, cv2.CC_STAT_LEFT])
                y0 = int(stats[cid, cv2.CC_STAT_TOP])
                x1 = x0 + int(stats[cid, cv2.CC_STAT_WIDTH])
                y1 = y0 + int(stats[cid, cv2.CC_STAT_HEIGHT])
                comp_mask = labels[y0:y1, x0:x1] == cid
                if not np.any(smoothed[y0:y1, x0:x1][comp_mask]):
                    restore_ids.append(cid)
        if restore_ids:
            keep_orig = np.isin(labels, restore_ids)
            smoothed = np.where(keep_orig, np.uint8(255), smoothed)

    return smoothed


def _remove_border_desk_artifacts(mask: np.ndarray, hi_scale: int) -> np.ndarray:
    """Discard outer-edge desk slabs, book-edge arches, and edge-clipped stray slivers."""
    h, w = mask.shape
    if not np.any(mask):
        return mask
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    total_area = float(h * w)
    out = mask.copy()
    margin = 3 * hi_scale
    clip_margin = 2 * hi_scale

    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        x1 = x0 + bw
        y1 = y0 + bh

        # Open-book curved outer page-edge arches inside outer margins
        if y0 >= int(0.905 * h) and bw >= int(0.35 * w) and bh <= int(0.095 * h):
            out[labels == cid] = 0
            if bw >= int(0.50 * w):
                out[y1:, x0:x1] = 0
            continue
        if y1 <= int(0.08 * h) and bw >= int(0.35 * w) and bh <= int(0.085 * h):
            out[labels == cid] = 0
            if bw >= int(0.50 * w):
                out[:y0, x0:x1] = 0
            continue
        if (x1 <= int(0.06 * w) or x0 >= int(0.94 * w)) and bh >= int(0.35 * h) and bw <= int(0.07 * w):
            out[labels == cid] = 0
            continue

        touches_top = y0 <= margin
        touches_bot = y1 >= (h - margin)
        touches_left = x0 <= margin
        touches_right = x1 >= (w - margin)
        if not (touches_top or touches_bot or touches_left or touches_right):
            continue

        if (touches_top or touches_bot) and bw > 0.08 * w and bh < 0.08 * h:
            out[labels == cid] = 0
            continue
        if (touches_left or touches_right) and bh > 0.08 * h and bw < 0.08 * w:
            out[labels == cid] = 0
            continue

        cx, cy = float(centroids[cid][0]), float(centroids[cid][1])
        clipped = x0 <= clip_margin or y0 <= clip_margin or x1 >= (w - clip_margin) or y1 >= (h - clip_margin)
        in_outer_band = cx < 0.035 * w or cx > 0.965 * w or cy < 0.035 * h or cy > 0.965 * h
        if clipped and in_outer_band and area < total_area * 0.04:
            out[labels == cid] = 0
            continue

        if area >= total_area * 0.003:
            comp = np.where(labels[y0:y1, x0:x1] == cid, np.uint8(255), np.uint8(0))
            max_half_w = float(np.max(cv2.distanceTransform(comp, cv2.DIST_L2, 3)))
            if max_half_w > 7.5 * hi_scale:
                out[labels == cid] = 0

    return out


def _cluster_hue_and_build_hi_layers(
    normalized_bgr: np.ndarray,
    ink_mask_1x: np.ndarray,
    hi_mask: np.ndarray,
    da_1x: np.ndarray,
    db_1x: np.ndarray,
    chroma_1x: np.ndarray,
    hi_scale: int,
    options: PreprocessOptions,
) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]], list[str], np.ndarray]:
    """Group ink by pen hue angle and build independently smoothed supersampled layers."""
    h, w = ink_mask_1x.shape
    hi_h, hi_w = hi_mask.shape
    ys, xs = np.where(ink_mask_1x > 0)
    if len(ys) == 0 or not np.any(hi_mask):
        return [], [], [], np.full_like(normalized_bgr, 255)

    # Monochrome or Auto-Monochrome Guard
    ink_chroma = chroma_1x[ys, xs]
    chroma_frac = float(np.mean(ink_chroma >= 22.0))
    if options.color_mode == "monochrome" or chroma_frac < 0.012:
        if options.color_mode == "monochrome":
            bgr_val = _hex_to_bgr(options.mono_color)
            hex_col = _bgr_to_hex(bgr_val)
        else:
            ink_gray = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)[ys, xs]
            l_cut = float(np.percentile(ink_gray, 35))
            core = normalized_bgr[ys, xs][ink_gray <= l_cut]
            rep_bgr = np.clip(
                np.median(core if len(core) > 0 else normalized_bgr[ys, xs], axis=0), 0, 255
            ).astype(np.uint8)
            if float(np.mean(rep_bgr)) < 150.0:
                hex_col = "#111827"
                bgr_val = _hex_to_bgr(hex_col)
            else:
                hex_col = _bgr_to_hex(rep_bgr)
                bgr_val = (int(rep_bgr[0]), int(rep_bgr[1]), int(rep_bgr[2]))

        smooth_hi = _smooth_hi_contours_preserve_dots(hi_mask, hi_scale)
        if hi_scale > 1:
            mask_1x = np.where(
                cv2.resize(smooth_hi, (w, h), interpolation=cv2.INTER_AREA) >= 85,
                np.uint8(255),
                np.uint8(0),
            )
        else:
            mask_1x = smooth_hi.copy()
        enhanced = np.full_like(normalized_bgr, 255)
        enhanced[mask_1x > 0] = bgr_val
        return [(hex_col, mask_1x)], [(hex_col, smooth_hi)], [hex_col], enhanced

    # Hue-Angle Pen Clustering on core chromatic pixels
    n_pixels = len(ys)
    neutral_sel_1x = ink_chroma < 16.0
    n_neutral = int(np.sum(neutral_sel_1x))
    has_neutral = n_neutral >= max(10, int(n_pixels * 0.005))

    max_total = int(np.clip(options.max_colors, 2, 8))
    k_chroma_max = max(1, max_total - (1 if has_neutral else 0))

    core_sel_1x = ink_chroma >= 24.0
    if int(np.sum(core_sel_1x)) < 12:
        core_sel_1x = ink_chroma >= 16.0

    cy, cx = ys[core_sel_1x], xs[core_sel_1x]
    c_ch = np.maximum(chroma_1x[cy, cx], 1e-4)
    unit_ab = np.column_stack([da_1x[cy, cx] / c_ch, db_1x[cy, cx] / c_ch]).astype(np.float32)

    surviving_units: list[np.ndarray] = []
    surviving_hex: list[str] = []

    if len(unit_ab) > 0:
        k_target = min(k_chroma_max, len(unit_ab))
        if k_target <= 1 or len(unit_ab) < 12:
            labels = np.zeros(len(unit_ab), dtype=np.int32)
            active = [0]
            centers = np.array([np.mean(unit_ab, axis=0)], dtype=np.float32)
        else:
            if len(unit_ab) > 35000:
                rng = np.random.default_rng(42)
                sample = unit_ab[rng.choice(len(unit_ab), size=35000, replace=False)]
            else:
                sample = unit_ab
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.02)
            _, _, centers = cv2.kmeans(
                sample, k_target, None, criteria, attempts=3, flags=cv2.KMEANS_PP_CENTERS
            )
            norms = np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-6)
            centers = centers / norms
            # Assign by highest cosine similarity
            dots = unit_ab @ centers.T
            labels = np.argmax(dots, axis=1)
            active = [cid for cid in range(k_target) if np.any(labels == cid)]

        # Normalize centers from assigned pixels
        for cid in active:
            m = labels == cid
            mean_v = np.mean(unit_ab[m], axis=0)
            nrm = float(np.linalg.norm(mean_v))
            if nrm > 1e-6:
                centers[cid] = mean_v / nrm

        # Greedily merge clusters closer than 28 degrees in hue angle (cos > 0.8829)
        cos_thresh = math.cos(math.radians(28.0))
        merged = True
        while merged and len(active) > 1:
            merged = False
            best_pair: tuple[int, int] | None = None
            best_cos = cos_thresh
            for i_idx in range(len(active)):
                for j_idx in range(i_idx + 1, len(active)):
                    ci, cj = active[i_idx], active[j_idx]
                    cval = float(np.dot(centers[ci], centers[cj]))
                    if cval > best_cos:
                        best_cos = cval
                        best_pair = (ci, cj)
            if best_pair is not None:
                ci, cj = best_pair
                mi = labels == ci
                mj = labels == cj
                cnt_i, cnt_j = int(np.sum(mi)), int(np.sum(mj))
                blended = centers[ci] * cnt_i + centers[cj] * cnt_j
                nrm = float(np.linalg.norm(blended))
                if nrm > 1e-6:
                    centers[ci] = blended / nrm
                labels[mj] = ci
                active.remove(cj)
                merged = True

        min_cluster_px = max(15, int(len(unit_ab) * 0.005))
        counts = {cid: int(np.sum(labels == cid)) for cid in active}
        surviving = [cid for cid in active if counts[cid] >= min_cluster_px]
        if not surviving:
            surviving = [max(active, key=lambda c: counts[c])]

        if len(surviving) < len(active):
            surv_mat = np.array([centers[c] for c in surviving], dtype=np.float32)
            dropped = list(set(active) - set(surviving))
            dropped_mask = np.isin(labels, dropped)
            if np.any(dropped_mask):
                re_dots = unit_ab[dropped_mask] @ surv_mat.T
                nearest = np.argmax(re_dots, axis=1)
                labels[dropped_mask] = np.array([surviving[idx] for idx in nearest])

        for cid in surviving:
            sel = labels == cid
            if not np.any(sel):
                continue
            cluster_bgr = normalized_bgr[cy[sel], cx[sel]]
            cluster_ch = c_ch[sel]
            ch_cut = float(np.percentile(cluster_ch, 50))
            core_bgr = cluster_bgr[cluster_ch >= ch_cut]
            rep_bgr = np.clip(
                np.median(core_bgr if len(core_bgr) > 0 else cluster_bgr, axis=0), 0, 255
            ).astype(np.uint8)
            surviving_units.append(centers[cid].astype(np.float32))
            surviving_hex.append(_bgr_to_hex(rep_bgr))

    # Neutral pen color
    neut_hex = "#111827"
    if has_neutral:
        neut_bgr = normalized_bgr[ys[neutral_sel_1x], xs[neutral_sel_1x]].astype(np.float32)
        neut_gray = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)[ys[neutral_sel_1x], xs[neutral_sel_1x]]
        g_cut = float(np.percentile(neut_gray, 45))
        core_n = neut_bgr[neut_gray <= g_cut]
        rep_n = np.clip(np.median(core_n if len(core_n) > 0 else neut_bgr, axis=0), 0, 255).astype(
            np.uint8
        )
        if float(np.mean(rep_n)) >= 145.0:
            neut_hex = _bgr_to_hex(rep_n)

    # Partition hi_mask smoothly at supersampled resolution (no INTER_NEAREST staircases!)
    if hi_scale > 1:
        da_hi = cv2.resize(da_1x, (hi_w, hi_h), interpolation=cv2.INTER_LINEAR)
        db_hi = cv2.resize(db_1x, (hi_w, hi_h), interpolation=cv2.INTER_LINEAR)
    else:
        da_hi = da_1x
        db_hi = db_1x
    chroma_hi = np.hypot(da_hi, db_hi)

    hi_layers_meta: list[tuple[float, int, str, np.ndarray]] = []
    enhanced = np.full_like(normalized_bgr, 255)

    hi_active = hi_mask > 0
    if has_neutral:
        neut_hi_raw = np.where(hi_active & (chroma_hi < 18.0), np.uint8(255), np.uint8(0))
        neut_hi = _smooth_hi_contours_preserve_dots(neut_hi_raw, hi_scale)
        cnt_n = int(np.sum(neut_hi > 0))
        if cnt_n > 0:
            hi_layers_meta.append((0.0, -cnt_n, neut_hex, neut_hi))

    if surviving_units:
        chroma_hi_sel = hi_active & (chroma_hi >= 18.0) if has_neutral else hi_active
        hy, hx = np.where(chroma_hi_sel)
        if len(hy) > 0:
            u_mat = np.array(surviving_units, dtype=np.float32)  # (K, 2)
            px_ab = np.column_stack([da_hi[hy, hx], db_hi[hy, hx]]).astype(np.float32)
            assign = np.argmax(px_ab @ u_mat.T, axis=1)
            for k_idx, hex_col in enumerate(surviving_hex):
                sel = assign == k_idx
                if not np.any(sel):
                    continue
                raw_layer = np.zeros((hi_h, hi_w), dtype=np.uint8)
                raw_layer[hy[sel], hx[sel]] = 255
                smooth_layer = _smooth_hi_contours_preserve_dots(raw_layer, hi_scale)
                cnt_k = int(np.sum(smooth_layer > 0))
                if cnt_k > 0:
                    b, g, r = _hex_to_bgr(hex_col)
                    lum = 0.114 * b + 0.587 * g + 0.299 * r
                    hi_layers_meta.append((lum, -cnt_k, hex_col, smooth_layer))

    hi_layers_meta.sort(key=lambda item: (item[0], item[1]))
    hi_color_layers = [(hex_col, mask_hi) for _, _, hex_col, mask_hi in hi_layers_meta]
    palette = [hex_col for hex_col, _ in hi_color_layers]

    color_layers_1x: list[tuple[str, np.ndarray]] = []
    for hex_col, mask_hi in hi_color_layers:
        if hi_scale > 1:
            m1 = np.where(
                cv2.resize(mask_hi, (w, h), interpolation=cv2.INTER_AREA) >= 85,
                np.uint8(255),
                np.uint8(0),
            )
        else:
            m1 = mask_hi.copy()
        color_layers_1x.append((hex_col, m1))
        enhanced[m1 > 0] = _hex_to_bgr(hex_col)

    return color_layers_1x, hi_color_layers, palette, enhanced


def extract_supersampled_ink(
    cropped_bgr: np.ndarray,
    normalized_bgr: np.ndarray,
    bg_gray: np.ndarray,
    options: PreprocessOptions,
    used_corners: list[list[float]] | None = None,
    deskew_angle: float = 0.0,
) -> PreprocessResult:
    """Extract razor-sharp 4x dual-sigma deconvolved ink mask + smooth hue-clustered layers."""
    h, w = normalized_bgr.shape[:2]
    hi_scale = _choose_supersample_scale(w, h, options.quality_mode)
    hi_w, hi_h = w * hi_scale, h * hi_scale

    gray_1x = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)
    lab_1x = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    da_1x = lab_1x[:, :, 1] - 128.0
    db_1x = lab_1x[:, :, 2] - 128.0
    chroma_1x = np.hypot(da_1x, db_1x)
    chroma_1x[bg_gray < 80.0] = 0.0
    da_1x[bg_gray < 80.0] = 0.0
    db_1x[bg_gray < 80.0] = 0.0

    if hi_scale > 1:
        up_gray = cv2.resize(gray_1x, (hi_w, hi_h), interpolation=cv2.INTER_LANCZOS4).astype(
            np.float32
        )
        chroma_hi = cv2.resize(chroma_1x, (hi_w, hi_h), interpolation=cv2.INTER_LINEAR)
    else:
        up_gray = gray_1x.astype(np.float32)
        chroma_hi = chroma_1x

    sigma_psf = 0.80 * hi_scale if hi_scale >= 2 else 1.4
    sigma_fine = 0.30 * hi_scale if hi_scale >= 2 else 0.7
    blur_psf = cv2.GaussianBlur(up_gray, (0, 0), sigma_psf)
    blur_fine = cv2.GaussianBlur(up_gray, (0, 0), sigma_fine)
    deblur_hi = np.clip(
        up_gray + 1.15 * (up_gray - blur_psf) + 0.55 * (up_gray - blur_fine),
        0.0,
        255.0,
    ).astype(np.uint8)

    sens = float(np.clip(options.sensitivity, 0, 100))
    adj = int(np.clip(options.thickness_adjust, -3, 3))
    base_t = 152.0 + sens * 0.90 + adj * 9.0
    if options.quality_mode == "pencil":
        base_t += 16.0
    t_level = float(np.clip(base_t, 120.0, 236.0))

    ink_bool_hi = deblur_hi < t_level

    if options.quality_mode == "pencil":
        win = min(25, min(h, w) | 1)
        if win % 2 == 0:
            win = max(3, win - 1)
        sauv = threshold_sauvola(
            gray_1x.astype(np.float32),
            window_size=win,
            k=max(0.06, 0.22 - 0.1 * (sens / 100.0)),
        )
        pencil_1x = (
            ((gray_1x < sauv) & ((255.0 - gray_1x) >= 16.0) & (bg_gray >= 80.0)).astype(np.uint8)
            * 255
        )
        if hi_scale > 1:
            pencil_hi = cv2.resize(pencil_1x, (hi_w, hi_h), interpolation=cv2.INTER_LINEAR) >= 128
        else:
            pencil_hi = pencil_1x > 0
        ink_bool_hi = ink_bool_hi | pencil_hi

    if options.color_mode == "color":
        chroma_cutoff = max(18.0, 30.0 - 0.12 * sens)
        color_bool_hi = (chroma_hi >= chroma_cutoff) & (up_gray < 242.0)
        ink_bool_hi = ink_bool_hi | color_bool_hi

    hi_mask = np.where(ink_bool_hi, np.uint8(255), np.uint8(0))
    if options.clean_margins:
        hi_mask = _remove_border_desk_artifacts(hi_mask, hi_scale)

    if options.min_speckle > 0:
        min_speckle_hi = int(options.min_speckle) * (hi_scale * hi_scale)
        hi_mask = _filter_small_speckles(hi_mask, min_speckle_hi)

    if hi_scale > 1:
        ink_mask_1x = np.where(
            cv2.resize(hi_mask, (w, h), interpolation=cv2.INTER_AREA) >= 85,
            np.uint8(255),
            np.uint8(0),
        )
    else:
        ink_mask_1x = hi_mask.copy()

    color_layers, hi_color_layers, palette, cleaned_bgr = _cluster_hue_and_build_hi_layers(
        normalized_bgr,
        ink_mask_1x,
        hi_mask,
        da_1x,
        db_1x,
        chroma_1x,
        hi_scale,
        options,
    )

    # Combine smoothed layers into clean final ink_mask_1x & hi_mask
    if color_layers:
        combined_1x = np.zeros((h, w), dtype=np.uint8)
        for _, m in color_layers:
            combined_1x = cv2.bitwise_or(combined_1x, m)
        ink_mask_1x = combined_1x

    if hi_color_layers:
        combined_hi = np.zeros((hi_h, hi_w), dtype=np.uint8)
        for _, mh in hi_color_layers:
            combined_hi = cv2.bitwise_or(combined_hi, mh)
        hi_mask = combined_hi

    cleaned_rgba = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGBA)
    cleaned_rgba[:, :, 3] = ink_mask_1x

    if len(palette) <= 1:
        hex_col = palette[0] if palette else "#111827"
        b, g, r = _hex_to_bgr(hex_col)
        hi_rgba = np.full((hi_h, hi_w, 4), (r, g, b, 0), dtype=np.uint8)
        hi_rgba[:, :, 3] = hi_mask
        hi_rgba[hi_mask == 0] = (255, 255, 255, 0)
    else:
        hi_rgba = np.full((hi_h, hi_w, 4), (255, 255, 255, 0), dtype=np.uint8)
        for hex_col, mh in hi_color_layers:
            b, g, r = _hex_to_bgr(hex_col)
            hi_rgba[mh > 0] = (r, g, b, 255)

    return PreprocessResult(
        width=w,
        height=h,
        cropped_bgr=cropped_bgr,
        normalized_bgr=normalized_bgr,
        ink_mask=ink_mask_1x,
        cleaned_bgr=cleaned_bgr,
        cleaned_rgba=cleaned_rgba,
        color_layers=color_layers,
        used_corners=used_corners or [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        deskew_angle=deskew_angle,
        hi_scale=hi_scale,
        hi_width=hi_w,
        hi_height=hi_h,
        hi_rgba=hi_rgba,
        hi_ink_mask=hi_mask,
        hi_palette=palette,
        hi_color_layers=hi_color_layers,
    )


def extract_ink_mask_and_colors(
    normalized_bgr: np.ndarray,
    options: PreprocessOptions,
) -> PreprocessResult:
    """Backward-compatible wrapper when starting directly from normalized_bgr."""
    bg_gray = np.full(normalized_bgr.shape[:2], 255.0, dtype=np.float32)
    return extract_supersampled_ink(normalized_bgr, normalized_bgr, bg_gray, options)


def preprocess_image(data: bytes, options: PreprocessOptions | None = None) -> PreprocessResult:
    """Run full page detection/warp, shadow normalization, auto-deskew, line/spine clean, and 4x extraction."""
    opts = options or PreprocessOptions()
    max_dim = _resolve_max_dimension(opts)
    bgr = load_image_from_bytes(data, max_dimension=max_dim)

    used_corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    if opts.corners and len(opts.corners) == 4:
        used_corners = opts.corners
        bgr = warp_page_quad(bgr, opts.corners)
    elif opts.auto_crop:
        detected_corners, detected = detect_page_corners(bgr)
        if detected:
            used_corners = detected_corners
            bgr = warp_page_quad(bgr, detected_corners)

    normalized, bg_gray = remove_shadow_and_background(bgr, shadow_strength=opts.shadow_strength)
    deskew_angle = 0.0
    if opts.auto_deskew:
        bgr, normalized, deskew_angle = deskew_document(bgr, normalized)
        if abs(deskew_angle) > 0.0:
            mat = cv2.getRotationMatrix2D(
                (normalized.shape[1] / 2.0, normalized.shape[0] / 2.0), deskew_angle, 1.0
            )
            bg_gray = cv2.warpAffine(
                bg_gray,
                mat,
                (normalized.shape[1], normalized.shape[0]),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

    if opts.remove_lines:
        normalized = suppress_ruled_lines(normalized)

    return extract_supersampled_ink(
        bgr,
        normalized,
        bg_gray,
        opts,
        used_corners=used_corners,
        deskew_angle=deskew_angle,
    )
