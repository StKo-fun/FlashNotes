"""Print-grade OpenCV + 4x Dual-Sigma optical deconvolution preprocessing pipeline for FlashNotes."""

from __future__ import annotations

import io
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
    remove_lines: bool = False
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
    # Mask outer edges so borders/UI marks don't skew the projection profile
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


def suppress_ruled_lines(normalized_bgr: np.ndarray) -> np.ndarray:
    """Remove low-chroma ruled/grid lines while protecting crossing text and ink."""
    h, w = normalized_bgr.shape[:2]
    gray = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

    faint_mask = ((gray > 125) & (gray < 246) & (chroma < 28.0)).astype(np.uint8) * 255

    horiz_len = max(40, w // 10)
    vert_len = max(40, h // 10)
    horiz_lines = cv2.morphologyEx(
        faint_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    )
    vert_lines = cv2.morphologyEx(
        faint_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))
    )

    horiz_band = cv2.dilate(
        horiz_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1
    )
    vert_band = cv2.dilate(
        vert_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=1
    )

    strong_ink = (gray <= 120).astype(np.uint8) * 255
    vert_bridge = cv2.dilate(
        strong_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)), iterations=1
    )
    horiz_bridge = cv2.dilate(
        strong_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)), iterations=1
    )

    erase_mask = (((horiz_band > 0) & (vert_bridge == 0)) | ((vert_band > 0) & (horiz_bridge == 0))) & (
        strong_ink == 0
    )
    out = normalized_bgr.copy()
    out[erase_mask] = (255, 255, 255)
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
    """Anti-staircase curved strokes at 3x/4x while leaving small punctuation dots crisp."""
    if hi_scale < 3 or not np.any(mask):
        return mask
    dot_area_limit = 4 * hi_scale * hi_scale
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    small_dots = np.zeros_like(mask)
    if num_labels > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        is_dot = np.zeros(num_labels, dtype=bool)
        is_dot[1:] = areas[1:] <= dot_area_limit
        small_dots = np.where(is_dot[labels], np.uint8(255), np.uint8(0))

    blurred = cv2.GaussianBlur(mask, (3, 3), 0.65)
    smoothed = np.where(blurred >= 127, np.uint8(255), np.uint8(0))
    return cv2.bitwise_or(smoothed, small_dots)


def _remove_border_desk_artifacts(mask: np.ndarray, hi_scale: int) -> np.ndarray:
    """Discard outer-edge desk slabs, shadow strips, and edge-clipped stray slivers."""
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

        touches_top = y0 <= margin
        touches_bot = y1 >= (h - margin)
        touches_left = x0 <= margin
        touches_right = x1 >= (w - margin)
        if not (touches_top or touches_bot or touches_left or touches_right):
            continue

        # 1. Long edge-hugging shadow strip along page edge
        if (touches_top or touches_bot) and bw > 0.08 * w and bh < 0.08 * h:
            out[labels == cid] = 0
            continue
        if (touches_left or touches_right) and bh > 0.08 * h and bw < 0.08 * w:
            out[labels == cid] = 0
            continue

        # 2. Stray mark clipped at the outer 3.5% border
        cx, cy = float(centroids[cid][0]), float(centroids[cid][1])
        clipped = x0 <= clip_margin or y0 <= clip_margin or x1 >= (w - clip_margin) or y1 >= (h - clip_margin)
        in_outer_band = cx < 0.035 * w or cx > 0.965 * w or cy < 0.035 * h or cy > 0.965 * h
        if clipped and in_outer_band and area < total_area * 0.04:
            out[labels == cid] = 0
            continue

        # 3. Massive thick solid desk slab
        if area >= total_area * 0.003:
            comp = np.where(labels[y0:y1, x0:x1] == cid, np.uint8(255), np.uint8(0))
            max_half_w = float(np.max(cv2.distanceTransform(comp, cv2.DIST_L2, 3)))
            if max_half_w > 7.5 * hi_scale:
                out[labels == cid] = 0

    return out


def _cluster_chromatic_palette(
    normalized_bgr: np.ndarray,
    ink_mask_1x: np.ndarray,
    chroma_1x: np.ndarray,
    options: PreprocessOptions,
) -> tuple[list[tuple[str, np.ndarray]], list[str], np.ndarray]:
    """Build crisp neutral + chromatic color layers and native/supersampled palette."""
    h, w = ink_mask_1x.shape
    ys, xs = np.where(ink_mask_1x > 0)
    if len(ys) == 0:
        return [], [], np.full_like(normalized_bgr, 255)

    if options.color_mode == "monochrome":
        bgr_val = _hex_to_bgr(options.mono_color)
        hex_col = _bgr_to_hex(bgr_val)
        enhanced = np.full_like(normalized_bgr, 255)
        enhanced[ink_mask_1x > 0] = bgr_val
        return [(hex_col, ink_mask_1x.copy())], [hex_col], enhanced

    ink_chroma = chroma_1x[ys, xs]
    chroma_frac = float(np.mean(ink_chroma >= 22.0))
    if chroma_frac < 0.012:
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
        enhanced = np.full_like(normalized_bgr, 255)
        enhanced[ink_mask_1x > 0] = bgr_val
        return [(hex_col, ink_mask_1x.copy())], [hex_col], enhanced

    lab_img = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB)
    ink_bgr = normalized_bgr[ys, xs].astype(np.float32)
    ink_lab = lab_img[ys, xs].astype(np.float32)
    n_pixels = len(ys)

    neutral_sel = ink_chroma < 16.0
    chroma_sel = ~neutral_sel
    n_neutral = int(np.sum(neutral_sel))
    n_chroma = int(np.sum(chroma_sel))
    has_neutral = n_neutral >= max(10, int(n_pixels * 0.005))

    max_total = int(np.clip(options.max_colors, 2, 8))
    enhanced = np.full_like(normalized_bgr, 255)
    layers_with_meta: list[tuple[float, int, str, np.ndarray]] = []

    if has_neutral:
        neut_bgr = ink_bgr[neutral_sel]
        neut_l = ink_lab[neutral_sel, 0]
        l_cut = float(np.percentile(neut_l, 45))
        core = neut_bgr[neut_l <= l_cut]
        rep_neut = np.clip(np.median(core if len(core) > 0 else neut_bgr, axis=0), 0, 255).astype(
            np.uint8
        )
        neut_hex = "#111827" if float(np.mean(rep_neut)) < 140.0 else _bgr_to_hex(rep_neut)
        neut_bgr_final = _hex_to_bgr(neut_hex) if neut_hex == "#111827" else rep_neut
        neut_mask = np.zeros((h, w), dtype=np.uint8)
        neut_mask[ys[neutral_sel], xs[neutral_sel]] = 255
        enhanced[ys[neutral_sel], xs[neutral_sel]] = neut_bgr_final
        layers_with_meta.append((float(np.mean(neut_l)), -n_neutral, neut_hex, neut_mask))

    if n_chroma > 0:
        chroma_indices = np.arange(n_pixels) if not has_neutral else np.where(chroma_sel)[0]
        c_bgr = ink_bgr[chroma_indices]
        c_lab = ink_lab[chroma_indices]
        c_feat = np.column_stack(
            [c_lab[:, 0] * 0.6, c_lab[:, 1] * 1.35, c_lab[:, 2] * 1.35]
        ).astype(np.float32)

        k_chroma_max = max(1, max_total - (1 if has_neutral else 0))
        k_target = min(k_chroma_max, len(chroma_indices))

        if k_target <= 1 or len(chroma_indices) < 12:
            labels = np.zeros(len(chroma_indices), dtype=np.int32)
            active = [0]
            centers_lab = np.array([np.median(c_lab, axis=0)], dtype=np.float32)
        else:
            if len(c_feat) > 35000:
                rng = np.random.default_rng(42)
                sample_feat = c_feat[rng.choice(len(c_feat), size=35000, replace=False)]
            else:
                sample_feat = c_feat

            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
            _, _, centers_feat = cv2.kmeans(
                sample_feat, k_target, None, criteria, attempts=3, flags=cv2.KMEANS_PP_CENTERS
            )
            dists = np.linalg.norm(c_feat[:, None, :] - centers_feat[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)

            centers_lab = np.zeros((k_target, 3), dtype=np.float32)
            for cid in range(k_target):
                m = labels == cid
                if np.any(m):
                    centers_lab[cid] = np.mean(c_lab[m], axis=0)

            active = [cid for cid in range(k_target) if np.any(labels == cid)]
            merged = True
            while merged and len(active) > 1:
                merged = False
                best_pair: tuple[int, int] | None = None
                best_dist = 24.0
                for i_idx in range(len(active)):
                    for j_idx in range(i_idx + 1, len(active)):
                        ci, cj = active[i_idx], active[j_idx]
                        d = float(np.linalg.norm(centers_lab[ci] - centers_lab[cj]))
                        if d < best_dist:
                            best_dist = d
                            best_pair = (ci, cj)
                if best_pair is not None:
                    ci, cj = best_pair
                    mi = labels == ci
                    mj = labels == cj
                    cnt_i, cnt_j = int(np.sum(mi)), int(np.sum(mj))
                    if cnt_i + cnt_j > 0:
                        centers_lab[ci] = (
                            centers_lab[ci] * cnt_i + centers_lab[cj] * cnt_j
                        ) / float(cnt_i + cnt_j)
                    labels[mj] = ci
                    active.remove(cj)
                    merged = True

        min_cluster_px = max(12, int(n_pixels * 0.005))
        counts = {cid: int(np.sum(labels == cid)) for cid in active}
        surviving = [cid for cid in active if counts[cid] >= min_cluster_px]
        if not surviving:
            surviving = [max(active, key=lambda c: counts[c])]

        if len(surviving) < len(active):
            surv_centers = np.array([centers_lab[c] for c in surviving], dtype=np.float32)
            dropped = list(set(active) - set(surviving))
            dropped_mask = np.isin(labels, dropped)
            if np.any(dropped_mask):
                re_dists = np.linalg.norm(
                    c_lab[dropped_mask][:, None, :] - surv_centers[None, :, :], axis=2
                )
                nearest_idx = np.argmin(re_dists, axis=1)
                labels[dropped_mask] = np.array([surviving[idx] for idx in nearest_idx])

        for cid in surviving:
            px_sel = labels == cid
            cnt = int(np.sum(px_sel))
            if cnt == 0:
                continue
            cluster_bgr = c_bgr[px_sel]
            cluster_ch = np.hypot(c_lab[px_sel, 1] - 128.0, c_lab[px_sel, 2] - 128.0)
            ch_cut = float(np.percentile(cluster_ch, 50))
            core_bgr = cluster_bgr[cluster_ch >= ch_cut]
            rep_bgr = np.clip(
                np.median(core_bgr if len(core_bgr) > 0 else cluster_bgr, axis=0), 0, 255
            ).astype(np.uint8)
            hex_col = _bgr_to_hex(rep_bgr)

            orig_idx = chroma_indices[px_sel]
            layer_mask = np.zeros((h, w), dtype=np.uint8)
            layer_mask[ys[orig_idx], xs[orig_idx]] = 255
            enhanced[ys[orig_idx], xs[orig_idx]] = rep_bgr

            layers_with_meta.append((float(np.mean(c_lab[px_sel, 0])), -cnt, hex_col, layer_mask))

    layers_with_meta.sort(key=lambda item: (item[0], item[1]))
    color_layers = [(hex_col, mask) for _, _, hex_col, mask in layers_with_meta]
    palette = [hex_col for hex_col, _ in color_layers]
    return color_layers, palette, enhanced


def extract_supersampled_ink(
    cropped_bgr: np.ndarray,
    normalized_bgr: np.ndarray,
    bg_gray: np.ndarray,
    options: PreprocessOptions,
    used_corners: list[list[float]] | None = None,
    deskew_angle: float = 0.0,
) -> PreprocessResult:
    """Extract razor-sharp 4x dual-sigma deconvolved ink mask + color layers."""
    h, w = normalized_bgr.shape[:2]
    hi_scale = _choose_supersample_scale(w, h, options.quality_mode)
    hi_w, hi_h = w * hi_scale, h * hi_scale

    gray_1x = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)
    lab_1x = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma_1x = np.hypot(lab_1x[:, :, 1] - 128.0, lab_1x[:, :, 2] - 128.0)
    chroma_1x[bg_gray < 80.0] = 0.0

    if hi_scale > 1:
        up_gray = cv2.resize(gray_1x, (hi_w, hi_h), interpolation=cv2.INTER_LANCZOS4).astype(
            np.float32
        )
        chroma_hi = cv2.resize(chroma_1x, (hi_w, hi_h), interpolation=cv2.INTER_LINEAR)
    else:
        up_gray = gray_1x.astype(np.float32)
        chroma_hi = chroma_1x

    # Dual-sigma optical PSF deconvolution: broad sigma restores blurred gaps & thin strokes,
    # fine sigma locks down crisp sub-pixel edges.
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

    hi_mask = _smooth_hi_contours_preserve_dots(hi_mask, hi_scale)

    if hi_scale > 1:
        ink_mask_1x = np.where(
            cv2.resize(hi_mask, (w, h), interpolation=cv2.INTER_AREA) >= 85,
            np.uint8(255),
            np.uint8(0),
        )
    else:
        ink_mask_1x = hi_mask.copy()

    color_layers, palette, cleaned_bgr = _cluster_chromatic_palette(
        normalized_bgr, ink_mask_1x, chroma_1x, options
    )

    cleaned_rgba = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGBA)
    cleaned_rgba[:, :, 3] = ink_mask_1x

    if len(palette) <= 1:
        hex_col = palette[0] if palette else "#111827"
        b, g, r = _hex_to_bgr(hex_col)
        hi_rgba = np.full((hi_h, hi_w, 4), (r, g, b, 0), dtype=np.uint8)
        hi_rgba[:, :, 3] = hi_mask
        hi_rgba[hi_mask == 0] = (255, 255, 255, 0)
    else:
        up_cleaned = cv2.resize(cleaned_bgr, (hi_w, hi_h), interpolation=cv2.INTER_NEAREST)
        hi_rgba = cv2.cvtColor(up_cleaned, cv2.COLOR_BGR2RGBA)
        hi_rgba[hi_mask == 0] = (255, 255, 255, 0)
        hi_rgba[:, :, 3] = hi_mask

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
    )


def extract_ink_mask_and_colors(
    normalized_bgr: np.ndarray,
    options: PreprocessOptions,
) -> PreprocessResult:
    """Backward-compatible wrapper when starting directly from normalized_bgr."""
    bg_gray = np.full(normalized_bgr.shape[:2], 255.0, dtype=np.float32)
    return extract_supersampled_ink(normalized_bgr, normalized_bgr, bg_gray, options)


def preprocess_image(data: bytes, options: PreprocessOptions | None = None) -> PreprocessResult:
    """Run full page detection/warp, shadow normalization, auto-deskew, and 4x deblur extraction."""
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
            mat = cv2.getRotationMatrix2D((normalized.shape[1] / 2.0, normalized.shape[0] / 2.0), deskew_angle, 1.0)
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
