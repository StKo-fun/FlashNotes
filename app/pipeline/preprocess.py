"""Print-grade OpenCV + Valley-Preserving Local-Ridge Hysteresis & Notebook Cleaner."""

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
    "high": 3000,
    "pencil": 2600,
    "balanced": 1900,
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

    # Outer perimeter guard: full-frame open notebooks on light gray desks have bright/gray outer
    # margins rather than dark desk/letterbox borders, so skip cropping to preserve the full spread.
    bw_m = max(4, int(min(h, w) * 0.025))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bw_m, :] = True
    border_mask[-bw_m:, :] = True
    border_mask[:, :bw_m] = True
    border_mask[:, -bw_m:] = True
    border_dark115 = float(np.mean(gray[border_mask] < min(115.0, float(t_otsu))))
    if border_dark115 < 0.30:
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

    # Interior vs exterior contrast guard so shaded half-pages are never misread as quad borders
    quad_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(quad_mask, np.round(ordered).astype(np.int32), 255)
    out_pixels = blur[quad_mask == 0]
    in_pixels = blur[quad_mask > 0]
    if out_pixels.size < 20 or in_pixels.size < 20:
        return full_corners, False
    outside_med = float(np.median(out_pixels))
    inside_med = float(np.median(in_pixels))
    if outside_med >= 135.0 or (inside_med - outside_med) < 40.0:
        return full_corners, False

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
    """Detect and erase the vertical binding stitch/crease (including angled/partial creases) on open spreads."""
    h, w = gray.shape
    if w <= h * 1.05 or w < 300:
        return

    x_start = int(w * 0.445)
    x_end = int(w * 0.555)
    gw = x_end - x_start
    if gw < 10:
        return

    gutter_mask = (gray[:, x_start:x_end] < 236) & (chroma[:, x_start:x_end] < 20.0)

    cross_ink = ((gray <= 155) | (chroma >= 20.0)).astype(np.uint8) * 255
    horiz_cross = cv2.morphologyEx(
        cross_ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 1))
    )
    horiz_cross = cv2.dilate(
        horiz_cross, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1
    )

    n_slices = 8
    slice_edges = np.linspace(0, h, n_slices + 1, dtype=int)
    active_slices: list[tuple[int, int, int, int]] = []
    slice_peaks: list[tuple[int, int]] = []

    for s in range(n_slices):
        y0, y1 = int(slice_edges[s]), int(slice_edges[s + 1])
        sh = max(1, y1 - y0)
        counts = np.sum(gutter_mask[y0:y1, :], axis=0)
        best_dx = int(np.argmax(counts))
        peak = int(counts[best_dx])
        med = float(np.median(counts))
        slice_peaks.append((best_dx, peak))
        if peak >= max(int(0.20 * sh), int(med * 2.5)) and med < 0.18 * sh:
            active_slices.append((s, y0, y1, best_dx))

    # Global fallback check if spine spans uniformly across slices
    if len(active_slices) < 2:
        counts_all = np.sum(gutter_mask, axis=0)
        best_dx = int(np.argmax(counts_all))
        peak = int(counts_all[best_dx])
        med = float(np.median(counts_all))
        if peak < max(int(0.14 * h), int(med * 2.5)) or med >= 0.16 * h:
            return
        c_l = max(0, best_dx - 2)
        c_r = min(gw, best_dx + 3)
        has_top = int(np.sum(gutter_mask[: int(h * 0.20), c_l:c_r])) >= 6
        has_bot = int(np.sum(gutter_mask[int(h * 0.80) :, c_l:c_r])) >= 6
        if not (has_top and has_bot):
            return
        sx = x_start + best_dx
        x0 = max(0, sx - 10)
        x1 = min(w, sx + 11)
        erase_band = (chroma[:, x0:x1] < 20.0) & (horiz_cross[:, x0:x1] == 0)
        out_bgr[:, x0:x1][erase_band] = (255, 255, 255)
        return

    # Support angled creases (up to ~3 deg post-deskew) via linear trend across detected slices
    s_arr = np.array([s for s, _, _, _ in active_slices], dtype=np.float64)
    dx_arr = np.array([d for _, _, _, d in active_slices], dtype=np.float64)
    tol = max(24, int(0.025 * w))
    if len(active_slices) >= 3:
        med_dx = float(np.median(dx_arr))
        inliers = np.abs(dx_arr - med_dx) <= tol
        if int(np.sum(inliers)) >= 2:
            slope, intercept = np.polyfit(s_arr[inliers], dx_arr[inliers], 1)
        else:
            slope, intercept = 0.0, med_dx
    else:
        if abs(dx_arr[1] - dx_arr[0]) > tol:
            return
        slope = (dx_arr[1] - dx_arr[0]) / max(1.0, (s_arr[1] - s_arr[0]))
        intercept = dx_arr[0] - slope * s_arr[0]

    for s in range(n_slices):
        y0, y1 = int(slice_edges[s]), int(slice_edges[s + 1])
        pred_dx = slope * s + intercept
        cand_dx, cand_peak = slice_peaks[s]
        sh = max(1, y1 - y0)
        if abs(cand_dx - pred_dx) > 14 or cand_peak < max(4, int(0.10 * sh)):
            continue
        local_dx = cand_dx
        sx = int(np.clip(x_start + local_dx, 0, w - 1))
        x0 = max(0, sx - 6)
        x1 = min(w, sx + 7)
        # Only erase crease pixels (avoid touching solid black pen letters sitting close to gutter)
        is_top_book_notch = (s == 0)
        lum_floor = 60.0 if is_top_book_notch else 125.0
        erase_band = (
            (gray[y0:y1, x0:x1] >= lum_floor)
            & (chroma[y0:y1, x0:x1] < 18.0)
            & (horiz_cross[y0:y1, x0:x1] == 0)
        )
        out_bgr[y0:y1, x0:x1][erase_band] = (255, 255, 255)


def _suppress_ruled_lines_with_meta(normalized_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Remove faint low-chroma notebook ruled/grid lines & center spine while keeping faint pencil, underlines & thin wires."""
    h, w = normalized_bgr.shape[:2]
    gray = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)
    gf = gray.astype(np.float32)
    lab = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

    r15_prot = cv2.GaussianBlur(gf, (0, 0), 1.5) - gf
    lf2_p = np.hstack([gf[:, :2], gf[:, :-2]])
    rt2_p = np.hstack([gf[:, 2:], gf[:, -2:]])
    lf3_p = np.hstack([gf[:, :3], gf[:, :-3]])
    rt3_p = np.hstack([gf[:, 3:], gf[:, -3:]])
    h_curv_p = np.maximum(0.5 * (lf2_p + rt2_p) - gf, 0.5 * (lf3_p + rt3_p) - gf)
    dark_ink = (
        (gf <= 200.0)
        | ((gf <= 220.0) & ((r15_prot >= 7.0) | (h_curv_p >= 7.5)))
        | (chroma >= 12.0)
    ).astype(np.uint8) * 255
    prot_dark = cv2.dilate(dark_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)

    # Stage 1: Curved-safe 1D matched filter to detect true notebook ruled/grid lines
    bx = cv2.blur(gf, (17, 1))
    ab3 = np.vstack([bx[:3, :], bx[:-3, :]])
    bl3 = np.vstack([bx[3:, :], bx[-3:, :]])
    ab5 = np.vstack([bx[:5, :], bx[:-5, :]])
    bl5 = np.vstack([bx[5:, :], bx[-5:, :]])
    ridge_y = np.maximum(0.5 * (ab3 + bl3) - bx, 0.5 * (ab5 + bl5) - bx)
    flank_white_y = np.minimum(ab5, bl5) >= 242.0

    cand_h = (
        (ridge_y >= 2.3)
        & flank_white_y
        & (gf > 189.0)
        & (gf < 249.0)
        & (chroma < 16.0)
        & (prot_dark == 0)
    ).astype(np.uint8) * 255
    bh_det = cv2.morphologyEx(cand_h, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1)))
    th_det = cv2.dilate(bh_det, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)
    hl_seg = cv2.morphologyEx(
        th_det, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(60, w // 20), 1))
    )

    hl_band = cv2.dilate(hl_seg, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)), iterations=1)
    row_cov = np.sum(hl_band > 0, axis=1) / float(w)
    min_row_cov = 0.28 if w > h * 1.05 else 0.52
    active_rows = np.where(row_cov >= min_row_cov)[0]
    peaks: list[int] = []
    for r in active_rows:
        if not peaks or int(r) - peaks[-1] > 14:
            peaks.append(int(r))
    has_full_line = bool(row_cov.size > 0 and float(np.max(row_cov)) >= 0.65)
    has_h_lines = bool(len(peaks) >= 5 or has_full_line)

    by = cv2.blur(gf, (1, 17))
    lf3 = np.hstack([by[:, :3], by[:, :-3]])
    rt3 = np.hstack([by[:, 3:], by[:, -3:]])
    lf5 = np.hstack([by[:, :5], by[:, :-5]])
    rt5 = np.hstack([by[:, 5:], by[:, -5:]])
    ridge_x = np.maximum(0.5 * (lf3 + rt3) - by, 0.5 * (lf5 + rt5) - by)
    flank_white_x = np.minimum(lf5, rt5) >= 242.0

    cand_v = (
        (ridge_x >= 2.3)
        & flank_white_x
        & (gf > 189.0)
        & (gf < 249.0)
        & (chroma < 16.0)
        & (prot_dark == 0)
    ).astype(np.uint8) * 255
    bv_det = cv2.morphologyEx(cand_v, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25)))
    tv_det = cv2.dilate(bv_det, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=1)
    vl_seg = cv2.morphologyEx(
        tv_det, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(60, h // 20)))
    )
    vl_band = cv2.dilate(vl_seg, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)), iterations=1)
    col_cov = np.sum(vl_band > 0, axis=0) / float(h)
    has_v_lines = bool(col_cov.size > 0 and float(np.max(col_cov)) >= 0.50)

    has_ruled_lines = has_h_lines or has_v_lines
    out = normalized_bgr.copy()

    if has_ruled_lines:
        non_ruled_cores = (r15_prot >= 6.0) & (hl_band == 0) & (vl_band == 0)
        has_dark_pen = bool(
            int(np.sum(non_ruled_cores)) >= 40
            and float(np.mean((gf[non_ruled_cores] < 160.0) | (chroma[non_ruled_cores] >= 16.0))) >= 0.18
        )

        if has_dark_pen:
            # Curved-safe cleaner + gutter-stub extension, while sparing vertical/curved kanji crossings
            faint = ((gray > 200) & (gray < 252) & (chroma < 14.5) & (prot_dark == 0)).astype(np.uint8) * 255
            bh_full = cv2.morphologyEx(faint, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 1)))
            th_full = cv2.dilate(bh_full, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)
            hl = cv2.morphologyEx(
                th_full, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(42, w // 25), 1))
            )
            hl = cv2.dilate(hl, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)

            if has_h_lines:
                hl_zone = cv2.dilate(
                    hl_band,
                    cv2.getStructuringElement(cv2.MORPH_RECT, (max(161, int(w * 0.18) | 1), 11)),
                    iterations=1,
                )
                stub_cand = np.where((hl_zone > 0) & (th_full > 0), np.uint8(255), np.uint8(0))
                hl_stub = cv2.morphologyEx(
                    stub_cand,
                    cv2.MORPH_OPEN,
                    cv2.getStructuringElement(cv2.MORPH_RECT, (max(19, w // 55), 1)),
                )
                hl_stub = cv2.dilate(hl_stub, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)
                hl = cv2.bitwise_or(hl, hl_stub)

            bv_full = cv2.morphologyEx(faint, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 17)))
            tv_full = cv2.dilate(bv_full, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=1)
            vl = cv2.morphologyEx(
                tv_full, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(42, h // 25)))
            )
            vl = cv2.dilate(vl, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=1)

            up3 = np.vstack([gf[:3, :], gf[:-3, :]])
            dn3 = np.vstack([gf[3:, :], gf[-3:, :]])
            up4 = np.vstack([gf[:4, :], gf[:-4, :]])
            dn4 = np.vstack([gf[4:, :], gf[-4:, :]])
            has_dark_vert_nb = (np.minimum(up3, up4) < 210.0) | (np.minimum(dn3, dn4) < 210.0)
            h_curv2 = 0.5 * (lf2_p + rt2_p) - gf
            keep_cross = (gf <= 218.0) & ((h_curv2 >= 6.8) | has_dark_vert_nb)
            erase = ((hl > 0) | (vl > 0)) & (prot_dark == 0) & (~keep_cross)
        else:
            # Pure faint-pencil lined notebook: ridge-selective line removal with crossing protection
            cand_soft = (
                (ridge_y >= 1.4)
                & flank_white_y
                & (gf > 189.0)
                & (gf < 251.5)
                & (chroma < 16.0)
                & (prot_dark == 0)
            ).astype(np.uint8) * 255
            bh2 = cv2.morphologyEx(cand_soft, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 1)))
            th2 = cv2.dilate(bh2, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)
            hl_soft = cv2.morphologyEx(
                th2, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(48, w // 24), 1))
            )
            hl = cv2.dilate(
                cv2.bitwise_or(hl_seg, hl_soft),
                cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)),
                iterations=1,
            )
            vl = (
                cv2.dilate(vl_seg, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)), iterations=1)
                if has_v_lines
                else np.zeros((h, w), dtype=np.uint8)
            )

            lf2 = np.hstack([gf[:, :2], gf[:, :-2]])
            rt2 = np.hstack([gf[:, 2:], gf[:, -2:]])
            horiz_curv = 0.5 * (lf2 + rt2) - gf
            cross_ink = ((gf <= 187.0) | (chroma >= 14.0) | (horiz_curv >= 5.5)).astype(np.uint8) * 255
            prot_cross = cv2.dilate(cross_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
            erase = ((hl > 0) | (vl > 0)) & (prot_cross == 0)

        out[erase] = (255, 255, 255)

    _remove_center_binding_spine(out, gray, chroma)
    return out, has_ruled_lines


def suppress_ruled_lines(normalized_bgr: np.ndarray) -> np.ndarray:
    """Remove faint low-chroma notebook ruled/grid lines & center spine while keeping 100% of dark/colored ink."""
    out, _ = _suppress_ruled_lines_with_meta(normalized_bgr)
    return out


def _choose_supersample_scale(w: int, h: int, quality_mode: QualityMode) -> int:
    if quality_mode in ("high", "pencil"):
        if min(w, h) <= 1250 and max(w, h) <= 1750:
            return 4
        if max(w, h) <= 2200:
            return 3
        if max(w, h) <= 3200:
            return 2
        return 1
    return 2 if max(w, h) <= 2400 else 1


def _hysteresis_reconstruct(strong_bool: np.ndarray, weak_bool: np.ndarray) -> np.ndarray:
    """Keep weak components connected to at least one strong seed pixel."""
    if not np.any(strong_bool):
        return np.zeros(strong_bool.shape, dtype=np.uint8)
    comb = np.where(strong_bool | weak_bool, np.uint8(255), np.uint8(0))
    num_labels, labels = cv2.connectedComponents(comb, connectivity=8)
    if num_labels <= 1:
        return np.where(strong_bool, np.uint8(255), np.uint8(0))
    valid = np.unique(labels[strong_bool])
    keep = np.zeros(num_labels, dtype=bool)
    keep[valid] = True
    keep[0] = False
    return np.where(keep[labels], np.uint8(255), np.uint8(0))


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
    """Size-adaptive contour smoothing: delicate (3,3) on characters, silky Nyquist on big shapes."""
    if hi_scale < 2 or not np.any(mask):
        return mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    size_thresh = 32 * hi_scale
    areas = stats[:, cv2.CC_STAT_AREA]
    bws = stats[:, cv2.CC_STAT_WIDTH]
    bhs = stats[:, cv2.CC_STAT_HEIGHT]

    is_large = np.zeros(num_labels, dtype=bool)
    is_large[1:] = np.maximum(bws[1:], bhs[1:]) > size_thresh
    is_fine = np.zeros(num_labels, dtype=bool)
    is_fine[1:] = ~is_large[1:]

    fine_mask = np.where(is_fine[labels], np.uint8(255), np.uint8(0))
    large_mask = np.where(is_large[labels], np.uint8(255), np.uint8(0))

    # 1. Delicate smoothing on fine characters/subscripts (zero hole filling!)
    if np.any(fine_mask):
        fine_blur = cv2.GaussianBlur(fine_mask, (3, 3), 0.60)
        fine_smoothed = np.where(fine_blur >= 128, np.uint8(255), np.uint8(0))
        check_limit = 12 * hi_scale * hi_scale
        restore_ids: list[int] = []
        for cid in range(1, num_labels):
            if not is_fine[cid] or int(areas[cid]) > check_limit:
                continue
            x0 = int(stats[cid, cv2.CC_STAT_LEFT])
            y0 = int(stats[cid, cv2.CC_STAT_TOP])
            x1 = x0 + int(bws[cid])
            y1 = y0 + int(bhs[cid])
            comp_m = labels[y0:y1, x0:x1] == cid
            if not np.any(fine_smoothed[y0:y1, x0:x1][comp_m]):
                restore_ids.append(cid)
        if restore_ids:
            fine_smoothed = np.where(np.isin(labels, restore_ids), np.uint8(255), fine_smoothed)
    else:
        fine_smoothed = fine_mask

    # 2. Silky Nyquist anti-staircasing on large circles, arrows & diagrams
    if np.any(large_mask):
        k = 2 * hi_scale + 1
        sigma = 0.48 * hi_scale
        large_blur = cv2.GaussianBlur(large_mask, (k, k), sigma)
        large_smoothed = np.where(large_blur >= 128, np.uint8(255), np.uint8(0))
        core_guard = cv2.erode(large_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        large_smoothed = cv2.bitwise_or(large_smoothed, core_guard)
    else:
        large_smoothed = large_mask

    return cv2.bitwise_or(fine_smoothed, large_smoothed)


def _remove_border_desk_artifacts(mask: np.ndarray, hi_scale: int) -> np.ndarray:
    """Discard outer-edge desk slabs, segmented book-edge arches, gutter spine lines, and edge-clipped stray slivers."""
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
    is_landscape = w > int(h * 1.05)

    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        x1 = x0 + bw
        y1 = y0 + bh
        cx, cy = float(centroids[cid][0]), float(centroids[cid][1])

        # Open-book curved outer page-edge arches & segmented bottom shadows inside outer margins
        if y0 >= int(0.905 * h) and bw >= int(0.35 * w) and bh <= int(0.095 * h):
            out[labels == cid] = 0
            if bw >= int(0.50 * w):
                out[y1:, x0:x1] = 0
            continue
        if y0 >= int(0.922 * h) and (
            (bw >= int(0.11 * w) and bh <= int(0.08 * h))
            or (bw >= int(0.035 * w) and bw >= 2.2 * bh and bh <= int(0.055 * h))
            or (y0 >= int(0.938 * h) and bh <= int(0.035 * h) and area < 600 * hi_scale * hi_scale)
            or (y0 >= int(0.945 * h) and bw >= 1.4 * bh and (bw >= int(0.025 * w) or area >= 140 * hi_scale * hi_scale))
        ):
            out[labels == cid] = 0
            if bw >= int(0.18 * w):
                out[y1:, x0:x1] = 0
            continue
        # Curved outer-bottom printed ruled line arch & segmented bottom footer rule
        if y0 >= int(0.885 * h) and (
            (bw >= int(0.10 * w) and bh <= int(0.032 * h) and (area / max(1, bw)) <= 4.0 * hi_scale)
            or (y0 >= int(0.895 * h) and bw >= int(0.022 * w) and bw >= 5.5 * bh and bh <= 5 * hi_scale)
        ):
            out[labels == cid] = 0
            continue
        if y1 <= int(0.08 * h) and bw >= int(0.35 * w) and bh <= int(0.085 * h):
            out[labels == cid] = 0
            if bw >= int(0.50 * w):
                out[:y0, x0:x1] = 0
            continue
        if y1 <= int(0.068 * h) and (
            (bw >= int(0.11 * w) and bh <= int(0.068 * h))
            or (bw >= int(0.04 * w) and bw >= 2.5 * bh)
        ):
            out[labels == cid] = 0
            continue
        if (x1 <= int(0.06 * w) or x0 >= int(0.94 * w)) and bh >= int(0.35 * h) and bw <= int(0.07 * w):
            out[labels == cid] = 0
            continue

        # Tall vertical center-binding crease / top spine shadow inside open two-page spread gutter
        # Never touch compact short character glyphs (height < 0.12*h) adjacent to the gutter!
        if is_landscape and (
            (0.465 * w <= cx <= 0.535 * w and bh >= int(0.11 * h) and bw <= int(0.022 * w) and bh >= 6.5 * bw)
            or (x0 >= int(0.435 * w) and x1 <= int(0.545 * w) and bh >= int(0.12 * h) and bw <= int(0.06 * w) and (area / max(1, bh)) <= 20.0 * hi_scale)
        ):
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


def _enhance_chromatic_bgr(bgr_color: np.ndarray | tuple[int, int, int]) -> tuple[int, int, int]:
    """Boost washed-out paper-diluted chromatic pen hues (e.g. pale orange #f7d18f) to vivid legible ink."""
    b, g, r = int(bgr_color[0]), int(bgr_color[1]), int(bgr_color[2])
    rf, gf_c, bf = r / 255.0, g / 255.0, b / 255.0
    mx = max(rf, gf_c, bf)
    mn = min(rf, gf_c, bf)
    df = mx - mn
    if df < 1e-5 or mx < 1e-5:
        return (b, g, r)

    s = df / mx
    v = mx
    if s < 0.14:
        return (b, g, r)

    if mx == rf:
        h_deg = (60.0 * ((gf_c - bf) / df)) % 360.0
    elif mx == gf_c:
        h_deg = 60.0 * ((bf - rf) / df + 2.0)
    else:
        h_deg = 60.0 * ((rf - gf_c) / df + 4.0)

    s_new = max(s, min(0.88, 0.50 + s * 0.62))
    v_new = min(v, 0.85)
    # Shift paper-washed warm pale orange/cream slightly deeper amber-orange for legibility on white paper
    if 24.0 <= h_deg <= 66.0 and v > 0.82:
        h_deg = float(np.clip(h_deg - 7.0, 24.0, 46.0))
        v_new = min(v_new, 0.84)

    c_val = v_new * s_new
    x_val = c_val * (1.0 - abs(((h_deg / 60.0) % 2.0) - 1.0))
    m_val = v_new - c_val
    if h_deg < 60.0:
        rp, gp, bp = c_val, x_val, 0.0
    elif h_deg < 120.0:
        rp, gp, bp = x_val, c_val, 0.0
    elif h_deg < 180.0:
        rp, gp, bp = 0.0, c_val, x_val
    elif h_deg < 240.0:
        rp, gp, bp = 0.0, x_val, c_val
    elif h_deg < 300.0:
        rp, gp, bp = x_val, 0.0, c_val
    else:
        rp, gp, bp = c_val, 0.0, x_val

    return (
        int(np.clip(round((bp + m_val) * 255.0), 0, 255)),
        int(np.clip(round((gp + m_val) * 255.0), 0, 255)),
        int(np.clip(round((rp + m_val) * 255.0), 0, 255)),
    )


def _cluster_hue_and_build_hi_layers(
    normalized_bgr: np.ndarray,
    ink_mask_1x: np.ndarray,
    hi_mask: np.ndarray,
    up_gray: np.ndarray,
    da_1x: np.ndarray,
    db_1x: np.ndarray,
    chroma_1x: np.ndarray,
    da_hi: np.ndarray,
    db_hi: np.ndarray,
    chroma_hi: np.ndarray,
    hi_scale: int,
    options: PreprocessOptions,
) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]], list[str], np.ndarray]:
    """Group ink by pen hue angle and build independently smoothed supersampled layers."""
    h, w = ink_mask_1x.shape
    hi_h, hi_w = hi_mask.shape
    ys, xs = np.where(ink_mask_1x > 0)
    if len(ys) == 0 or not np.any(hi_mask):
        return [], [], [], np.full_like(normalized_bgr, 255)

    # Monochrome or Auto-Monochrome Guard (sensitive enough to preserve small orange/red labels!)
    ink_chroma = chroma_1x[ys, xs]
    chroma_cnt = int(np.sum(ink_chroma >= 14.5))
    chroma_frac = float(chroma_cnt) / float(len(ys))
    if options.color_mode == "monochrome" or (chroma_frac < 0.0035 and chroma_cnt < 75):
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
            if float(np.mean(rep_bgr)) < 242.0:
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

    # Hue-Angle Pen Clustering on core chromatic pixels (luminance-aware so dark black ink never splits into false navy)
    n_pixels = len(ys)
    ink_lum = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)[ys, xs].astype(np.float32)
    min_ch_col = np.where(ink_lum < 95.0, 24.0, np.where(ink_lum < 140.0, 18.0, 15.0))
    neutral_sel_1x = ink_chroma < (min_ch_col - 1.5)
    n_neutral = int(np.sum(neutral_sel_1x))
    has_neutral = n_neutral >= max(10, int(n_pixels * 0.005))

    max_total = int(np.clip(options.max_colors, 2, 8))
    k_chroma_max = max(1, max_total - (1 if has_neutral else 0))

    core_sel_1x = ink_chroma >= min_ch_col
    if int(np.sum(core_sel_1x)) < 12:
        core_sel_1x = ink_chroma >= np.where(ink_lum < 105.0, 21.0, 11.5)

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
            dots = unit_ab @ centers.T
            labels = np.argmax(dots, axis=1)
            active = [cid for cid in range(k_target) if np.any(labels == cid)]

        for cid in active:
            m = labels == cid
            mean_v = np.mean(unit_ab[m], axis=0)
            nrm = float(np.linalg.norm(mean_v))
            if nrm > 1e-6:
                centers[cid] = mean_v / nrm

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

        min_cluster_px = max(12, int(len(unit_ab) * 0.004))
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
            rep_bgr_raw = np.clip(
                np.median(core_bgr if len(core_bgr) > 0 else cluster_bgr, axis=0), 0, 255
            ).astype(np.uint8)
            raw_lum = 0.114 * float(rep_bgr_raw[0]) + 0.587 * float(rep_bgr_raw[1]) + 0.299 * float(rep_bgr_raw[2])
            if has_neutral and raw_lum < 75.0 and int(np.max(rep_bgr_raw)) < 112 and ch_cut < 28.0:
                continue
            rep_bgr = _enhance_chromatic_bgr(rep_bgr_raw)
            surviving_units.append(centers[cid].astype(np.float32))
            surviving_hex.append(_bgr_to_hex(rep_bgr))

    neut_hex = "#111827"
    if has_neutral:
        neut_bgr = normalized_bgr[ys[neutral_sel_1x], xs[neutral_sel_1x]].astype(np.float32)
        neut_gray = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)[ys[neutral_sel_1x], xs[neutral_sel_1x]]
        g_cut = float(np.percentile(neut_gray, 45))
        core_n = neut_bgr[neut_gray <= g_cut]
        rep_n = np.clip(np.median(core_n if len(core_n) > 0 else neut_bgr, axis=0), 0, 255).astype(
            np.uint8
        )
        if float(np.mean(rep_n)) >= 235.0:
            neut_hex = _bgr_to_hex(rep_n)

    hi_layers_meta: list[tuple[float, int, str, np.ndarray]] = []
    enhanced = np.full_like(normalized_bgr, 255)

    hi_active = hi_mask > 0
    if not surviving_units:
        is_chroma_hi = np.zeros_like(hi_active)
    else:
        is_chroma_hi = ((up_gray >= 145.0) & (chroma_hi >= 12.5)) | ((up_gray >= 105.0) & (chroma_hi >= 18.0)) | (chroma_hi >= 24.0)
    if surviving_units and np.any(hi_active):
        nl_c, lbl_c, stats_c, _ = cv2.connectedComponentsWithStats(hi_mask, connectivity=8)
        if nl_c > 1:
            areas_c = np.maximum(stats_c[:, cv2.CC_STAT_AREA], 1)
            chr_counts = np.bincount(lbl_c[hi_active & is_chroma_hi], minlength=nl_c)
            promote = np.zeros(nl_c, dtype=bool)
            promote[1:] = (chr_counts[1:] / areas_c[1:]) >= 0.28
            is_chroma_hi = is_chroma_hi | promote[lbl_c]

    if has_neutral:
        neut_hi_raw = np.where(hi_active & (~is_chroma_hi), np.uint8(255), np.uint8(0))
        neut_hi = _smooth_hi_contours_preserve_dots(neut_hi_raw, hi_scale)
        cnt_n = int(np.sum(neut_hi > 0))
        if cnt_n > 0:
            hi_layers_meta.append((0.0, -cnt_n, neut_hex, neut_hi))

    if surviving_units:
        chroma_hi_sel = (hi_active & is_chroma_hi) if has_neutral else hi_active
        hy, hx = np.where(chroma_hi_sel)
        if len(hy) > 0:
            u_mat = np.array(surviving_units, dtype=np.float32)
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
    has_ruled_lines: bool = False,
) -> PreprocessResult:
    """Extract razor-sharp ink via adaptive contrast, PSF restoration, and valley-preserving ridge hysteresis."""
    h, w = normalized_bgr.shape[:2]
    hi_scale = _choose_supersample_scale(w, h, options.quality_mode)
    hi_w, hi_h = w * hi_scale, h * hi_scale

    gray_1x = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)
    gf = gray_1x.astype(np.float32)
    r15_1x = cv2.GaussianBlur(gf, (0, 0), 1.5) - gf
    valid_paper = bg_gray >= 100.0
    smooth_bright = (gf > 235.0) & (np.abs(r15_1x) < 3.0) & valid_paper
    if int(np.sum(smooth_bright)) > 200:
        paper_std = float(np.clip(np.std(gf[smooth_bright]), 1.2, 8.0))
        paper_med = float(np.median(gf[smooth_bright]))
    else:
        paper_std = 2.8
        paper_med = 253.0

    # Ridge-core global contrast calibration: lifts faint pencil / low-contrast scans safely
    core_mask_1x = (
        (r15_1x >= max(5.5, 2.1 * paper_std))
        & (gf < paper_med - max(9.0, 3.5 * paper_std))
        & valid_paper
    )
    if int(np.sum(core_mask_1x)) >= 80:
        core_vals = gf[core_mask_1x]
        dark_core_frac = float(np.mean(core_vals < 145.0))
        p10_core = float(np.percentile(core_vals, 10))
        ink_depth_p90 = max(25.0, paper_med - p10_core)
        contrast_gain = float(np.clip(140.0 / ink_depth_p90, 1.0, 1.70))
    else:
        dark_core_frac = 0.0
        contrast_gain = 1.0

    if contrast_gain > 1.03:
        dead = 2.2 * paper_std
        depth = np.maximum(0.0, paper_med - gf)
        boosted_depth = np.where(depth > dead, dead + (depth - dead) * contrast_gain, depth)
        gf_work = np.clip(paper_med - boosted_depth, 0.0, 255.0)
    else:
        gf_work = gf

    lab_1x = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    da_1x = lab_1x[:, :, 1] - 128.0
    db_1x = lab_1x[:, :, 2] - 128.0
    chroma_1x = np.hypot(da_1x, db_1x)
    chroma_1x[bg_gray < 80.0] = 0.0
    da_1x[bg_gray < 80.0] = 0.0
    db_1x[bg_gray < 80.0] = 0.0

    if hi_scale > 1:
        up_raw = cv2.resize(gf, (hi_w, hi_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        up_gray = cv2.resize(gf_work, (hi_w, hi_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        da_hi = cv2.resize(da_1x, (hi_w, hi_h), interpolation=cv2.INTER_CUBIC)
        db_hi = cv2.resize(db_1x, (hi_w, hi_h), interpolation=cv2.INTER_CUBIC)
        chroma_hi = np.hypot(da_hi, db_hi)
        valid_bg_hi = cv2.resize(bg_gray, (hi_w, hi_h), interpolation=cv2.INTER_LINEAR) >= 95.0
    else:
        up_raw = gf.astype(np.float32)
        up_gray = gf_work.astype(np.float32)
        da_hi = da_1x
        db_hi = db_1x
        chroma_hi = chroma_1x
        valid_bg_hi = bg_gray >= 95.0

    # Universal sub-pixel PSF valley deconvolution separates narrow counters & crisps thin strokes
    low_res_boost = float(np.clip((1550.0 - float(min(w, h))) / 550.0, 0.0, 1.0))
    if hi_scale >= 2:
        psf_blur = cv2.GaussianBlur(up_gray, (0, 0), 0.62 * hi_scale)
        detail = up_gray - psf_blur
        dead_psf = 1.1 * paper_std
        valley_gain = 0.72 + 0.35 * low_res_boost
        ridge_gain = 0.38 + 0.30 * low_res_boost
        pos_valley = np.where(detail > dead_psf, (detail - dead_psf) * valley_gain, 0.0)
        in_real_stroke = (detail < -dead_psf) & (up_raw < (paper_med - max(12.0, 4.4 * paper_std)))
        neg_stroke = np.where(in_real_stroke, (detail + dead_psf) * ridge_gain, 0.0)
        work_gray = np.clip(up_gray + pos_valley + neg_stroke, 0.0, 255.0).astype(np.float32)
    else:
        work_gray = up_gray

    sens = float(np.clip(options.sensitivity, 0, 100))
    adj = int(np.clip(options.thickness_adjust, -3, 3))

    # 1. Multi-Scale Valley-Preserving Ridge + Sharp Faint-Pencil Hysteresis
    t_seed = float(np.clip(160.0 + sens * 0.76 + adj * 8.0, 125.0, 228.0))
    t_weak = min(236.0, t_seed + 19.0)
    solid_core_t = float(np.clip(92.0 + sens * 0.46 + adj * 8.0, 65.0, 150.0))
    outer_halo_floor = -2.2 - adj * 0.6
    delta_strong = max(4.5, 16.5 - sens * 0.12 - adj * 1.5)
    delta_weak = max(2.4, delta_strong * 0.56)

    if options.quality_mode == "pencil":
        t_seed = min(232.0, t_seed + 14.0)
        t_weak = min(242.0, t_seed + 18.0)
        delta_strong *= 0.72
        delta_weak *= 0.72

    g_ultra = cv2.GaussianBlur(up_raw, (0, 0), 0.52 * hi_scale) - up_raw
    g_fine = cv2.GaussianBlur(work_gray, (0, 0), 0.88 * hi_scale) - work_gray
    g_med = cv2.GaussianBlur(work_gray, (0, 0), 1.50 * hi_scale) - work_gray
    g_wide = cv2.GaussianBlur(work_gray, (0, 0), 3.10 * hi_scale) - work_gray

    # 4-axis 1-native-px valley/saddle guard keeps counters & inter-stroke gaps wide open
    d = hi_scale
    pad_raw = np.pad(up_raw, d, mode="edge")
    ur_l = pad_raw[d : d + hi_h, :hi_w]
    ur_r = pad_raw[d : d + hi_h, 2 * d : 2 * d + hi_w]
    ur_u = pad_raw[:hi_h, d : d + hi_w]
    ur_d = pad_raw[2 * d : 2 * d + hi_h, d : d + hi_w]
    ur_ul = pad_raw[:hi_h, :hi_w]
    ur_dr = pad_raw[2 * d : 2 * d + hi_h, 2 * d : 2 * d + hi_w]
    ur_ur = pad_raw[:hi_h, 2 * d : 2 * d + hi_w]
    ur_dl = pad_raw[2 * d : 2 * d + hi_h, :hi_w]
    v_saddle = np.maximum(
        np.maximum(np.minimum(up_raw - ur_l, up_raw - ur_r), np.minimum(up_raw - ur_u, up_raw - ur_d)),
        np.maximum(np.minimum(up_raw - ur_ul, up_raw - ur_dr), np.minimum(up_raw - ur_ur, up_raw - ur_dl)),
    )
    is_valley_gap = (g_ultra < 1.0) & (
        ((v_saddle >= 5.0) & (up_raw > 85.0)) | ((v_saddle >= 2.4) & (g_ultra < -0.5) & (up_raw > 110.0))
    )
    in_stroke_edge = (~is_valley_gap) & (
        (up_raw < solid_core_t) | (g_ultra >= outer_halo_floor) | ((v_saddle <= 0.0) & (up_raw < t_seed - 12.0))
    )

    is_dark_pen_lined = has_ruled_lines and (dark_core_frac >= 0.20) and (options.quality_mode != "pencil")
    g_diff = np.maximum(g_med, 1.15 * g_fine) if is_dark_pen_lined else np.maximum(g_med, 1.24 * g_fine)

    strong_dark = in_stroke_edge & (((g_diff >= delta_strong) & (work_gray < t_seed)) | (work_gray < solid_core_t))
    weak_dark = in_stroke_edge & (g_diff >= delta_weak) & (work_gray < t_weak)

    hk = (5 if is_dark_pen_lined else 7) * hi_scale + 1
    near_dark_halo = (
        cv2.dilate(
            ((up_raw < 176.0).astype(np.uint8) * 255),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hk, hk)),
        )
        > 0
    )
    raw_faint_ceil = min(229.0, paper_med - max(14.5, 5.0 * paper_std))
    eff_std = paper_std * (1.0 + 0.45 * (contrast_gain - 1.0))
    sens_scale = float(np.clip(1.18 - (sens / 100.0) * 0.36, 0.78, 1.25))
    f_fine_min = max(4.8, 2.05 * eff_std) * sens_scale
    f_med_min = max(8.0, 2.90 * eff_std) * sens_scale
    wide_pos = np.maximum(g_wide, 1.0)

    if is_dark_pen_lined:
        not_gutter = np.ones((hi_h, hi_w), dtype=bool)
        if w > h * 1.05:
            not_gutter[:, int(0.465 * hi_w) : int(0.535 * hi_w)] = False
        strong_faint_lined = (
            (~is_valley_gap)
            & not_gutter
            & (~near_dark_halo)
            & (g_ultra >= 0.6)
            & (g_fine >= max(5.6, f_fine_min * 1.15))
            & (g_med >= max(8.8, f_med_min * 1.0))
            & (g_fine >= 0.50 * wide_pos)
            & (up_raw < min(221.0, raw_faint_ceil))
            & valid_bg_hi
        )
        sharp_wire_weak = (
            (~is_valley_gap)
            & not_gutter
            & (g_ultra >= outer_halo_floor)
            & (g_fine >= delta_weak * 1.02)
            & (g_fine >= 0.45 * wide_pos)
            & (work_gray < min(228.0, t_weak + 8.0))
            & valid_bg_hi
        )
        strong_dark = strong_dark | strong_faint_lined
        weak_dark = weak_dark | sharp_wire_weak
    else:
        strong_faint = (
            (~is_valley_gap)
            & (g_ultra >= 0.1)
            & (g_fine >= f_fine_min)
            & (g_med >= f_med_min)
            & (g_fine >= 0.40 * wide_pos)
            & (up_raw < raw_faint_ceil)
            & (~near_dark_halo)
            & valid_bg_hi
        )
        weak_faint = (
            (~is_valley_gap)
            & (g_ultra >= outer_halo_floor)
            & (g_fine >= f_fine_min * 0.65)
            & (g_fine >= 0.35 * wide_pos)
            & (up_raw < min(236.0, raw_faint_ceil + 6.0))
            & valid_bg_hi
        )
        strong_dark = strong_dark | strong_faint
        weak_dark = weak_dark | weak_faint

    if options.quality_mode == "pencil":
        win = min(25, min(h, w) | 1)
        if win % 2 == 0:
            win = max(3, win - 1)
        sauv = threshold_sauvola(
            gf,
            window_size=win,
            k=max(0.06, 0.22 - 0.1 * (sens / 100.0)),
        )
        local_ridge_1x = cv2.GaussianBlur(gf, (0, 0), 2.5) - gf
        pencil_1x = (
            ((gf < sauv) & (local_ridge_1x >= 4.5) & ((255.0 - gf) >= 16.0) & (bg_gray >= 80.0)).astype(
                np.uint8
            )
            * 255
        )
        if hi_scale > 1:
            pencil_hi = cv2.resize(pencil_1x, (hi_w, hi_h), interpolation=cv2.INTER_LINEAR) >= 128
        else:
            pencil_hi = pencil_1x > 0
        strong_dark = strong_dark | pencil_hi

    hi_mask = _hysteresis_reconstruct(strong_dark, weak_dark)

    # Drop isolated faint JPEG mosquito specks (< 9 native px without a dark core)
    if np.any(hi_mask):
        nl, labels, stats, _ = cv2.connectedComponentsWithStats(hi_mask, connectivity=8)
        if nl > 1:
            areas = stats[:, cv2.CC_STAT_AREA]
            tiny_lim = 9 * hi_scale * hi_scale
            dark_core_labels = np.unique(labels[(hi_mask > 0) & (up_raw <= 172.0)])
            keep_cc = np.zeros(nl, dtype=bool)
            keep_cc[1:] = areas[1:] >= tiny_lim
            keep_cc[dark_core_labels] = True
            keep_cc[0] = False
            hi_mask = np.where(keep_cc[labels], np.uint8(255), np.uint8(0))

    # 2. Colored Ink Luma-Inflection-Guided Ridge Hysteresis (recovers faint orange/yellow while keeping tiny kanji counters open)
    if options.color_mode == "color":
        ch_mean = cv2.GaussianBlur(chroma_hi, (0, 0), 1.5 * hi_scale)
        ch_fine = chroma_hi - cv2.GaussianBlur(chroma_hi, (0, 0), 0.95 * hi_scale)
        ch_diff = chroma_hi - ch_mean
        ch_seed_min = max(8.5, 14.8 - sens * 0.08)
        ch_weak_min = max(6.2, ch_seed_min * 0.68)

        normal_col_zone = up_gray < 239.0
        pastel_col_zone = (up_gray >= 239.0) & (up_gray < 251.5)
        strong_col = (
            (~is_valley_gap)
            & valid_bg_hi
            & (
                (
                    normal_col_zone
                    & (g_ultra >= (-0.9 - adj * 0.4))
                    & (g_fine >= 1.3)
                    & (((ch_diff >= 1.6) & (chroma_hi >= ch_seed_min)) | ((chroma_hi >= 22.0) & (g_fine >= 2.3)))
                )
                | (
                    pastel_col_zone
                    & (ch_fine >= 2.4)
                    & (ch_diff >= 2.4)
                    & (chroma_hi >= max(14.0, ch_seed_min))
                )
            )
        )
        weak_col = (
            (~is_valley_gap)
            & valid_bg_hi
            & (
                (
                    normal_col_zone
                    & (g_ultra >= (-1.4 - adj * 0.4))
                    & (g_fine >= 0.45)
                    & (((ch_diff >= 0.8) & (chroma_hi >= ch_weak_min)) | ((chroma_hi >= 16.0) & (g_fine >= 0.9)))
                )
                | (
                    pastel_col_zone
                    & (ch_fine >= 1.2)
                    & (ch_diff >= 1.2)
                    & (chroma_hi >= max(10.5, ch_weak_min))
                )
            )
        )
        col_mask_hi = _hysteresis_reconstruct(strong_col, weak_col)
        hi_mask = cv2.bitwise_or(hi_mask, col_mask_hi)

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
        up_gray,
        da_1x,
        db_1x,
        chroma_1x,
        da_hi,
        db_hi,
        chroma_hi,
        hi_scale,
        options,
    )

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
    """Run full page detection/warp, shadow normalization, auto-deskew, line/spine clean, and extraction."""
    opts = options or PreprocessOptions()
    max_dim = _resolve_max_dimension(opts)
    has_crop = bool((opts.corners and len(opts.corners) == 4) or opts.auto_crop)
    load_max = max(max_dim, 3800) if has_crop else max_dim
    bgr = load_image_from_bytes(data, max_dimension=load_max)

    used_corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    if opts.corners and len(opts.corners) == 4:
        used_corners = opts.corners
        bgr = warp_page_quad(bgr, opts.corners)
    elif opts.auto_crop:
        detected_corners, detected = detect_page_corners(bgr)
        if detected:
            used_corners = detected_corners
            bgr = warp_page_quad(bgr, detected_corners)

    ch, cw = bgr.shape[:2]
    if max_dim > 0 and max(ch, cw) > max_dim:
        scale = max_dim / float(max(ch, cw))
        bgr = cv2.resize(
            bgr,
            (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
            interpolation=cv2.INTER_AREA,
        )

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

    has_ruled_lines = False
    if opts.remove_lines:
        normalized, has_ruled_lines = _suppress_ruled_lines_with_meta(normalized)

    return extract_supersampled_ink(
        bgr,
        normalized,
        bg_gray,
        opts,
        used_corners=used_corners,
        deskew_angle=deskew_angle,
        has_ruled_lines=has_ruled_lines,
    )
