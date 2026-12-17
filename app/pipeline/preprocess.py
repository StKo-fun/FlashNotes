"""OpenCV preprocessing pipeline for removing shadows, paper backgrounds, and ruled lines."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass(slots=True)
class PreprocessOptions:
    """Configuration options for note image preprocessing."""

    color_mode: Literal["color", "monochrome"] = "color"
    mono_color: str = "#1a1a2e"
    max_colors: int = 5
    sensitivity: int = 50  # 0..100 (higher captures fainter ink)
    shadow_strength: int = 65  # 0..100
    remove_lines: bool = False
    auto_crop: bool = False
    min_speckle: int = 6
    thickness_adjust: int = 0  # -3..+3
    max_dimension: int = 1800


@dataclass(slots=True)
class PreprocessResult:
    """Processed image buffers and extracted ink layers."""

    width: int
    height: int
    normalized_bgr: np.ndarray
    ink_mask: np.ndarray  # uint8 0/255
    cleaned_bgr: np.ndarray
    cleaned_rgba: np.ndarray
    color_layers: list[tuple[str, np.ndarray]]  # [(hex_color, uint8 0/255 mask), ...]


def _bgr_to_hex(bgr_color: np.ndarray | tuple[int, int, int]) -> str:
    b, g, r = (int(bgr_color[0]), int(bgr_color[1]), int(bgr_color[2]))
    return f"#{r:02x}{g:02x}{b:02x}"


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(c * 2 for c in cleaned)
    if len(cleaned) != 6:
        return (46, 26, 26)
    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
        return (b, g, r)
    except ValueError:
        return (46, 26, 26)


def load_image_from_bytes(data: bytes, max_dimension: int = 1800) -> np.ndarray:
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


def auto_crop_page(bgr: np.ndarray) -> np.ndarray:
    """Detect the dominant page quadrilateral and warp perspective if confident."""
    h, w = bgr.shape[:2]
    img_area = float(h * w)
    if img_area <= 0:
        return bgr

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return bgr

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < img_area * 0.35:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = approx.reshape(4, 2).astype(np.float32)
            ordered = _order_quad_points(pts)
            tl, tr, br, bl = ordered
            width_top = np.linalg.norm(tr - tl)
            width_bot = np.linalg.norm(br - bl)
            height_right = np.linalg.norm(br - tr)
            height_left = np.linalg.norm(bl - tl)

            max_w = int(round(max(width_top, width_bot)))
            max_h = int(round(max(height_right, height_left)))
            if max_w < 100 or max_h < 100:
                continue

            dst = np.array(
                [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
                dtype=np.float32,
            )
            matrix = cv2.getPerspectiveTransform(ordered, dst)
            return cv2.warpPerspective(bgr, matrix, (max_w, max_h), flags=cv2.INTER_LINEAR)

    return bgr


def remove_shadow_and_background(bgr: np.ndarray, shadow_strength: int = 65) -> np.ndarray:
    """Estimate smooth paper illumination at 1/4 scale and divide out shadows & paper tint."""
    strength = int(np.clip(shadow_strength, 0, 100))
    if strength == 0:
        return bgr.copy()

    h, w = bgr.shape[:2]
    small_w = max(16, w // 4)
    small_h = max(16, h // 4)
    small = cv2.resize(bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)

    # Map strength 1..100 to odd kernel size 7..35 at 1/4 scale
    k = int(round(7 + (strength / 100.0) * 28))
    k = max(5, min(k, min(small_w, small_h) | 1))
    if k % 2 == 0:
        k += 1

    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    median_k = max(5, (k // 2) | 1)
    blur_k = max(5, (k // 2) | 1)

    bg_channels: list[np.ndarray] = []
    for ch in cv2.split(small):
        # Morphological closing removes dark ink while preserving true sloped shadow illumination
        closed = cv2.morphologyEx(
            ch,
            cv2.MORPH_CLOSE,
            dilate_kernel,
            borderType=cv2.BORDER_REPLICATE,
        )
        smoothed = cv2.medianBlur(closed, median_k)
        smoothed = cv2.GaussianBlur(smoothed, (blur_k, blur_k), 0, borderType=cv2.BORDER_REPLICATE)
        bg_full = cv2.resize(smoothed, (w, h), interpolation=cv2.INTER_LINEAR)
        bg_channels.append(bg_full)

    bg = cv2.merge(bg_channels).astype(np.float32)
    normalized = np.clip((bgr.astype(np.float32) / np.maximum(bg, 1.0)) * 255.0, 0, 255)
    return normalized.astype(np.uint8)


def suppress_ruled_lines(normalized_bgr: np.ndarray) -> np.ndarray:
    """Remove faint horizontal/vertical notebook ruled or grid lines while keeping dark ink."""
    h, w = normalized_bgr.shape[:2]
    gray = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)

    # Faint-to-medium line candidates (exclude pure white paper and deep dark ink)
    faint_mask = ((gray > 105) & (gray < 246)).astype(np.uint8) * 255

    horiz_len = max(32, w // 12)
    vert_len = max(32, h // 12)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))

    horiz_lines = cv2.morphologyEx(faint_mask, cv2.MORPH_OPEN, horiz_kernel)
    vert_lines = cv2.morphologyEx(faint_mask, cv2.MORPH_OPEN, vert_kernel)
    line_mask = cv2.bitwise_or(horiz_lines, vert_lines)

    # Slightly expand line mask vertically/horizontally to clean anti-aliased line edges,
    # while protecting strong dark ink pixels so handwritten crossings stay intact.
    line_mask = cv2.dilate(line_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    strong_ink = gray <= 110
    erase_mask = (line_mask > 0) & (~strong_ink)

    out = normalized_bgr.copy()
    out[erase_mask] = (255, 255, 255)
    return out


def _filter_small_speckles(mask: np.ndarray, min_speckle: int) -> np.ndarray:
    """Remove connected components smaller than min_speckle pixels."""
    if min_speckle <= 1:
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.zeros(num_labels, dtype=bool)
    keep[1:] = areas[1:] >= min_speckle
    filtered = np.where(keep[labels], np.uint8(255), np.uint8(0))
    return filtered


def _apply_thickness_adjust(mask: np.ndarray, thickness_adjust: int) -> np.ndarray:
    """Dilate or erode binary ink mask based on thickness_adjust (-3..+3)."""
    adj = int(np.clip(thickness_adjust, -3, 3))
    if adj == 0:
        return mask
    k = 1 + 2 * abs(adj)  # 3, 5, or 7
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if adj > 0:
        return cv2.dilate(mask, kernel, iterations=1)
    return cv2.erode(mask, kernel, iterations=1)


def _cluster_ink_colors(
    normalized_bgr: np.ndarray,
    ink_mask: np.ndarray,
    options: PreprocessOptions,
) -> tuple[list[tuple[str, np.ndarray]], np.ndarray]:
    """Cluster ink pixels into clean color layers and build vibrancy-enhanced ink RGB."""
    ys, xs = np.where(ink_mask > 0)
    if len(ys) == 0:
        return [], np.full_like(normalized_bgr, 255)

    if options.color_mode == "monochrome":
        bgr_val = _hex_to_bgr(options.mono_color)
        hex_col = _bgr_to_hex(bgr_val)
        enhanced = np.full_like(normalized_bgr, 255)
        enhanced[ink_mask > 0] = bgr_val
        return [(hex_col, ink_mask.copy())], enhanced

    # Color mode: cluster ink pixels in CIE LAB space
    lab_img = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB)
    ink_bgr = normalized_bgr[ys, xs].astype(np.float32)
    ink_lab = lab_img[ys, xs].astype(np.float32)

    # Sample up to 35,000 pixels for fast k-means fitting, then assign all ink pixels
    n_pixels = len(ys)
    k_target = int(np.clip(options.max_colors, 2, 8))
    if n_pixels <= k_target:
        mean_bgr = np.mean(ink_bgr, axis=0)
        hex_col = _bgr_to_hex(mean_bgr)
        enhanced = np.full_like(normalized_bgr, 255)
        enhanced[ys, xs] = np.clip(mean_bgr, 0, 255).astype(np.uint8)
        return [(hex_col, ink_mask.copy())], enhanced

    if n_pixels > 35000:
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(n_pixels, size=35000, replace=False)
        sample_lab = ink_lab[sample_idx]
    else:
        sample_lab = ink_lab

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, _, centers_lab = cv2.kmeans(
        sample_lab,
        k_target,
        None,
        criteria,
        attempts=3,
        flags=cv2.KMEANS_PP_CENTERS,
    )

    # Assign all ink pixels to nearest LAB center
    dists = np.linalg.norm(ink_lab[:, None, :] - centers_lab[None, :, :], axis=2)
    labels = np.argmin(dists, axis=1)

    # Greedily merge clusters closer than LAB threshold 22 so black/gray ink stays unified
    active = list(range(k_target))
    merged = True
    while merged and len(active) > 1:
        merged = False
        best_pair: tuple[int, int] | None = None
        best_dist = 22.0
        for i_idx in range(len(active)):
            for j_idx in range(i_idx + 1, len(active)):
                ci, cj = active[i_idx], active[j_idx]
                d = float(np.linalg.norm(centers_lab[ci] - centers_lab[cj]))
                if d < best_dist:
                    best_dist = d
                    best_pair = (ci, cj)
        if best_pair is not None:
            ci, cj = best_pair
            mask_i = labels == ci
            mask_j = labels == cj
            cnt_i = int(np.sum(mask_i))
            cnt_j = int(np.sum(mask_j))
            if cnt_i + cnt_j > 0:
                centers_lab[ci] = (centers_lab[ci] * cnt_i + centers_lab[cj] * cnt_j) / float(
                    cnt_i + cnt_j
                )
            labels[mask_j] = ci
            active.remove(cj)
            merged = True

    # Discard tiny clusters (< 0.3% of ink pixels) by reassigning to nearest surviving cluster
    min_cluster_pixels = max(12, int(n_pixels * 0.003))
    counts = {cid: int(np.sum(labels == cid)) for cid in active}
    surviving = [cid for cid in active if counts[cid] >= min_cluster_pixels]
    if not surviving:
        surviving = [max(active, key=lambda c: counts[c])]

    if len(surviving) < len(active):
        surv_centers = np.array([centers_lab[c] for c in surviving], dtype=np.float32)
        dropped = set(active) - set(surviving)
        dropped_mask = np.isin(labels, list(dropped))
        if np.any(dropped_mask):
            re_dists = np.linalg.norm(
                ink_lab[dropped_mask][:, None, :] - surv_centers[None, :, :], axis=2
            )
            nearest_idx = np.argmin(re_dists, axis=1)
            labels[dropped_mask] = np.array([surviving[idx] for idx in nearest_idx])

    # Build representative color & binary mask for each surviving cluster
    h, w = ink_mask.shape
    layers_with_meta: list[tuple[float, int, str, np.ndarray]] = []
    enhanced = np.full_like(normalized_bgr, 255)

    for cid in surviving:
        px_sel = labels == cid
        cnt = int(np.sum(px_sel))
        if cnt == 0:
            continue

        # Take the deeper-colored 40th percentile in L to avoid anti-aliased edge washout
        cluster_bgr = ink_bgr[px_sel]
        cluster_l = ink_lab[px_sel, 0]
        l_cutoff = float(np.percentile(cluster_l, 45))
        core_bgr = cluster_bgr[cluster_l <= l_cutoff]
        rep_bgr = np.median(core_bgr if len(core_bgr) > 0 else cluster_bgr, axis=0)
        rep_bgr_u8 = np.clip(rep_bgr, 0, 255).astype(np.uint8)
        hex_col = _bgr_to_hex(rep_bgr_u8)

        layer_mask = np.zeros((h, w), dtype=np.uint8)
        layer_mask[ys[px_sel], xs[px_sel]] = 255
        enhanced[ys[px_sel], xs[px_sel]] = rep_bgr_u8

        mean_l = float(np.mean(cluster_l))
        layers_with_meta.append((mean_l, -cnt, hex_col, layer_mask))

    # Sort darkest/largest layers first
    layers_with_meta.sort(key=lambda item: (item[0], item[1]))
    color_layers = [(hex_col, mask) for _, _, hex_col, mask in layers_with_meta]
    return color_layers, enhanced


def extract_ink_mask_and_colors(
    normalized_bgr: np.ndarray,
    options: PreprocessOptions,
) -> PreprocessResult:
    """Extract clean ink mask, suppress noise, and separate into editable color layers."""
    h, w = normalized_bgr.shape[:2]
    lab = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch, a_ch, b_ch = cv2.split(lab)

    darkness = 255.0 - l_ch
    chroma = np.hypot(a_ch - 128.0, b_ch - 128.0)
    ink_signal = np.clip(darkness + 0.9 * chroma, 0, 255).astype(np.uint8)

    # Sensitivity 0..100 maps inversely to threshold 85..14 (50 -> ~49.5)
    sens = float(np.clip(options.sensitivity, 0, 100))
    cutoff = int(round(85.0 - (sens / 100.0) * 71.0))

    raw_mask = np.where(ink_signal >= cutoff, np.uint8(255), np.uint8(0))
    clean_mask = _filter_small_speckles(raw_mask, options.min_speckle)
    clean_mask = _apply_thickness_adjust(clean_mask, options.thickness_adjust)

    color_layers, cleaned_bgr = _cluster_ink_colors(normalized_bgr, clean_mask, options)

    # Build transparent RGBA buffer (alpha=255 where ink_mask > 0, alpha=0 elsewhere)
    cleaned_rgba = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGBA)
    cleaned_rgba[:, :, 3] = clean_mask

    return PreprocessResult(
        width=w,
        height=h,
        normalized_bgr=normalized_bgr,
        ink_mask=clean_mask,
        cleaned_bgr=cleaned_bgr,
        cleaned_rgba=cleaned_rgba,
        color_layers=color_layers,
    )


def preprocess_image(data: bytes, options: PreprocessOptions | None = None) -> PreprocessResult:
    """Run the full preprocessing pipeline on raw uploaded image bytes."""
    opts = options or PreprocessOptions()
    bgr = load_image_from_bytes(data, max_dimension=opts.max_dimension)
    if opts.auto_crop:
        bgr = auto_crop_page(bgr)
    normalized = remove_shadow_and_background(bgr, shadow_strength=opts.shadow_strength)
    if opts.remove_lines:
        normalized = suppress_ruled_lines(normalized)
    return extract_ink_mask_and_colors(normalized, opts)
