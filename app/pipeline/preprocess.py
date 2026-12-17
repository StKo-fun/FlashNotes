"""OpenCV + Sauvola preprocessing pipeline for shadow/background removal and crisp ink extraction."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.filters import threshold_sauvola

QualityMode = Literal["high", "balanced", "pencil"]

_QUALITY_MAX_DIM: dict[str, int] = {
    "high": 2200,
    "pencil": 2000,
    "balanced": 1600,
}


@dataclass(slots=True)
class PreprocessOptions:
    """Configuration options for note image preprocessing."""

    quality_mode: QualityMode = "high"
    color_mode: Literal["color", "monochrome"] = "color"
    mono_color: str = "#1a1a2e"
    max_colors: int = 5
    sensitivity: int = 50  # 0..100 (higher captures fainter ink)
    shadow_strength: int = 65  # 0..100
    remove_lines: bool = False
    auto_crop: bool = False
    min_speckle: int = 6
    thickness_adjust: int = 0  # -3..+3
    max_dimension: int = 0  # 0 = auto from quality_mode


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


def _resolve_max_dimension(options: PreprocessOptions) -> int:
    if options.max_dimension > 0:
        return options.max_dimension
    return _QUALITY_MAX_DIM.get(options.quality_mode, 2200)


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


def load_image_from_bytes(data: bytes, max_dimension: int = 2200) -> np.ndarray:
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
    """Multi-scale illumination estimation at 1/4 scale with white-point normalization."""
    strength = int(np.clip(shadow_strength, 0, 100))
    if strength == 0:
        return bgr.copy()

    h, w = bgr.shape[:2]
    small_w = max(16, w // 4)
    small_h = max(16, h // 4)
    small = cv2.resize(bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)

    # Broad illumination kernel (11..37) + local steeper-shadow kernel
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

        blended_small = (
            0.65 * bg_broad.astype(np.float32) + 0.35 * bg_local.astype(np.float32)
        ).astype(np.uint8)
        bg_full = cv2.resize(blended_small, (w, h), interpolation=cv2.INTER_LINEAR)
        bg_channels.append(bg_full)

    bg = cv2.merge(bg_channels).astype(np.float32)
    divided = (bgr.astype(np.float32) / np.maximum(bg, 1.0)) * 255.0

    # Gentle white-point stretch so residual paper gray lifts cleanly to #ffffff
    gray_est = 0.114 * divided[:, :, 0] + 0.587 * divided[:, :, 1] + 0.299 * divided[:, :, 2]
    p96 = float(np.percentile(gray_est, 96))
    if 215.0 <= p96 < 254.0:
        divided *= 255.0 / p96

    return np.clip(divided, 0, 255).astype(np.uint8)


def suppress_ruled_lines(normalized_bgr: np.ndarray) -> np.ndarray:
    """Remove low-chroma ruled/grid lines while protecting handwritten ink crossings."""
    h, w = normalized_bgr.shape[:2]
    gray = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

    # Low-chroma faint-to-medium line candidates so bright colored pens are not erased
    faint_mask = ((gray > 105) & (gray < 246) & (chroma < 32.0)).astype(np.uint8) * 255

    horiz_len = max(32, w // 12)
    vert_len = max(32, h // 12)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))

    horiz_lines = cv2.morphologyEx(faint_mask, cv2.MORPH_OPEN, horiz_kernel)
    vert_lines = cv2.morphologyEx(faint_mask, cv2.MORPH_OPEN, vert_kernel)

    # Expand slightly to clean anti-aliased edges
    horiz_band = cv2.dilate(
        horiz_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1
    )
    vert_band = cv2.dilate(
        vert_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=1
    )

    strong_ink = (gray <= 115).astype(np.uint8) * 255
    # Protect crossings where dark ink runs vertically across a horizontal line (or vice versa)
    vert_ink_bridge = cv2.dilate(
        strong_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)), iterations=1
    )
    horiz_ink_bridge = cv2.dilate(
        strong_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)), iterations=1
    )

    erase_horiz = (horiz_band > 0) & (vert_ink_bridge == 0)
    erase_vert = (vert_band > 0) & (horiz_ink_bridge == 0)
    erase_mask = (erase_horiz | erase_vert) & (strong_ink == 0)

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
    return np.where(keep[labels], np.uint8(255), np.uint8(0))


def _apply_thickness_adjust(mask: np.ndarray, thickness_adjust: int) -> np.ndarray:
    """Dilate or erode binary ink mask based on thickness_adjust (-3..+3)."""
    adj = int(np.clip(thickness_adjust, -3, 3))
    if adj == 0:
        return mask
    k = 1 + 2 * abs(adj)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if adj > 0:
        return cv2.dilate(mask, kernel, iterations=1)
    return cv2.erode(mask, kernel, iterations=1)


def _smooth_binary_contours(mask: np.ndarray) -> np.ndarray:
    """Lightly anti-staircase binary mask edges while preserving small dots intact."""
    if not np.any(mask):
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    small_dots = np.zeros_like(mask)
    if num_labels > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        is_dot = np.zeros(num_labels, dtype=bool)
        is_dot[1:] = areas[1:] <= 25
        small_dots = np.where(is_dot[labels], np.uint8(255), np.uint8(0))

    blurred = cv2.GaussianBlur(mask, (3, 3), 0.7)
    smoothed = np.where(blurred >= 127, np.uint8(255), np.uint8(0))
    return cv2.bitwise_or(smoothed, small_dots)


def _hysteresis_reconstruct(strong_mask: np.ndarray, weak_mask: np.ndarray) -> np.ndarray:
    """Keep weak ink components that connect to at least one strong ink seed pixel."""
    if not np.any(strong_mask):
        return np.zeros_like(weak_mask)
    combined = cv2.bitwise_or(strong_mask, weak_mask)
    num_labels, labels = cv2.connectedComponents(combined, connectivity=8)
    if num_labels <= 1:
        return strong_mask.copy()
    valid_labels = np.unique(labels[strong_mask > 0])
    keep = np.zeros(num_labels, dtype=bool)
    keep[valid_labels] = True
    keep[0] = False
    return np.where(keep[labels], np.uint8(255), np.uint8(0))


def _cluster_ink_colors(
    normalized_bgr: np.ndarray,
    ink_mask: np.ndarray,
    options: PreprocessOptions,
) -> tuple[list[tuple[str, np.ndarray]], np.ndarray]:
    """Separate neutral vs chromatic ink into crisp, fringe-free color layers."""
    ys, xs = np.where(ink_mask > 0)
    if len(ys) == 0:
        return [], np.full_like(normalized_bgr, 255)

    if options.color_mode == "monochrome":
        bgr_val = _hex_to_bgr(options.mono_color)
        hex_col = _bgr_to_hex(bgr_val)
        enhanced = np.full_like(normalized_bgr, 255)
        enhanced[ink_mask > 0] = bgr_val
        return [(hex_col, ink_mask.copy())], enhanced

    lab_img = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB)
    ink_bgr = normalized_bgr[ys, xs].astype(np.float32)
    ink_lab = lab_img[ys, xs].astype(np.float32)
    ink_chroma = np.hypot(ink_lab[:, 1] - 128.0, ink_lab[:, 2] - 128.0)

    n_pixels = len(ys)
    h, w = ink_mask.shape
    enhanced = np.full_like(normalized_bgr, 255)
    layers_with_meta: list[tuple[float, int, str, np.ndarray]] = []

    neutral_sel = ink_chroma < 14.0
    chroma_sel = ~neutral_sel
    n_neutral = int(np.sum(neutral_sel))
    n_chroma = int(np.sum(chroma_sel))

    has_neutral = n_neutral >= max(10, int(n_pixels * 0.004))
    max_total_colors = int(np.clip(options.max_colors, 2, 8))

    # Build neutral (black/graphite) ink layer using darker 50% core to avoid edge washout
    if has_neutral:
        neut_bgr = ink_bgr[neutral_sel]
        neut_l = ink_lab[neutral_sel, 0]
        l_cut = float(np.percentile(neut_l, 50))
        core = neut_bgr[neut_l <= l_cut]
        rep_neut = np.clip(np.median(core if len(core) > 0 else neut_bgr, axis=0), 0, 255).astype(
            np.uint8
        )
        neut_hex = _bgr_to_hex(rep_neut)
        neut_mask = np.zeros((h, w), dtype=np.uint8)
        neut_mask[ys[neutral_sel], xs[neutral_sel]] = 255
        enhanced[ys[neutral_sel], xs[neutral_sel]] = rep_neut
        layers_with_meta.append((float(np.mean(neut_l)), -n_neutral, neut_hex, neut_mask))
    elif n_neutral > 0 and n_chroma == 0:
        # Edge case: very few pixels total and all neutral
        rep_neut = np.clip(np.median(ink_bgr, axis=0), 0, 255).astype(np.uint8)
        neut_hex = _bgr_to_hex(rep_neut)
        enhanced[ys, xs] = rep_neut
        return [(neut_hex, ink_mask.copy())], enhanced

    # Cluster chromatic pixels in chroma-weighted LAB space
    if n_chroma > 0:
        chroma_indices = np.arange(n_pixels) if not has_neutral else np.where(chroma_sel)[0]
        c_bgr = ink_bgr[chroma_indices]
        c_lab = ink_lab[chroma_indices]
        # Weight a, b higher than L so red/blue/green stay distinct regardless of shading
        c_feat = np.column_stack([c_lab[:, 0] * 0.6, c_lab[:, 1] * 1.35, c_lab[:, 2] * 1.35]).astype(
            np.float32
        )

        k_chroma_max = max(1, max_total_colors - (1 if has_neutral else 0))
        k_target = min(k_chroma_max, len(chroma_indices))

        if k_target <= 1 or len(chroma_indices) < 12:
            labels = np.zeros(len(chroma_indices), dtype=np.int32)
            active = [0]
            centers_lab = np.array([np.median(c_lab, axis=0)], dtype=np.float32)
        else:
            if len(c_feat) > 35000:
                rng = np.random.default_rng(42)
                sample_idx = rng.choice(len(c_feat), size=35000, replace=False)
                sample_feat = c_feat[sample_idx]
            else:
                sample_feat = c_feat

            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
            _, _, centers_feat = cv2.kmeans(
                sample_feat, k_target, None, criteria, attempts=3, flags=cv2.KMEANS_PP_CENTERS
            )
            dists = np.linalg.norm(c_feat[:, None, :] - centers_feat[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)

            # Compute unweighted LAB centers for interpretable merging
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

        # Discard tiny noise color clusters (< 0.4% of total ink pixels)
        min_cluster_px = max(12, int(n_pixels * 0.004))
        counts = {cid: int(np.sum(labels == cid)) for cid in active}
        surviving = [cid for cid in active if counts[cid] >= min_cluster_px]
        if not surviving:
            surviving = [max(active, key=lambda c: counts[c])]

        if len(surviving) < len(active):
            surv_centers = np.array([centers_lab[c] for c in surviving], dtype=np.float32)
            dropped = set(active) - set(surviving)
            dropped_mask = np.isin(labels, list(dropped))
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
            cluster_l = c_lab[px_sel, 0]
            cluster_ch = np.hypot(c_lab[px_sel, 1] - 128.0, c_lab[px_sel, 2] - 128.0)
            # Pick vibrant core pixels (top 50% chroma, lower L) so colors stay vivid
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

            layers_with_meta.append((float(np.mean(cluster_l)), -cnt, hex_col, layer_mask))

    layers_with_meta.sort(key=lambda item: (item[0], item[1]))
    color_layers = [(hex_col, mask) for _, _, hex_col, mask in layers_with_meta]
    return color_layers, enhanced


def extract_ink_mask_and_colors(
    normalized_bgr: np.ndarray,
    options: PreprocessOptions,
) -> PreprocessResult:
    """Extract clean ink mask using Sauvola + LAB chroma + hysteresis reconstruction."""
    h, w = normalized_bgr.shape[:2]
    lab = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch, a_ch, b_ch = cv2.split(lab)

    darkness = 255.0 - l_ch
    chroma = np.hypot(a_ch - 128.0, b_ch - 128.0)
    ink_signal = darkness + 0.9 * chroma

    sens = float(np.clip(options.sensitivity, 0, 100)) / 100.0  # 0..1

    # Mode-calibrated thresholds
    if options.quality_mode == "pencil":
        win_size = 25
        k_strong = 0.28 - 0.14 * sens
        k_weak = 0.15 - 0.08 * sens
        min_dark_strong = 28.0 - 14.0 * sens
        min_dark_weak = 14.0 - 7.0 * sens
        global_strong = 52.0 - 26.0 * sens
        global_weak = 32.0 - 16.0 * sens
        chroma_strong = 28.0 - 10.0 * sens
        chroma_weak = 17.0 - 6.0 * sens
    elif options.quality_mode == "balanced":
        win_size = 31
        k_strong = 0.34 - 0.16 * sens
        k_weak = 0.20 - 0.10 * sens
        min_dark_strong = 42.0 - 20.0 * sens
        min_dark_weak = 24.0 - 12.0 * sens
        global_strong = 72.0 - 38.0 * sens
        global_weak = 48.0 - 26.0 * sens
        chroma_strong = 32.0 - 12.0 * sens
        chroma_weak = 20.0 - 8.0 * sens
    else:  # "high"
        win_size = 31
        k_strong = 0.32 - 0.15 * sens
        k_weak = 0.17 - 0.09 * sens
        min_dark_strong = 36.0 - 18.0 * sens
        min_dark_weak = 18.0 - 9.0 * sens
        global_strong = 64.0 - 34.0 * sens
        global_weak = 40.0 - 22.0 * sens
        chroma_strong = 30.0 - 12.0 * sens
        chroma_weak = 18.0 - 7.0 * sens

    win_size = min(win_size, min(h, w) | 1)
    if win_size % 2 == 0:
        win_size = max(3, win_size - 1)

    sauvola_strong = threshold_sauvola(l_ch, window_size=win_size, k=max(0.05, k_strong))
    sauvola_weak = threshold_sauvola(l_ch, window_size=win_size, k=max(0.02, k_weak))

    strong_bool = (
        ((l_ch < sauvola_strong) & (darkness >= min_dark_strong))
        | (chroma >= chroma_strong)
        | (ink_signal >= global_strong)
    )
    weak_bool = (
        ((l_ch < sauvola_weak) & (darkness >= min_dark_weak))
        | (chroma >= chroma_weak)
        | (ink_signal >= global_weak)
    )

    strong_mask = np.where(strong_bool, np.uint8(255), np.uint8(0))
    weak_mask = np.where(weak_bool, np.uint8(255), np.uint8(0))
    clean_mask = _hysteresis_reconstruct(strong_mask, weak_mask)

    if options.quality_mode == "pencil":
        clean_mask = cv2.morphologyEx(
            clean_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )

    clean_mask = _filter_small_speckles(clean_mask, options.min_speckle)
    clean_mask = _apply_thickness_adjust(clean_mask, options.thickness_adjust)

    if options.quality_mode == "high":
        clean_mask = _smooth_binary_contours(clean_mask)

    color_layers, cleaned_bgr = _cluster_ink_colors(normalized_bgr, clean_mask, options)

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
    max_dim = _resolve_max_dimension(opts)
    bgr = load_image_from_bytes(data, max_dimension=max_dim)
    if opts.auto_crop:
        bgr = auto_crop_page(bgr)

    if opts.quality_mode in ("high", "pencil") and opts.shadow_strength > 0:
        bgr = cv2.bilateralFilter(bgr, d=5, sigmaColor=28, sigmaSpace=28)

    normalized = remove_shadow_and_background(bgr, shadow_strength=opts.shadow_strength)
    if opts.remove_lines:
        normalized = suppress_ruled_lines(normalized)
    return extract_ink_mask_and_colors(normalized, opts)
