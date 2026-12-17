/**
 * FlashNotes Studio — 100% Client-Side High-Precision Scan & Vectorization Web Worker.
 * Implements bright-sheet quad detection, 8-DOF homography warp, multi-scale illumination
 * normalization, projection-profile deskew, curved-safe ruled-line suppression,
 * adaptive contrast + sharp-ridge faint-pencil hysteresis, LAB hue-angle clustering,
 * compound evenodd Taubin/Catmull-Rom contour vectorization, and Zhang-Suen centerline mode.
 */

/* ---------------- Utility & Color Helpers ---------------- */

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function rgbToHex(r, g, b) {
  const h = (n) => clamp(Math.round(n), 0, 255).toString(16).padStart(2, "0");
  return `#${h(r)}${h(g)}${h(b)}`;
}

function hexToRgb(hex) {
  const c = String(hex || "#111827").trim().replace(/^#/, "");
  const full = c.length === 3 ? c.split("").map((ch) => ch + ch).join("") : c;
  if (full.length !== 6) return [17, 24, 39];
  const r = parseInt(full.slice(0, 2), 16);
  const g = parseInt(full.slice(2, 4), 16);
  const b = parseInt(full.slice(4, 6), 16);
  if (Number.isNaN(r) || Number.isNaN(g) || Number.isNaN(b)) return [17, 24, 39];
  return [r, g, b];
}

function escapeXml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function fmtNum(v) {
  if (Math.abs(v) < 1e-6) return "0";
  const r = Math.round(v * 100) / 100;
  return Number.isInteger(r) ? String(r) : String(r);
}

/* ---------------- Fast Image Processing Primitives ---------------- */

function rgbaToGrayFloat(rgba, w, h) {
  const out = new Float32Array(w * h);
  for (let i = 0, p = 0; i < out.length; i++, p += 4) {
    out[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
  }
  return out;
}

function rgbBytesToLabAb(rgba, w, h) {
  const n = w * h;
  const da = new Float32Array(n);
  const db = new Float32Array(n);
  const chroma = new Float32Array(n);
  // Accurate sRGB -> CIE LAB (a*-128, b*-128) via LUT + fast pow(1/3)
  const linLut = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const s = i / 255.0;
    linLut[i] = s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  }
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const r = linLut[rgba[p]];
    const g = linLut[rgba[p + 1]];
    const b = linLut[rgba[p + 2]];
    const x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    const y = 0.2126729 * r + 0.7151522 * g + 0.072175 * b;
    const z = (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883;
    const fx = f(x);
    const fy = f(y);
    const fz = f(z);
    // Match OpenCV uint8 LAB scaling (* 1.0 around 128)
    const aVal = 500 * (fx - fy);
    const bVal = 200 * (fy - fz);
    da[i] = aVal;
    db[i] = bVal;
    chroma[i] = Math.hypot(aVal, bVal);
  }
  return { da, db, chroma };
}

function resizeAreaRGBA(rgba, w, h, newW, newH) {
  if (w === newW && h === newH) return new Uint8ClampedArray(rgba);
  const out = new Uint8ClampedArray(newW * newH * 4);
  const scaleX = w / newW;
  const scaleY = h / newH;
  for (let y = 0; y < newH; y++) {
    const sy0 = Math.floor(y * scaleY);
    const sy1 = Math.min(h, Math.max(sy0 + 1, Math.ceil((y + 1) * scaleY)));
    for (let x = 0; x < newW; x++) {
      const sx0 = Math.floor(x * scaleX);
      const sx1 = Math.min(w, Math.max(sx0 + 1, Math.ceil((x + 1) * scaleX)));
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let cnt = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        let rowOff = (sy * w + sx0) * 4;
        for (let sx = sx0; sx < sx1; sx++) {
          sr += rgba[rowOff];
          sg += rgba[rowOff + 1];
          sb += rgba[rowOff + 2];
          rowOff += 4;
          cnt++;
        }
      }
      const dOff = (y * newW + x) * 4;
      out[dOff] = Math.round(sr / cnt);
      out[dOff + 1] = Math.round(sg / cnt);
      out[dOff + 2] = Math.round(sb / cnt);
      out[dOff + 3] = 255;
    }
  }
  return out;
}

function resizeAreaUint8Mask(mask, w, h, newW, newH, thresh = 85) {
  const out = new Uint8Array(newW * newH);
  const sxStep = w / newW;
  const syStep = h / newH;
  for (let y = 0; y < newH; y++) {
    const y0 = Math.floor(y * syStep);
    const y1 = Math.min(h, Math.max(y0 + 1, Math.ceil((y + 1) * syStep)));
    for (let x = 0; x < newW; x++) {
      const x0 = Math.floor(x * sxStep);
      const x1 = Math.min(w, Math.max(x0 + 1, Math.ceil((x + 1) * sxStep)));
      let sum = 0;
      let cnt = 0;
      for (let sy = y0; sy < y1; sy++) {
        const row = sy * w;
        for (let sx = x0; sx < x1; sx++) {
          sum += mask[row + sx];
          cnt++;
        }
      }
      out[y * newW + x] = sum / cnt >= thresh ? 255 : 0;
    }
  }
  return out;
}

function resizeLinearFloat(src, w, h, newW, newH) {
  if (w === newW && h === newH) return new Float32Array(src);
  const out = new Float32Array(newW * newH);
  const xr = w / newW;
  const yr = h / newH;
  for (let y = 0; y < newH; y++) {
    const sy = Math.min(h - 1, Math.max(0, (y + 0.5) * yr - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(h - 1, y0 + 1);
    const wy = sy - y0;
    for (let x = 0; x < newW; x++) {
      const sx = Math.min(w - 1, Math.max(0, (x + 0.5) * xr - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(w - 1, x0 + 1);
      const wx = sx - x0;
      const v00 = src[y0 * w + x0];
      const v10 = src[y0 * w + x1];
      const v01 = src[y1 * w + x0];
      const v11 = src[y1 * w + x1];
      const a = v00 + (v10 - v00) * wx;
      const b = v01 + (v11 - v01) * wx;
      out[y * newW + x] = a + (b - a) * wy;
    }
  }
  return out;
}

function cubicWeight(x) {
  const ax = Math.abs(x);
  const a = -0.5;
  if (ax <= 1) return (a + 2) * ax * ax * ax - (a + 3) * ax * ax + 1;
  if (ax < 2) return a * ax * ax * ax - 5 * a * ax * ax + 8 * a * ax - 4 * a;
  return 0;
}

function resizeBicubicFloat(src, w, h, newW, newH) {
  if (w === newW && h === newH) return new Float32Array(src);
  const tmp = new Float32Array(h * newW);
  const xRatio = w / newW;
  const ix0 = new Int32Array(newW);
  const wx = new Float32Array(newW * 4);
  for (let x = 0; x < newW; x++) {
    const sx = (x + 0.5) * xRatio - 0.5;
    const base = Math.floor(sx);
    ix0[x] = base;
    for (let k = 0; k < 4; k++) {
      wx[x * 4 + k] = cubicWeight(sx - (base + k - 1));
    }
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    const outRow = y * newW;
    for (let x = 0; x < newW; x++) {
      const b = ix0[x];
      const i0 = clamp(b - 1, 0, w - 1);
      const i1 = clamp(b, 0, w - 1);
      const i2 = clamp(b + 1, 0, w - 1);
      const i3 = clamp(b + 2, 0, w - 1);
      const off = x * 4;
      tmp[outRow + x] =
        src[row + i0] * wx[off] +
        src[row + i1] * wx[off + 1] +
        src[row + i2] * wx[off + 2] +
        src[row + i3] * wx[off + 3];
    }
  }

  const out = new Float32Array(newW * newH);
  const yRatio = h / newH;
  for (let y = 0; y < newH; y++) {
    const sy = (y + 0.5) * yRatio - 0.5;
    const b = Math.floor(sy);
    const wy0 = cubicWeight(sy - (b - 1));
    const wy1 = cubicWeight(sy - b);
    const wy2 = cubicWeight(sy - (b + 1));
    const wy3 = cubicWeight(sy - (b + 2));
    const r0 = clamp(b - 1, 0, h - 1) * newW;
    const r1 = clamp(b, 0, h - 1) * newW;
    const r2 = clamp(b + 1, 0, h - 1) * newW;
    const r3 = clamp(b + 2, 0, h - 1) * newW;
    const dstRow = y * newW;
    for (let x = 0; x < newW; x++) {
      out[dstRow + x] = clamp(
        tmp[r0 + x] * wy0 + tmp[r1 + x] * wy1 + tmp[r2 + x] * wy2 + tmp[r3 + x] * wy3,
        0,
        255
      );
    }
  }
  return out;
}

/* Separable box blur and iterated-box Gaussian approximation */

function boxBlurH(src, dst, w, h, rad) {
  if (rad <= 0) {
    dst.set(src);
    return;
  }
  const win = 2 * rad + 1;
  const inv = 1.0 / win;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = src[row] * rad;
    for (let x = 0; x <= rad; x++) {
      sum += src[row + Math.min(x, w - 1)];
    }
    for (let x = 0; x < w; x++) {
      dst[row + x] = sum * inv;
      const addIdx = Math.min(w - 1, x + rad + 1);
      const subIdx = Math.max(0, x - rad);
      sum += src[row + addIdx] - src[row + subIdx];
    }
  }
}

function boxBlurV(src, dst, w, h, rad) {
  if (rad <= 0) {
    dst.set(src);
    return;
  }
  // Cache-friendly row-major vertical box blur (zero column-stride cache thrashing)
  const win = 2 * rad + 1;
  const inv = 1.0 / win;
  const acc = new Float64Array(w);
  for (let x = 0; x < w; x++) acc[x] = src[x] * rad;
  for (let k = 0; k <= rad; k++) {
    const r = Math.min(k, h - 1) * w;
    for (let x = 0; x < w; x++) acc[x] += src[r + x];
  }
  for (let y = 0; y < h; y++) {
    const dRow = y * w;
    const addRow = Math.min(h - 1, y + rad + 1) * w;
    const subRow = Math.max(0, y - rad) * w;
    for (let x = 0; x < w; x++) {
      dst[dRow + x] = acc[x] * inv;
      acc[x] += src[addRow + x] - src[subRow + x];
    }
  }
}

function boxesForGauss(sigma, nPasses = 3) {
  const wIdeal = Math.sqrt((12 * sigma * sigma) / nPasses + 1);
  let wl = Math.floor(wIdeal);
  if (wl % 2 === 0) wl--;
  const wu = wl + 2;
  const mIdeal =
    (12 * sigma * sigma - nPasses * wl * wl - 4 * nPasses * wl - 3 * nPasses) /
    (-4 * wl - 4);
  const m = Math.round(mIdeal);
  const sizes = [];
  for (let i = 0; i < nPasses; i++) {
    sizes.push(i < m ? wl : wu);
  }
  return sizes.map((sz) => Math.max(0, Math.floor((sz - 1) / 2)));
}

function gaussianBlurFloat(src, w, h, sigma) {
  if (sigma <= 0.15) return new Float32Array(src);
  // For tiny sigmas <= 1.2, exact separable 1D kernel is both fast and exact
  if (sigma <= 1.35) {
    const rad = Math.max(1, Math.ceil(sigma * 2.5));
    const kernel = new Float32Array(rad * 2 + 1);
    let ksum = 0;
    const inv2s2 = 1.0 / (2.0 * sigma * sigma);
    for (let i = -rad; i <= rad; i++) {
      const v = Math.exp(-i * i * inv2s2);
      kernel[i + rad] = v;
      ksum += v;
    }
    for (let i = 0; i < kernel.length; i++) kernel[i] /= ksum;
    const tmp = new Float32Array(w * h);
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let acc = 0;
        for (let k = -rad; k <= rad; k++) {
          acc += src[row + clamp(x + k, 0, w - 1)] * kernel[k + rad];
        }
        tmp[row + x] = acc;
      }
    }
    for (let y = 0; y < h; y++) {
      const dstRow = y * w;
      out.fill(0, dstRow, dstRow + w);
      for (let k = -rad; k <= rad; k++) {
        const kw = kernel[k + rad];
        const srcRow = clamp(y + k, 0, h - 1) * w;
        for (let x = 0; x < w; x++) {
          out[dstRow + x] += tmp[srcRow + x] * kw;
        }
      }
    }
    return out;
  }

  const radii = boxesForGauss(sigma, 3);
  let cur = new Float32Array(src);
  let tmp = new Float32Array(w * h);
  for (const r of radii) {
    if (r <= 0) continue;
    boxBlurH(cur, tmp, w, h, r);
    boxBlurV(tmp, cur, w, h, r);
  }
  return cur;
}

/* O(1) Sliding-Window 1D Min/Max Morphology (Deque) */

function morph1DH(src, dst, w, h, rad, isMax) {
  if (rad <= 0) {
    dst.set(src);
    return;
  }
  const win = 2 * rad + 1;
  const dq = new Int32Array(w + rad * 2 + 2);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let head = 0;
    let tail = 0;
    for (let x = 0; x < w + rad; x++) {
      const idx = clamp(x, 0, w - 1);
      const val = src[row + idx];
      if (isMax) {
        while (tail > head && src[row + clamp(dq[tail - 1], 0, w - 1)] <= val) tail--;
      } else {
        while (tail > head && src[row + clamp(dq[tail - 1], 0, w - 1)] >= val) tail--;
      }
      dq[tail++] = x;
      if (dq[head] <= x - win) head++;
      if (x >= rad) {
        dst[row + x - rad] = src[row + clamp(dq[head], 0, w - 1)];
      }
    }
  }
}

function morph1DV(src, dst, w, h, rad, isMax) {
  if (rad <= 0) {
    dst.set(src);
    return;
  }
  // Cache-friendly row-major fast path for small vertical radii (rad <= 3)
  if (rad <= 3) {
    for (let y = 0; y < h; y++) {
      const dRow = y * w;
      const r0 = Math.max(0, y - rad) * w;
      const r1 = Math.min(h - 1, y + rad) * w;
      dst.set(src.subarray(r0, r0 + w), dRow);
      for (let sy = Math.max(0, y - rad) + 1; sy <= Math.min(h - 1, y + rad); sy++) {
        const sRow = sy * w;
        if (isMax) {
          for (let x = 0; x < w; x++) {
            const v = src[sRow + x];
            if (v > dst[dRow + x]) dst[dRow + x] = v;
          }
        } else {
          for (let x = 0; x < w; x++) {
            const v = src[sRow + x];
            if (v < dst[dRow + x]) dst[dRow + x] = v;
          }
        }
      }
    }
    return;
  }
  // L1-cache-friendly 64-column tiled vertical sliding window for larger radii
  const win = 2 * rad + 1;
  const dq = new Int32Array(h + rad * 2 + 2);
  const TILE_X = 64;
  for (let x0 = 0; x0 < w; x0 += TILE_X) {
    const x1 = Math.min(w, x0 + TILE_X);
    for (let x = x0; x < x1; x++) {
      let head = 0;
      let tail = 0;
      for (let y = 0; y < h + rad; y++) {
        const idx = y < h ? y : h - 1;
        const val = src[idx * w + x];
        if (isMax) {
          while (tail > head && src[(dq[tail - 1] < h ? dq[tail - 1] : h - 1) * w + x] <= val) tail--;
        } else {
          while (tail > head && src[(dq[tail - 1] < h ? dq[tail - 1] : h - 1) * w + x] >= val) tail--;
        }
        dq[tail++] = y;
        if (dq[head] <= y - win) head++;
        if (y >= rad) {
          const bestY = dq[head] < h ? dq[head] : h - 1;
          dst[(y - rad) * w + x] = src[bestY * w + x];
        }
      }
    }
  }
}

function morphRectU8(src, w, h, rx, ry, isDilate) {
  const tmp = new Uint8Array(w * h);
  const dst = new Uint8Array(w * h);
  morph1DH(src, tmp, w, h, rx, isDilate);
  morph1DV(tmp, dst, w, h, ry, isDilate);
  return dst;
}

function morphCloseRectU8(src, w, h, rx, ry) {
  const d = morphRectU8(src, w, h, rx, ry, true);
  return morphRectU8(d, w, h, rx, ry, false);
}

function morphOpenRectU8(src, w, h, rx, ry) {
  const e = morphRectU8(src, w, h, rx, ry, false);
  return morphRectU8(e, w, h, rx, ry, true);
}

function morphCloseFloat(src, w, h, rx, ry) {
  const tmp = new Float32Array(w * h);
  const dil = new Float32Array(w * h);
  morph1DH(src, tmp, w, h, rx, true);
  morph1DV(tmp, dil, w, h, ry, true);
  morph1DH(dil, tmp, w, h, rx, false);
  morph1DV(tmp, dil, w, h, ry, false);
  return dil;
}

/* Connected Components (Iterative Disjoint-Set over Scanlines) */

function connectedComponentsWithStats(mask, w, h) {
  const n = w * h;
  const labels = new Int32Array(n);
  let cap = 65536;
  let parent = new Int32Array(cap);
  let nextLabel = 1;

  const find = (a) => {
    let r = a;
    while (parent[r] !== r) r = parent[r];
    let c = a;
    while (c !== r) {
      const nxt = parent[c];
      parent[c] = r;
      c = nxt;
    }
    return r;
  };
  const unite = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra === rb) return ra;
    if (ra < rb) {
      parent[rb] = ra;
      return ra;
    }
    parent[ra] = rb;
    return rb;
  };

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (mask[row + x] === 0) continue;
      let lbl = 0;
      if (x > 0 && labels[row + x - 1] > 0) lbl = labels[row + x - 1];
      if (y > 0) {
        const up = row - w + x;
        const lUp = labels[up];
        if (lUp > 0) lbl = lbl === 0 ? lUp : unite(lbl, lUp);
        if (x > 0) {
          const lUL = labels[up - 1];
          if (lUL > 0) lbl = lbl === 0 ? lUL : unite(lbl, lUL);
        }
        if (x + 1 < w) {
          const lUR = labels[up + 1];
          if (lUR > 0) lbl = lbl === 0 ? lUR : unite(lbl, lUR);
        }
      }
      if (lbl === 0) {
        lbl = nextLabel++;
        if (lbl >= cap) {
          const grown = new Int32Array(cap * 2);
          grown.set(parent);
          parent = grown;
          cap *= 2;
        }
        parent[lbl] = lbl;
      }
      labels[row + x] = lbl;
    }
  }

  const remap = new Int32Array(nextLabel);
  let numLabels = 1;
  for (let i = 1; i < nextLabel; i++) {
    if (find(i) === i) {
      remap[i] = numLabels++;
    }
  }
  for (let i = 1; i < nextLabel; i++) {
    remap[i] = remap[find(i)];
  }

  const areas = new Int32Array(numLabels);
  const minX = new Int32Array(numLabels).fill(w);
  const minY = new Int32Array(numLabels).fill(h);
  const maxX = new Int32Array(numLabels).fill(0);
  const maxY = new Int32Array(numLabels).fill(0);
  const sumX = new Float64Array(numLabels);
  const sumY = new Float64Array(numLabels);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const raw = labels[row + x];
      if (raw === 0) continue;
      const cid = remap[raw];
      labels[row + x] = cid;
      areas[cid]++;
      if (x < minX[cid]) minX[cid] = x;
      if (x > maxX[cid]) maxX[cid] = x;
      if (y < minY[cid]) minY[cid] = y;
      if (y > maxY[cid]) maxY[cid] = y;
      sumX[cid] += x;
      sumY[cid] += y;
    }
  }

  return { numLabels, labels, areas, minX, minY, maxX, maxY, sumX, sumY };
}

/* ---------------- Page Quad Detection & Homography Warp ---------------- */

function orderQuadPoints(pts) {
  const rect = [[0, 0], [0, 0], [0, 0], [0, 0]];
  let minSum = Infinity;
  let maxSum = -Infinity;
  let minDiff = Infinity;
  let maxDiff = -Infinity;
  for (const pt of pts) {
    const s = pt[0] + pt[1];
    const d = pt[0] - pt[1];
    if (s < minSum) { minSum = s; rect[0] = pt; }
    if (s > maxSum) { maxSum = s; rect[2] = pt; }
    if (d > maxDiff) { maxDiff = d; rect[1] = pt; }
    if (d < minDiff) { minDiff = d; rect[3] = pt; }
  }
  // Ensure distinct vertices fallback cleanly
  return rect.map((p) => [p[0], p[1]]);
}

function otsuThreshold(grayFloat, len) {
  const hist = new Int32Array(256);
  for (let i = 0; i < len; i++) {
    hist[clamp(Math.round(grayFloat[i]), 0, 255)]++;
  }
  let sum = 0;
  for (let t = 0; t < 256; t++) sum += t * hist[t];
  let sumB = 0;
  let wB = 0;
  let maxVar = -1;
  let bestT = 128;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = len - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sum - sumB) / wF;
    const varBetween = wB * wF * (mB - mF) * (mB - mF);
    if (varBetween > maxVar) {
      maxVar = varBetween;
      bestT = t;
    }
  }
  return bestT;
}

function convexHull2D(points) {
  if (points.length <= 3) return points;
  const pts = points.slice().sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function rdpClosed(pts, eps) {
  if (pts.length <= 4) return pts;
  const perpDist = (p, a, b) => {
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const len = Math.hypot(dx, dy);
    if (len < 1e-6) return Math.hypot(p[0] - a[0], p[1] - a[1]);
    return Math.abs(dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]) / len;
  };
  const rdpOpen = (arr) => {
    if (arr.length <= 2) return arr;
    let maxD = -1;
    let idx = 0;
    const first = arr[0];
    const last = arr[arr.length - 1];
    for (let i = 1; i < arr.length - 1; i++) {
      const d = perpDist(arr[i], first, last);
      if (d > maxD) { maxD = d; idx = i; }
    }
    if (maxD > eps) {
      const l = rdpOpen(arr.slice(0, idx + 1));
      const r = rdpOpen(arr.slice(idx));
      return l.slice(0, -1).concat(r);
    }
    return [first, last];
  };
  // Split at farthest point pair for stable closed-polygon RDP
  let splitIdx = 0;
  let maxDist = -1;
  for (let i = 1; i < pts.length; i++) {
    const d = Math.hypot(pts[i][0] - pts[0][0], pts[i][1] - pts[0][1]);
    if (d > maxDist) { maxDist = d; splitIdx = i; }
  }
  const h1 = rdpOpen(pts.slice(0, splitIdx + 1));
  const h2 = rdpOpen(pts.slice(splitIdx).concat([pts[0]]));
  return h1.slice(0, -1).concat(h2.slice(0, -1));
}

function detectPageCornersRGBA(rgba, w, h) {
  const full = [[0, 0], [1, 0], [1, 1], [0, 1]];
  if (Math.min(w, h) < 60) return { corners: full, detected: false };

  // Downsample to <= 600px for instant corner detection
  const maxD = Math.max(w, h);
  const ds = maxD > 600 ? 600 / maxD : 1.0;
  const dw = Math.max(40, Math.round(w * ds));
  const dh = Math.max(40, Math.round(h * ds));
  const smallRgba = ds < 1 ? resizeAreaRGBA(rgba, w, h, dw, dh) : rgba;
  const gray = rgbaToGrayFloat(smallRgba, dw, dh);
  const blur = gaussianBlurFloat(gray, dw, dh, 2.2);
  const tOtsu = otsuThreshold(blur, dw * dh);

  let darkCnt = 0;
  const darkLimit = Math.min(115, tOtsu);
  const mask = new Uint8Array(dw * dh);
  for (let i = 0; i < dw * dh; i++) {
    if (gray[i] < darkLimit) darkCnt++;
    mask[i] = blur[i] > tOtsu ? 255 : 0;
  }
  if (darkCnt / (dw * dh) < 0.04) return { corners: full, detected: false };

  // Outer perimeter guard: close-up open notebooks on light gray desks lack dark outer margins
  const bwM = Math.max(3, Math.floor(Math.min(dw, dh) * 0.025));
  let borderTot = 0;
  let borderDark = 0;
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      if (y < bwM || y >= dh - bwM || x < bwM || x >= dw - bwM) {
        borderTot++;
        if (gray[y * dw + x] < darkLimit) borderDark++;
      }
    }
  }
  if (borderTot === 0 || borderDark / borderTot < 0.30) {
    return { corners: full, detected: false };
  }

  const closed = morphCloseRectU8(mask, dw, dh, 8, 8);
  const cc = connectedComponentsWithStats(closed, dw, dh);
  if (cc.numLabels <= 1) return { corners: full, detected: false };

  let bestCid = 1;
  for (let c = 2; c < cc.numLabels; c++) {
    if (cc.areas[c] > cc.areas[bestCid]) bestCid = c;
  }

  // Collect boundary points of largest bright component
  const bPts = [];
  for (let y = 0; y < dh; y++) {
    const row = y * dw;
    let firstX = -1;
    let lastX = -1;
    for (let x = 0; x < dw; x++) {
      if (cc.labels[row + x] === bestCid) {
        if (firstX < 0) firstX = x;
        lastX = x;
      }
    }
    if (firstX >= 0) {
      bPts.push([firstX, y]);
      if (lastX !== firstX) bPts.push([lastX, y]);
    }
  }
  const hull = convexHull2D(bPts);
  if (hull.length < 4) return { corners: full, detected: false };

  let hullArea = 0;
  for (let i = 0; i < hull.length; i++) {
    const p1 = hull[i];
    const p2 = hull[(i + 1) % hull.length];
    hullArea += p1[0] * p2[1] - p2[0] * p1[1];
  }
  hullArea = Math.abs(hullArea) * 0.5;
  const areaRatio = hullArea / (dw * dh);
  if (areaRatio < 0.25 || areaRatio > 0.96) {
    return { corners: full, detected: false };
  }

  let peri = 0;
  for (let i = 0; i < hull.length; i++) {
    const p1 = hull[i];
    const p2 = hull[(i + 1) % hull.length];
    peri += Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
  }
  let quad = null;
  for (const epsF of [0.015, 0.02, 0.03, 0.04, 0.05]) {
    const approx = rdpClosed(hull, epsF * peri);
    if (approx.length === 4) {
      quad = approx;
      break;
    }
  }
  if (!quad) {
    // Fallback to axis extrema on rotated hull
    let bestBox = null;
    let bestArea = Infinity;
    for (let i = 0; i < hull.length; i++) {
      const a = hull[i];
      const b = hull[(i + 1) % hull.length];
      const ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
      const ca = Math.cos(-ang);
      const sa = Math.sin(-ang);
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const p of hull) {
        const rx = p[0] * ca - p[1] * sa;
        const ry = p[0] * sa + p[1] * ca;
        if (rx < minX) minX = rx;
        if (rx > maxX) maxX = rx;
        if (ry < minY) minY = ry;
        if (ry > maxY) maxY = ry;
      }
      const ar = (maxX - minX) * (maxY - minY);
      if (ar < bestArea) {
        bestArea = ar;
        const cInv = Math.cos(ang);
        const sInv = Math.sin(ang);
        const toW = (rx, ry) => [rx * cInv - ry * sInv, rx * sInv + ry * cInv];
        bestBox = [toW(minX, minY), toW(maxX, minY), toW(maxX, maxY), toW(minX, maxY)];
      }
    }
    quad = bestBox;
  }

  const ordered = orderQuadPoints(quad);

  // Interior vs exterior contrast guard so shaded half-pages never trigger false quad crops
  const inVals = [];
  const outVals = [];
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      let inside = true;
      for (let e = 0; e < 4; e++) {
        const a = ordered[e];
        const b = ordered[(e + 1) % 4];
        if ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) < 0) {
          inside = false;
          break;
        }
      }
      if (inside) inVals.push(blur[y * dw + x]);
      else outVals.push(blur[y * dw + x]);
    }
  }
  if (outVals.length < 20 || inVals.length < 20) return { corners: full, detected: false };
  inVals.sort((a, b) => a - b);
  outVals.sort((a, b) => a - b);
  const outsideMed = outVals[Math.floor(outVals.length * 0.5)];
  const insideMed = inVals[Math.floor(inVals.length * 0.5)];
  if (outsideMed >= 135 || insideMed - outsideMed < 40) {
    return { corners: full, detected: false };
  }

  const cx = (ordered[0][0] + ordered[1][0] + ordered[2][0] + ordered[3][0]) * 0.25;
  const cy = (ordered[0][1] + ordered[1][1] + ordered[2][1] + ordered[3][1]) * 0.25;
  const corners = ordered.map(([px, py]) => {
    const ix = px + (cx - px) * 0.018;
    const iy = py + (cy - py) * 0.018;
    return [clamp(ix / dw, 0, 1), clamp(iy / dh, 0, 1)];
  });
  return { corners, detected: true };
}

function solveLinear8(A, b) {
  const n = 8;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    [M[col], M[piv]] = [M[piv], M[col]];
    const diag = M[col][col];
    if (Math.abs(diag) < 1e-10) return null;
    for (let j = col; j <= n; j++) M[col][j] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
    }
  }
  return M.map((r) => r[n]);
}

function computeHomography(srcPts, dstPts) {
  const A = [];
  const b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = srcPts[i];
    const [u, v] = dstPts[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }
  const h = solveLinear8(A, b);
  return h ? [...h, 1] : null;
}

function warpPageQuadRGBA(rgba, w, h, normCorners) {
  if (!normCorners || normCorners.length !== 4) return { rgba, width: w, height: h };
  const pts = orderQuadPoints(normCorners.map(([nx, ny]) => [nx * w, ny * h]));
  const [tl, tr, br, bl] = pts;
  const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  const tw = Math.round(Math.max(dist(tr, tl), dist(br, bl)));
  const th = Math.round(Math.max(dist(br, tr), dist(bl, tl)));
  if (tw < 80 || th < 80) return { rgba, width: w, height: h };

  const dstPts = [[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]];
  // Map destination -> source directly
  const H = computeHomography(dstPts, pts);
  if (!H) return { rgba, width: w, height: h };

  const out = new Uint8ClampedArray(tw * th * 4);
  for (let y = 0; y < th; y++) {
    for (let x = 0; x < tw; x++) {
      const denom = H[6] * x + H[7] * y + H[8];
      const sx = clamp((H[0] * x + H[1] * y + H[2]) / denom, 0, w - 1);
      const sy = clamp((H[3] * x + H[4] * y + H[5]) / denom, 0, h - 1);
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = Math.min(w - 1, x0 + 1);
      const y1 = Math.min(h - 1, y0 + 1);
      const wx = sx - x0;
      const wy = sy - y0;
      const i00 = (y0 * w + x0) * 4;
      const i10 = (y0 * w + x1) * 4;
      const i01 = (y1 * w + x0) * 4;
      const i11 = (y1 * w + x1) * 4;
      const dOff = (y * tw + x) * 4;
      for (let c = 0; c < 3; c++) {
        const a = rgba[i00 + c] + (rgba[i10 + c] - rgba[i00 + c]) * wx;
        const b = rgba[i01 + c] + (rgba[i11 + c] - rgba[i01 + c]) * wx;
        out[dOff + c] = Math.round(a + (b - a) * wy);
      }
      out[dOff + 3] = 255;
    }
  }
  return { rgba: out, width: tw, height: th };
}

/* ---------------- Shadow & Background Normalization ---------------- */

function removeShadowAndBackground(rgba, w, h, shadowStrength = 65) {
  const strength = clamp(Math.round(shadowStrength), 0, 100);
  if (strength === 0) {
    return { normalizedRgba: new Uint8ClampedArray(rgba), bgGray: rgbaToGrayFloat(rgba, w, h) };
  }

  const sw = Math.max(16, Math.floor(w / 4));
  const sh = Math.max(16, Math.floor(h / 4));
  const smallRgba = resizeAreaRGBA(rgba, w, h, sw, sh);

  let kBroad = Math.round(11 + (strength / 100) * 26);
  kBroad = Math.max(7, Math.min(kBroad, Math.min(sw, sh) | 1));
  if (kBroad % 2 === 0) kBroad++;
  const rBroad = Math.floor(kBroad / 2);
  const rLocal = Math.max(3, Math.floor(rBroad / 2));
  const sigmaBroad = Math.max(2.0, rBroad * 0.42);
  const sigmaLocal = Math.max(1.4, rLocal * 0.45);

  const bgChannels = [];
  for (let ch = 0; ch < 3; ch++) {
    const chArr = new Float32Array(sw * sh);
    for (let i = 0; i < sw * sh; i++) chArr[i] = smallRgba[i * 4 + ch];
    const closedB = morphCloseFloat(chArr, sw, sh, rBroad, rBroad);
    const bgBroad = gaussianBlurFloat(closedB, sw, sh, sigmaBroad);
    const closedL = morphCloseFloat(chArr, sw, sh, rLocal, rLocal);
    const bgLocal = gaussianBlurFloat(closedL, sw, sh, sigmaLocal);
    const blended = new Float32Array(sw * sh);
    for (let i = 0; i < sw * sh; i++) {
      blended[i] = 0.65 * bgBroad[i] + 0.35 * bgLocal[i];
    }
    bgChannels.push(resizeLinearFloat(blended, sw, sh, w, h));
  }

  const n = w * h;
  const bgGray = new Float32Array(n);
  const divided = new Float32Array(n * 3);
  const paperVals = [];

  for (let i = 0; i < n; i++) {
    const br = bgChannels[0][i];
    const bg = bgChannels[1][i];
    const bb = bgChannels[2][i];
    bgGray[i] = 0.299 * br + 0.587 * bg + 0.114 * bb;

    const r = (rgba[i * 4] / Math.max(br, 75)) * 255;
    const g = (rgba[i * 4 + 1] / Math.max(bg, 75)) * 255;
    const b = (rgba[i * 4 + 2] / Math.max(bb, 75)) * 255;
    divided[i * 3] = r;
    divided[i * 3 + 1] = g;
    divided[i * 3 + 2] = b;

    if ((i & 3) === 0) {
      const dg = 0.299 * r + 0.587 * g + 0.114 * b;
      if (dg > 140) paperVals.push(dg);
    }
  }

  let scaleWhite = 1.0;
  if (paperVals.length > 60) {
    paperVals.sort((a, b) => a - b);
    const p90 = paperVals[Math.floor(paperVals.length * 0.9)];
    if (p90 >= 210 && p90 < 254) {
      scaleWhite = 255.0 / p90;
    }
  }

  const normalizedRgba = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    normalizedRgba[i * 4] = clamp(Math.round(divided[i * 3] * scaleWhite), 0, 255);
    normalizedRgba[i * 4 + 1] = clamp(Math.round(divided[i * 3 + 1] * scaleWhite), 0, 255);
    normalizedRgba[i * 4 + 2] = clamp(Math.round(divided[i * 3 + 2] * scaleWhite), 0, 255);
    normalizedRgba[i * 4 + 3] = 255;
  }

  return { normalizedRgba, bgGray };
}

/* ---------------- Projection-Profile Auto-Deskew ---------------- */

function rotateRgbaBilinear(rgba, w, h, deg, bgRgb = [255, 255, 255]) {
  const rad = (-deg * Math.PI) / 180;
  const ca = Math.cos(rad);
  const sa = Math.sin(rad);
  const cx = w * 0.5;
  const cy = h * 0.5;
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    const dy = y - cy;
    for (let x = 0; x < w; x++) {
      const dx = x - cx;
      const sx = dx * ca + dy * sa + cx;
      const sy = -dx * sa + dy * ca + cy;
      const dOff = (y * w + x) * 4;
      if (sx < 0 || sx >= w - 1 || sy < 0 || sy >= h - 1) {
        out[dOff] = bgRgb[0];
        out[dOff + 1] = bgRgb[1];
        out[dOff + 2] = bgRgb[2];
        out[dOff + 3] = 255;
        continue;
      }
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const wx = sx - x0;
      const wy = sy - y0;
      const i00 = (y0 * w + x0) * 4;
      const i10 = i00 + 4;
      const i01 = i00 + w * 4;
      const i11 = i01 + 4;
      for (let c = 0; c < 3; c++) {
        const a = rgba[i00 + c] + (rgba[i10 + c] - rgba[i00 + c]) * wx;
        const b = rgba[i01 + c] + (rgba[i11 + c] - rgba[i01 + c]) * wx;
        out[dOff + c] = Math.round(a + (b - a) * wy);
      }
      out[dOff + 3] = 255;
    }
  }
  return out;
}

function deskewDocumentRGBA(croppedRgba, normalizedRgba, bgGray, w, h) {
  if (Math.min(w, h) < 120) {
    return { croppedRgba, normalizedRgba, bgGray, angle: 0 };
  }
  const sw = Math.max(64, Math.floor(w / 2));
  const sh = Math.max(64, Math.floor(h / 2));
  const smallRgba = resizeAreaRGBA(normalizedRgba, w, h, sw, sh);
  const ink = new Float32Array(sw * sh);
  let inkSum = 0;
  const yLo = Math.floor(sh * 0.06);
  const yHi = Math.floor(sh * 0.92);
  const xLo = Math.floor(sw * 0.12);
  const xHi = Math.floor(sw * 0.95);
  for (let y = yLo; y < yHi; y++) {
    for (let x = xLo; x < xHi; x++) {
      const idx = y * sw + x;
      const p = idx * 4;
      const g = 0.299 * smallRgba[p] + 0.587 * smallRgba[p + 1] + 0.114 * smallRgba[p + 2];
      const v = 255 - g;
      if (v >= 45) {
        ink[idx] = v;
        inkSum++;
      }
    }
  }
  if (inkSum < 80) return { croppedRgba, normalizedRgba, bgGray, angle: 0 };

  const rowSums = new Float64Array(sh);
  const scoreAngle = (deg) => {
    rowSums.fill(0);
    const rad = (-deg * Math.PI) / 180;
    const ca = Math.cos(rad);
    const sa = Math.sin(rad);
    const cx = sw * 0.5;
    const cy = sh * 0.5;
    for (let y = yLo; y < yHi; y++) {
      const dy = y - cy;
      for (let x = xLo; x < xHi; x++) {
        const val = ink[y * sw + x];
        if (val === 0) continue;
        const ry = Math.round(-(x - cx) * sa + dy * ca + cy);
        if (ry >= 0 && ry < sh) rowSums[ry] += val;
      }
    }
    let mean = 0;
    for (let y = 0; y < sh; y++) mean += rowSums[y];
    mean /= sh;
    let v = 0;
    for (let y = 0; y < sh; y++) {
      const d = rowSums[y] - mean;
      v += d * d;
    }
    return v / sh;
  };

  const zeroScore = scoreAngle(0);
  let bestAng = 0;
  let bestScore = zeroScore;
  for (let i = 0; i <= 44; i++) {
    const ang = -5.5 + (11.0 * i) / 44;
    if (Math.abs(ang) < 1e-6) continue;
    const sc = scoreAngle(ang);
    if (sc > bestScore) { bestScore = sc; bestAng = ang; }
  }
  for (let i = 0; i <= 12; i++) {
    const ang = bestAng - 0.3 + (0.6 * i) / 12;
    const sc = scoreAngle(ang);
    if (sc > bestScore) { bestScore = sc; bestAng = ang; }
  }
  if (Math.abs(bestAng) < 0.25 || bestScore < zeroScore * 1.03) {
    return { croppedRgba, normalizedRgba, bgGray, angle: 0 };
  }

  return {
    croppedRgba: rotateRgbaBilinear(croppedRgba, w, h, bestAng, [255, 255, 255]),
    normalizedRgba: rotateRgbaBilinear(normalizedRgba, w, h, bestAng, [255, 255, 255]),
    bgGray,
    angle: Math.round(bestAng * 100) / 100,
  };
}

/* ---------------- Two-Stage Curved-Safe Ruled-Line & Spine Cleaner ---------------- */

function suppressRuledLinesWithMeta(rgba, w, h) {
  const n = w * h;
  const gf = rgbaToGrayFloat(rgba, w, h);
  const { chroma } = rgbBytesToLabAb(rgba, w, h);

  const r15Prot = gaussianBlurFloat(gf, w, h, 1.5);
  const darkInk = new Uint8Array(n);
  for (let y = 0; y < h; y++) {
    const r = y * w;
    for (let x = 0; x < w; x++) {
      const i = r + x;
      const ridge15 = r15Prot[i] - gf[i];
      const hCurv = Math.max(
        0.5 * (gf[r + clamp(x - 2, 0, w - 1)] + gf[r + clamp(x + 2, 0, w - 1)]) - gf[i],
        0.5 * (gf[r + clamp(x - 3, 0, w - 1)] + gf[r + clamp(x + 3, 0, w - 1)]) - gf[i]
      );
      darkInk[i] =
        gf[i] <= 200 ||
        (gf[i] <= 220 && (ridge15 >= 7.0 || hCurv >= 7.5)) ||
        chroma[i] >= 12.0
          ? 255
          : 0;
    }
  }
  const protDark = morphRectU8(darkInk, w, h, 2, 2, true);

  // Horizontal 1D matched filter
  const bx = new Float32Array(n);
  boxBlurH(gf, bx, w, h, 8);
  const candH = new Uint8Array(n);
  const segW = Math.max(60, Math.floor(w / 20));
  for (let y = 0; y < h; y++) {
    const r = y * w;
    const a3 = clamp(y - 3, 0, h - 1) * w;
    const b3 = clamp(y + 3, 0, h - 1) * w;
    const a5 = clamp(y - 5, 0, h - 1) * w;
    const b5 = clamp(y + 5, 0, h - 1) * w;
    for (let x = 0; x < w; x++) {
      const i = r + x;
      if (protDark[i] || chroma[i] >= 16 || gf[i] <= 189 || gf[i] >= 249) continue;
      const flank = Math.min(bx[a5 + x], bx[b5 + x]);
      if (flank < 242) continue;
      const ry = Math.max(0.5 * (bx[a3 + x] + bx[b3 + x]) - bx[i], 0.5 * (bx[a5 + x] + bx[b5 + x]) - bx[i]);
      if (ry >= 2.3) candH[i] = 255;
    }
  }
  const bhDet = morphCloseRectU8(candH, w, h, 12, 0);
  const thDet = morphRectU8(bhDet, w, h, 0, 1, true);
  const hlSeg = morphOpenRectU8(thDet, w, h, Math.floor(segW / 2), 0);
  const hlBand = morphRectU8(hlSeg, w, h, 0, 3, true);

  let maxRowCov = 0;
  const minRowCov = w > h * 1.05 ? 0.28 : 0.52;
  const peaks = [];
  for (let y = 0; y < h; y++) {
    const r = y * w;
    let cnt = 0;
    for (let x = 0; x < w; x++) if (hlBand[r + x] > 0) cnt++;
    const cov = cnt / w;
    if (cov > maxRowCov) maxRowCov = cov;
    if (cov >= minRowCov) {
      if (peaks.length === 0 || y - peaks[peaks.length - 1] > 14) peaks.push(y);
    }
  }
  const hasHLines = peaks.length >= 5 || maxRowCov >= 0.65;

  // Vertical 1D matched filter
  const by = new Float32Array(n);
  boxBlurV(gf, by, w, h, 8);
  const candV = new Uint8Array(n);
  const segH = Math.max(60, Math.floor(h / 20));
  for (let y = 0; y < h; y++) {
    const r = y * w;
    for (let x = 0; x < w; x++) {
      const i = r + x;
      if (protDark[i] || chroma[i] >= 16 || gf[i] <= 189 || gf[i] >= 249) continue;
      const l5 = clamp(x - 5, 0, w - 1);
      const r5 = clamp(x + 5, 0, w - 1);
      const flank = Math.min(by[r + l5], by[r + r5]);
      if (flank < 242) continue;
      const l3 = clamp(x - 3, 0, w - 1);
      const r3 = clamp(x + 3, 0, w - 1);
      const rx = Math.max(0.5 * (by[r + l3] + by[r + r3]) - by[i], 0.5 * (by[r + l5] + by[r + r5]) - by[i]);
      if (rx >= 2.3) candV[i] = 255;
    }
  }
  const bvDet = morphCloseRectU8(candV, w, h, 0, 12);
  const tvDet = morphRectU8(bvDet, w, h, 1, 0, true);
  const vlSeg = morphOpenRectU8(tvDet, w, h, 0, Math.floor(segH / 2));
  const vlBand = morphRectU8(vlSeg, w, h, 3, 0, true);

  let maxColCov = 0;
  for (let x = 0; x < w; x++) {
    let cnt = 0;
    for (let y = 0; y < h; y++) if (vlBand[y * w + x] > 0) cnt++;
    const cov = cnt / h;
    if (cov > maxColCov) maxColCov = cov;
  }
  const hasVLines = maxColCov >= 0.50;
  const hasRuledLines = hasHLines || hasVLines;

  const out = new Uint8ClampedArray(rgba);
  if (hasRuledLines) {
    const r15 = gaussianBlurFloat(gf, w, h, 1.5);
    let coreTotal = 0;
    let coreDark = 0;
    for (let i = 0; i < n; i++) {
      if (r15[i] - gf[i] >= 6.0 && hlBand[i] === 0 && vlBand[i] === 0) {
        coreTotal++;
        if (gf[i] < 160 || chroma[i] >= 16) coreDark++;
      }
    }
    const hasDarkPen = coreTotal >= 40 && coreDark / coreTotal >= 0.18;
    if (hasDarkPen) {
      // Full-page curved ruled-line cleaner + gutter-stub extension, while sparing vertical/curved kanji crossings
      const faint = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        faint[i] = gf[i] > 200 && gf[i] < 252 && chroma[i] < 14.5 && protDark[i] === 0 ? 255 : 0;
      }
      const hlOpenRx = Math.max(20, Math.floor(Math.max(42, Math.floor(w / 25)) / 2));
      const vlOpenRy = Math.max(20, Math.floor(Math.max(42, Math.floor(h / 25)) / 2));
      const closedH = morphRectU8(morphCloseRectU8(faint, w, h, 8, 0), w, h, 0, 1, true);
      const hlFull = morphRectU8(morphOpenRectU8(closedH, w, h, hlOpenRx, 0), w, h, 0, 1, true);

      // Catch shorter 20-45px curved ruled-line end-stubs along verified ruled-line rows (e.g. near center spine)
      const hlZone = hasHLines
        ? morphRectU8(hlBand, w, h, Math.max(80, Math.floor(w * 0.09)), 5, true)
        : null;
      let hlStub = null;
      if (hlZone) {
        const stubCand = new Uint8Array(n);
        for (let i = 0; i < n; i++) {
          if (hlZone[i] > 0 && closedH[i] > 0) stubCand[i] = 255;
        }
        hlStub = morphRectU8(morphOpenRectU8(stubCand, w, h, Math.max(9, Math.floor(w / 110)), 0), w, h, 0, 1, true);
      }

      const vl = morphRectU8(
        morphOpenRectU8(morphRectU8(morphCloseRectU8(faint, w, h, 0, 8), w, h, 1, 0, true), w, h, 0, vlOpenRy),
        w, h, 1, 0, true
      );

      for (let y = 0; y < h; y++) {
        const r = y * w;
        const u3 = clamp(y - 3, 0, h - 1) * w;
        const d3 = clamp(y + 3, 0, h - 1) * w;
        const u4 = clamp(y - 4, 0, h - 1) * w;
        const d4 = clamp(y + 4, 0, h - 1) * w;
        for (let x = 0; x < w; x++) {
          const i = r + x;
          const onH = hlFull[i] > 0 || (hlStub !== null && hlStub[i] > 0);
          if ((onH || vl[i] > 0) && protDark[i] === 0) {
            const hCurv =
              0.5 * (gf[r + clamp(x - 2, 0, w - 1)] + gf[r + clamp(x + 2, 0, w - 1)]) - gf[i];
            const hasDarkVertNeighbor =
              Math.min(gf[u3 + x], gf[u4 + x]) < 210 || Math.min(gf[d3 + x], gf[d4 + x]) < 210;
            if (gf[i] <= 218 && (hCurv >= 6.8 || hasDarkVertNeighbor)) {
              continue;
            }
            out[i * 4] = 255;
            out[i * 4 + 1] = 255;
            out[i * 4 + 2] = 255;
          }
        }
      }
    } else {
      // Pure faint-pencil lined notebook: protect crossing faint pencil strokes
      const hl = morphRectU8(hlSeg, w, h, 0, 2, true);
      const vl = hasVLines ? morphRectU8(vlSeg, w, h, 2, 0, true) : new Uint8Array(n);
      const crossInk = new Uint8Array(n);
      for (let y = 0; y < h; y++) {
        const r = y * w;
        for (let x = 0; x < w; x++) {
          const i = r + x;
          const hCurv = 0.5 * (gf[r + clamp(x - 2, 0, w - 1)] + gf[r + clamp(x + 2, 0, w - 1)]) - gf[i];
          crossInk[i] = gf[i] <= 187 || chroma[i] >= 14 || hCurv >= 5.5 ? 255 : 0;
        }
      }
      const protCross = morphRectU8(crossInk, w, h, 2, 2, true);
      for (let i = 0; i < n; i++) {
        if ((hl[i] > 0 || vl[i] > 0) && protCross[i] === 0) {
          out[i * 4] = 255; out[i * 4 + 1] = 255; out[i * 4 + 2] = 255;
        }
      }
    }
  }

  // Angled / partial center binding spine cleanup on open two-page spreads
  if (w > h * 1.05 && w >= 300) {
    const xStart = Math.floor(w * 0.445);
    const xEnd = Math.floor(w * 0.555);
    const gw = xEnd - xStart;
    if (gw >= 10) {
      const cross = new Uint8Array(gw * h);
      for (let y = 0; y < h; y++) {
        for (let dx = 0; dx < gw; dx++) {
          const i = y * w + xStart + dx;
          cross[y * gw + dx] = gf[i] <= 155 || chroma[i] >= 20 ? 255 : 0;
        }
      }
      const hCross = morphRectU8(morphOpenRectU8(cross, gw, h, 6, 0), gw, h, 1, 1, true);

      const nSlices = 8;
      const activeSlices = [];
      const slicePeaks = [];
      for (let s = 0; s < nSlices; s++) {
        const y0 = Math.floor((h * s) / nSlices);
        const y1 = Math.floor((h * (s + 1)) / nSlices);
        const sh = Math.max(1, y1 - y0);
        const counts = new Int32Array(gw);
        for (let y = y0; y < y1; y++) {
          const r = y * w;
          for (let dx = 0; dx < gw; dx++) {
            const i = r + xStart + dx;
            if (gf[i] < 236 && chroma[i] < 20) counts[dx]++;
          }
        }
        let bestDx = 0;
        for (let dx = 1; dx < gw; dx++) if (counts[dx] > counts[bestDx]) bestDx = dx;
        const sorted = Array.from(counts).sort((a, b) => a - b);
        const med = sorted[Math.floor(sorted.length / 2)] || 0;
        const peak = counts[bestDx];
        slicePeaks.push([bestDx, peak]);
        if (peak >= Math.max(Math.floor(0.20 * sh), Math.floor(med * 2.5)) && med < 0.18 * sh) {
          activeSlices.push([s, y0, y1, bestDx]);
        }
      }

      if (activeSlices.length >= 2) {
        const dxs = activeSlices.map((it) => it[3]).sort((a, b) => a - b);
        const medDx = dxs[Math.floor(dxs.length / 2)];
        const tol = Math.max(24, Math.floor(0.025 * w));
        const inliers = activeSlices.filter((it) => Math.abs(it[3] - medDx) <= tol);
        let slope = 0;
        let intercept = medDx;
        if (inliers.length >= 2) {
          // Linear least-squares fit handles up to ~3 deg post-deskew spine tilt smoothly
          let sumS = 0, sumD = 0, sumSS = 0, sumSD = 0;
          for (const [s, , , d] of inliers) {
            sumS += s; sumD += d; sumSS += s * s; sumSD += s * d;
          }
          const m = inliers.length;
          const denom = m * sumSS - sumS * sumS;
          if (Math.abs(denom) > 1e-6) {
            slope = (m * sumSD - sumS * sumD) / denom;
            intercept = (sumD - slope * sumS) / m;
          }
        }
        for (let s = 0; s < nSlices; s++) {
          const y0 = Math.floor((h * s) / nSlices);
          const y1 = Math.floor((h * (s + 1)) / nSlices);
          const sh = Math.max(1, y1 - y0);
          const predDx = slope * s + intercept;
          const [candDx, candPeak] = slicePeaks[s];
          if (Math.abs(candDx - predDx) > 14 || candPeak < Math.max(4, Math.floor(0.10 * sh))) {
            continue;
          }
          const sx = clamp(xStart + candDx, 0, w - 1);
          const bx0 = Math.max(0, sx - 6);
          const bx1 = Math.min(w, sx + 7);
          const lumFloor = s === 0 ? 60 : 125;
          for (let y = y0; y < y1; y++) {
            for (let x = bx0; x < bx1; x++) {
              const i = y * w + x;
              const gdx = x - xStart;
              if (gf[i] >= lumFloor && chroma[i] < 18 && (gdx < 0 || gdx >= gw || hCross[y * gw + gdx] === 0)) {
                out[i * 4] = 255; out[i * 4 + 1] = 255; out[i * 4 + 2] = 255;
              }
            }
          }
        }
      } else {
        const counts = new Int32Array(gw);
        for (let y = 0; y < h; y++) {
          const r = y * w;
          for (let dx = 0; dx < gw; dx++) {
            const i = r + xStart + dx;
            if (gf[i] < 236 && chroma[i] < 20) counts[dx]++;
          }
        }
        let bestDx = 0;
        for (let dx = 1; dx < gw; dx++) if (counts[dx] > counts[bestDx]) bestDx = dx;
        const sorted = Array.from(counts).sort((a, b) => a - b);
        const med = sorted[Math.floor(sorted.length / 2)] || 0;
        const peak = counts[bestDx];
        if (peak >= Math.max(Math.floor(0.14 * h), Math.floor(med * 2.5)) && med < 0.16 * h) {
          const sx = xStart + bestDx;
          let topCnt = 0;
          let botCnt = 0;
          for (let y = 0; y < Math.floor(h * 0.2); y++) {
            for (let x = Math.max(0, sx - 2); x <= Math.min(w - 1, sx + 2); x++) {
              const i = y * w + x;
              if (gf[i] < 236 && chroma[i] < 20) topCnt++;
            }
          }
          for (let y = Math.floor(h * 0.8); y < h; y++) {
            for (let x = Math.max(0, sx - 2); x <= Math.min(w - 1, sx + 2); x++) {
              const i = y * w + x;
              if (gf[i] < 236 && chroma[i] < 20) botCnt++;
            }
          }
          if (topCnt >= 6 && botCnt >= 6) {
            const bx0 = Math.max(0, sx - 10);
            const bx1 = Math.min(w, sx + 11);
            for (let y = 0; y < h; y++) {
              for (let x = bx0; x < bx1; x++) {
                const i = y * w + x;
                const gdx = x - xStart;
                if (chroma[i] < 20 && (gdx < 0 || gdx >= gw || hCross[y * gw + gdx] === 0)) {
                  out[i * 4] = 255; out[i * 4 + 1] = 255; out[i * 4 + 2] = 255;
                }
              }
            }
          }
        }
      }
    }
  }

  return { rgba: out, hasRuledLines };
}

/* ---------------- Ink Extraction & Layer Clustering ---------------- */

function hysteresisFromFlags(flags, strongBit, weakBit, w, h, outMask) {
  const n = w * h;
  let qCap = 131072;
  let queue = new Int32Array(qCap);
  let qTail = 0;

  for (let i = 0; i < n; i++) {
    if ((flags[i] & strongBit) && outMask[i] === 0) {
      outMask[i] = 255;
      if (qTail >= qCap) {
        const nextQ = new Int32Array(qCap * 2);
        nextQ.set(queue);
        queue = nextQ;
        qCap *= 2;
      }
      queue[qTail++] = i;
    }
  }

  let qHead = 0;
  const bothMask = strongBit | weakBit;
  while (qHead < qTail) {
    const cur = queue[qHead++];
    const y = (cur / w) | 0;
    const x = cur - y * w;
    const yLo = y > 0 ? -1 : 0;
    const yHi = y + 1 < h ? 1 : 0;
    const xLo = x > 0 ? -1 : 0;
    const xHi = x + 1 < w ? 1 : 0;
    for (let dy = yLo; dy <= yHi; dy++) {
      const row = (y + dy) * w;
      for (let dx = xLo; dx <= xHi; dx++) {
        if (dx === 0 && dy === 0) continue;
        const ni = row + x + dx;
        if (outMask[ni] === 0 && (flags[ni] & bothMask) !== 0) {
          outMask[ni] = 255;
          if (qTail >= qCap) {
            const nextQ = new Int32Array(qCap * 2);
            nextQ.set(queue);
            queue = nextQ;
            qCap *= 2;
          }
          queue[qTail++] = ni;
        }
      }
    }
  }
}

function cleanCombinedComponents(hiMask, hiFlags, w, h, hiScale, cleanMargins, minSpecklePx, bitCore172) {
  const cc = connectedComponentsWithStats(hiMask, w, h);
  if (cc.numLabels <= 1) return cc;

  const hasCore = new Uint8Array(cc.numLabels);
  for (let i = 0; i < w * h; i++) {
    const lbl = cc.labels[i];
    if (lbl > 0 && (hiFlags[i] & bitCore172) !== 0) hasCore[lbl] = 1;
  }

  const tinyLim = 9 * hiScale * hiScale;
  const totalArea = w * h;
  const margin = 3 * hiScale;
  const clipMargin = 2 * hiScale;
  const isLandscape = w > Math.floor(h * 1.05);
  const drop = new Uint8Array(cc.numLabels);

  for (let cid = 1; cid < cc.numLabels; cid++) {
    const area = cc.areas[cid];
    if (area < tinyLim && !hasCore[cid]) { drop[cid] = 1; continue; }
    if (minSpecklePx > 1 && area < minSpecklePx) { drop[cid] = 1; continue; }
    if (!cleanMargins) continue;

    const x0 = cc.minX[cid];
    const y0 = cc.minY[cid];
    const x1 = cc.maxX[cid] + 1;
    const y1 = cc.maxY[cid] + 1;
    const bw = x1 - x0;
    const bh = y1 - y0;
    const cx = cc.sumX[cid] / Math.max(1, area);
    const cy = cc.sumY[cid] / Math.max(1, area);

    if (y0 >= Math.floor(0.905 * h) && bw >= Math.floor(0.35 * w) && bh <= Math.floor(0.095 * h)) {
      drop[cid] = 1; continue;
    }
    if (
      y0 >= Math.floor(0.922 * h) &&
      ((bw >= Math.floor(0.11 * w) && bh <= Math.floor(0.08 * h)) ||
        (bw >= Math.floor(0.035 * w) && bw >= 2.2 * bh && bh <= Math.floor(0.055 * h)) ||
        (y0 >= Math.floor(0.938 * h) && bh <= Math.floor(0.035 * h) && area < 600 * hiScale * hiScale) ||
        (y0 >= Math.floor(0.945 * h) && bw >= 1.4 * bh && (bw >= Math.floor(0.025 * w) || area >= 140 * hiScale * hiScale)))
    ) {
      drop[cid] = 1; continue;
    }
    if (
      y0 >= Math.floor(0.885 * h) &&
      ((bw >= Math.floor(0.10 * w) && bh <= Math.floor(0.032 * h) && (area / Math.max(1, bw)) <= 4.0 * hiScale) ||
        (y0 >= Math.floor(0.895 * h) && bw >= Math.floor(0.022 * w) && bw >= 5.5 * bh && bh <= 5 * hiScale))
    ) {
      drop[cid] = 1; continue;
    }
    if (y1 <= Math.floor(0.08 * h) && bw >= Math.floor(0.35 * w) && bh <= Math.floor(0.085 * h)) {
      drop[cid] = 1; continue;
    }
    if (
      y1 <= Math.floor(0.068 * h) &&
      ((bw >= Math.floor(0.11 * w) && bh <= Math.floor(0.068 * h)) ||
        (bw >= Math.floor(0.04 * w) && bw >= 2.5 * bh))
    ) {
      drop[cid] = 1; continue;
    }
    if ((x1 <= Math.floor(0.06 * w) || x0 >= Math.floor(0.94 * w)) && bh >= Math.floor(0.35 * h) && bw <= Math.floor(0.07 * w)) {
      drop[cid] = 1; continue;
    }
    if (
      isLandscape &&
      ((cx >= 0.465 * w && cx <= 0.535 * w && bh >= Math.floor(0.11 * h) && bw <= Math.floor(0.022 * w) && bh >= 6.5 * bw) ||
        (x0 >= Math.floor(0.435 * w) && x1 <= Math.floor(0.545 * w) && bh >= Math.floor(0.12 * h) && bw <= Math.floor(0.06 * w) && (area / Math.max(1, bh)) <= 20 * hiScale) ||
        (!hasCore[cid] && x0 >= Math.floor(0.43 * w) && x1 <= Math.floor(0.57 * w) && bw >= 3.2 * bh && bh <= 5 * hiScale && bw <= Math.floor(0.045 * w)))
    ) {
      drop[cid] = 1; continue;
    }

    const touchesTop = y0 <= margin;
    const touchesBot = y1 >= h - margin;
    const touchesLeft = x0 <= margin;
    const touchesRight = x1 >= w - margin;
    if (!touchesTop && !touchesBot && !touchesLeft && !touchesRight) continue;

    if ((touchesTop || touchesBot) && bw > 0.08 * w && bh < 0.08 * h) { drop[cid] = 1; continue; }
    if ((touchesLeft || touchesRight) && bh > 0.08 * h && bw < 0.08 * w) { drop[cid] = 1; continue; }

    const clipped = x0 <= clipMargin || y0 <= clipMargin || x1 >= w - clipMargin || y1 >= h - clipMargin;
    const outer = cx < 0.035 * w || cx > 0.965 * w || cy < 0.035 * h || cy > 0.965 * h;
    if (clipped && outer && area < totalArea * 0.04) { drop[cid] = 1; continue; }
  }

  for (let i = 0; i < w * h; i++) {
    const lbl = cc.labels[i];
    if (lbl > 0 && drop[lbl]) {
      hiMask[i] = 0;
      cc.labels[i] = 0;
    }
  }
  for (let cid = 1; cid < cc.numLabels; cid++) {
    if (drop[cid]) cc.areas[cid] = 0;
  }
  return cc;
}

function enhanceChromaticRgb(r, g, b) {
  const rf = r / 255;
  const gf = g / 255;
  const bf = b / 255;
  const mx = Math.max(rf, gf, bf);
  const mn = Math.min(rf, gf, bf);
  const df = mx - mn;
  if (df < 1e-5 || mx < 1e-5) return [r, g, b];
  const s = df / mx;
  const v = mx;
  if (s < 0.14) return [r, g, b];

  let hDeg;
  if (mx === rf) hDeg = ((60 * ((gf - bf) / df)) % 360 + 360) % 360;
  else if (mx === gf) hDeg = 60 * ((bf - rf) / df + 2);
  else hDeg = 60 * ((rf - gf) / df + 4);

  const sNew = Math.max(s, Math.min(0.88, 0.50 + s * 0.62));
  let vNew = Math.min(v, 0.85);
  if (hDeg >= 24 && hDeg <= 66 && v > 0.82) {
    hDeg = clamp(hDeg - 7.0, 24.0, 46.0);
    vNew = Math.min(vNew, 0.84);
  }

  const cVal = vNew * sNew;
  const xVal = cVal * (1 - Math.abs(((hDeg / 60) % 2) - 1));
  const mVal = vNew - cVal;
  let rp = 0, gp = 0, bp = 0;
  if (hDeg < 60) { rp = cVal; gp = xVal; }
  else if (hDeg < 120) { rp = xVal; gp = cVal; }
  else if (hDeg < 180) { gp = cVal; bp = xVal; }
  else if (hDeg < 240) { gp = xVal; bp = cVal; }
  else if (hDeg < 300) { rp = xVal; bp = cVal; }
  else { rp = cVal; bp = xVal; }
  return [
    clamp(Math.round((rp + mVal) * 255), 0, 255),
    clamp(Math.round((gp + mVal) * 255), 0, 255),
    clamp(Math.round((bp + mVal) * 255), 0, 255),
  ];
}

function smoothHiContoursPreserveDots(mask, w, h, hiScale) {
  if (hiScale < 2) return mask;
  const cc = connectedComponentsWithStats(mask, w, h);
  if (cc.numLabels <= 1) return mask;

  const thresh = 32 * hiScale;
  const fineMask = new Uint8Array(w * h);
  const largeMask = new Uint8Array(w * h);
  let anyFine = false;
  let anyLarge = false;
  for (let i = 0; i < w * h; i++) {
    const lbl = cc.labels[i];
    if (lbl === 0) continue;
    const bw = cc.maxX[lbl] - cc.minX[lbl] + 1;
    const bh = cc.maxY[lbl] - cc.minY[lbl] + 1;
    if (Math.max(bw, bh) > thresh) {
      largeMask[i] = 255;
      anyLarge = true;
    } else {
      fineMask[i] = 255;
      anyFine = true;
    }
  }

  const out = new Uint8Array(w * h);
  if (anyFine) {
    const f = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) f[i] = fineMask[i];
    const blur = gaussianBlurFloat(f, w, h, 0.55);
    const hasSmoothed = new Uint8Array(cc.numLabels);
    for (let i = 0; i < w * h; i++) {
      if (fineMask[i] > 0 && blur[i] >= 122) {
        out[i] = 255;
        hasSmoothed[cc.labels[i]] = 1;
      } else if (blur[i] >= 132) {
        out[i] = 255;
      }
    }
    // Restore tiny vanished dots & 1-hi-px bridges so fine characters never split
    for (let y = 1; y < h - 1; y++) {
      const r = y * w;
      for (let x = 1; x < w - 1; x++) {
        const i = r + x;
        if (fineMask[i] === 0 || out[i] > 0) continue;
        const lbl = cc.labels[i];
        const thinBridge = (!fineMask[i - w] && !fineMask[i + w]) || (!fineMask[i - 1] && !fineMask[i + 1]);
        if (!hasSmoothed[lbl] || thinBridge) out[i] = 255;
      }
    }
  }

  if (anyLarge) {
    const fL = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) fL[i] = largeMask[i];
    const blurL = gaussianBlurFloat(fL, w, h, 0.44 * hiScale);
    const core = morphRectU8(largeMask, w, h, 1, 1, false);
    for (let y = 1; y < h - 1; y++) {
      const r = y * w;
      for (let x = 1; x < w - 1; x++) {
        const i = r + x;
        if (blurL[i] >= 128 || core[i] > 0) {
          out[i] = 255;
        } else if (largeMask[i] > 0) {
          // Guard 1px thin circuit wires attached to boxes so they never snap!
          const thinBridge = (!largeMask[i - w] && !largeMask[i + w]) || (!largeMask[i - 1] && !largeMask[i + 1]);
          if (thinBridge) out[i] = 255;
        }
      }
    }
  }
  return out;
}

function clusterHueAndBuildLayers(
  normalizedRgba,
  inkMask1x,
  hiMask,
  hiFlags,
  bitChroma,
  da1x,
  db1x,
  chroma1x,
  w,
  h,
  hiW,
  hiH,
  hiScale,
  options,
  precomputedCc = null
) {
  const ys = [];
  const xs = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (inkMask1x[y * w + x] > 0) { ys.push(y); xs.push(x); }
    }
  }
  if (ys.length === 0) return [];

  let chromaCnt = 0;
  for (let k = 0; k < ys.length; k++) {
    if (chroma1x[ys[k] * w + xs[k]] >= 14.5) chromaCnt++;
  }
  const chromaFrac = chromaCnt / ys.length;

  if (options.colorMode === "monochrome" || (chromaFrac < 0.0035 && chromaCnt < 75)) {
    let hexCol = "#111827";
    if (options.colorMode === "monochrome") {
      const [mr, mg, mb] = hexToRgb(options.monoColor);
      hexCol = rgbToHex(mr, mg, mb);
    }
    return [{ color: hexCol, mask: hiMask, cc: precomputedCc }];
  }

  // Separate neutral vs chromatic ink (luminance-aware so dark black ink aberration never splits into false navy)
  const neutralIdx = [];
  const coreChromaIdx = [];
  for (let k = 0; k < ys.length; k++) {
    const idx = ys[k] * w + xs[k];
    const c = chroma1x[idx];
    const p = idx * 4;
    const lum1x = 0.299 * normalizedRgba[p] + 0.587 * normalizedRgba[p + 1] + 0.114 * normalizedRgba[p + 2];
    const minChForColor = lum1x < 95 ? 24.0 : lum1x < 140 ? 18.0 : 15.0;
    if (c < minChForColor - 1.5) neutralIdx.push(idx);
    if (c >= minChForColor) coreChromaIdx.push(idx);
  }
  if (coreChromaIdx.length < 12) {
    coreChromaIdx.length = 0;
    for (let k = 0; k < ys.length; k++) {
      const idx = ys[k] * w + xs[k];
      const p = idx * 4;
      const lum1x = 0.299 * normalizedRgba[p] + 0.587 * normalizedRgba[p + 1] + 0.114 * normalizedRgba[p + 2];
      if (chroma1x[idx] >= (lum1x < 105 ? 21.0 : 11.5)) coreChromaIdx.push(idx);
    }
  }

  const hasNeutral = neutralIdx.length >= Math.max(10, Math.floor(ys.length * 0.005));
  const maxTotal = clamp(Math.round(options.maxColors || 5), 2, 8);
  const kChromaMax = Math.max(1, maxTotal - (hasNeutral ? 1 : 0));

  const survivingUnits = [];
  const survivingHex = [];

  if (coreChromaIdx.length > 0) {
    const units = coreChromaIdx.map((idx) => {
      const ch = Math.max(chroma1x[idx], 1e-4);
      return [da1x[idx] / ch, db1x[idx] / ch];
    });
    const kTarget = Math.min(kChromaMax, units.length);
    const centers = [];
    // Deterministic farthest-first seed init (K-means++ style)
    centers.push([...units[0]]);
    while (centers.length < kTarget) {
      let bestI = 0;
      let bestD = -1;
      for (let i = 0; i < units.length; i += Math.max(1, Math.floor(units.length / 400))) {
        let minDot = 1;
        for (const c of centers) {
          const d = 1 - (units[i][0] * c[0] + units[i][1] * c[1]);
          if (d < minDot) minDot = d;
        }
        if (minDot > bestD) { bestD = minDot; bestI = i; }
      }
      centers.push([...units[bestI]]);
    }

    const assign = new Int32Array(units.length);
    for (let it = 0; it < 12; it++) {
      const sums = centers.map(() => [0, 0, 0]);
      for (let i = 0; i < units.length; i++) {
        let bestC = 0;
        let bestDot = -2;
        for (let c = 0; c < kTarget; c++) {
          const dot = units[i][0] * centers[c][0] + units[i][1] * centers[c][1];
          if (dot > bestDot) { bestDot = dot; bestC = c; }
        }
        assign[i] = bestC;
        sums[bestC][0] += units[i][0];
        sums[bestC][1] += units[i][1];
        sums[bestC][2]++;
      }
      for (let c = 0; c < kTarget; c++) {
        const len = Math.hypot(sums[c][0], sums[c][1]);
        if (len > 1e-6) {
          centers[c][0] = sums[c][0] / len;
          centers[c][1] = sums[c][1] / len;
        }
      }
    }

    let active = [...new Set(assign)];
    const cosThresh = Math.cos((28 * Math.PI) / 180);
    let merged = true;
    while (merged && active.length > 1) {
      merged = false;
      let bestPair = null;
      let bestCos = cosThresh;
      for (let i = 0; i < active.length; i++) {
        for (let j = i + 1; j < active.length; j++) {
          const ci = active[i];
          const cj = active[j];
          const cv = centers[ci][0] * centers[cj][0] + centers[ci][1] * centers[cj][1];
          if (cv > bestCos) { bestCos = cv; bestPair = [ci, cj]; }
        }
      }
      if (bestPair) {
        const [ci, cj] = bestPair;
        let ni = 0, nj = 0;
        for (let k = 0; k < assign.length; k++) {
          if (assign[k] === ci) ni++;
          else if (assign[k] === cj) { nj++; assign[k] = ci; }
        }
        const bx = centers[ci][0] * ni + centers[cj][0] * nj;
        const by = centers[ci][1] * ni + centers[cj][1] * nj;
        const nrm = Math.hypot(bx, by);
        if (nrm > 1e-6) centers[ci] = [bx / nrm, by / nrm];
        active = active.filter((c) => c !== cj);
        merged = true;
      }
    }

    const minClusterPx = Math.max(12, Math.floor(units.length * 0.004));
    const counts = new Map();
    for (const c of active) counts.set(c, 0);
    for (let k = 0; k < assign.length; k++) counts.set(assign[k], (counts.get(assign[k]) || 0) + 1);
    let surviving = active.filter((c) => (counts.get(c) || 0) >= minClusterPx);
    if (surviving.length === 0) surviving = [active[0]];

    for (const cid of surviving) {
      const chVals = [];
      const pxIndices = [];
      for (let k = 0; k < assign.length; k++) {
        if (assign[k] === cid) {
          const idx = coreChromaIdx[k];
          chVals.push(chroma1x[idx]);
          pxIndices.push(idx);
        }
      }
      const chSorted = chVals.slice().sort((a, b) => a - b);
      const medCh = chSorted[Math.floor(chSorted.length * 0.5)] || 0;
      const rs = [], gs = [], bs = [];
      for (let k = 0; k < pxIndices.length; k++) {
        if (chVals[k] >= medCh) {
          const p = pxIndices[k] * 4;
          rs.push(normalizedRgba[p]);
          gs.push(normalizedRgba[p + 1]);
          bs.push(normalizedRgba[p + 2]);
        }
      }
      rs.sort((a, b) => a - b); gs.sort((a, b) => a - b); bs.sort((a, b) => a - b);
      const m = Math.floor(rs.length / 2);
      const rawR = rs[m] ?? 30;
      const rawG = gs[m] ?? 30;
      const rawB = bs[m] ?? 30;
      const rawLum = 0.299 * rawR + 0.587 * rawG + 0.114 * rawB;
      // Drop dark near-black camera chromatic-aberration clusters so black text stays unified
      if (hasNeutral && rawLum < 75 && Math.max(rawR, rawG, rawB) < 112 && medCh < 28) {
        continue;
      }
      const [er, eg, eb] = enhanceChromaticRgb(rawR, rawG, rawB);
      survivingUnits.push(centers[cid]);
      survivingHex.push(rgbToHex(er, eg, eb));
    }
  }

  if (survivingUnits.length === 0) {
    let hexCol = "#111827";
    if (options.colorMode === "monochrome") {
      const [mr, mg, mb] = hexToRgb(options.monoColor);
      hexCol = rgbToHex(mr, mg, mb);
    }
    return [{ color: hexCol, mask: hiMask, cc: precomputedCc }];
  }

  const layersMeta = [];
  const nHi = hiW * hiH;

  // Component-level chroma coherence prevents 1px dark edge crumbs on small colored kanji
  const isChromaPixel = new Uint8Array(nHi);
  for (let i = 0; i < nHi; i++) {
    if (hiMask[i] > 0 && (hiFlags[i] & bitChroma) !== 0) isChromaPixel[i] = 1;
  }
  if (precomputedCc && precomputedCc.numLabels > 1 && survivingUnits.length > 0) {
    const compTot = new Int32Array(precomputedCc.numLabels);
    const compChr = new Int32Array(precomputedCc.numLabels);
    for (let i = 0; i < nHi; i++) {
      const lbl = precomputedCc.labels[i];
      if (lbl > 0) {
        compTot[lbl]++;
        if (isChromaPixel[i]) compChr[lbl]++;
      }
    }
    const promoteComp = new Uint8Array(precomputedCc.numLabels);
    for (let cid = 1; cid < precomputedCc.numLabels; cid++) {
      if (compTot[cid] > 0 && compChr[cid] / compTot[cid] >= 0.28) {
        promoteComp[cid] = 1;
      }
    }
    for (let i = 0; i < nHi; i++) {
      const lbl = precomputedCc.labels[i];
      if (lbl > 0 && promoteComp[lbl]) isChromaPixel[i] = 1;
    }
  }

  if (hasNeutral) {
    const neutHiRaw = new Uint8Array(nHi);
    let cntN = 0;
    for (let i = 0; i < nHi; i++) {
      if (hiMask[i] > 0 && isChromaPixel[i] === 0) { neutHiRaw[i] = 255; cntN++; }
    }
    if (cntN > 0) {
      layersMeta.push({ lum: 0, negCnt: -cntN, color: "#111827", mask: neutHiRaw });
    }
  }

  if (survivingUnits.length > 0) {
    const rawLayers = survivingHex.map(() => new Uint8Array(nHi));
    const counts = new Int32Array(survivingHex.length);
    const invS = 1.0 / hiScale;
    for (let hy = 0; hy < hiH; hy++) {
      const ny = Math.min(h - 1, Math.floor(hy * invS));
      const row1x = ny * w;
      const rowHi = hy * hiW;
      for (let hx = 0; hx < hiW; hx++) {
        const i = rowHi + hx;
        if (hiMask[i] === 0) continue;
        if (hasNeutral && isChromaPixel[i] === 0) continue;
        const nx = Math.min(w - 1, Math.floor(hx * invS));
        const idx1 = row1x + nx;
        const a = da1x[idx1];
        const b = db1x[idx1];
        let bestK = 0;
        let bestDot = -1e9;
        for (let k = 0; k < survivingUnits.length; k++) {
          const dot = a * survivingUnits[k][0] + b * survivingUnits[k][1];
          if (dot > bestDot) { bestDot = dot; bestK = k; }
        }
        rawLayers[bestK][i] = 255;
        counts[bestK]++;
      }
    }
    for (let k = 0; k < survivingHex.length; k++) {
      if (counts[k] === 0) continue;
      const [r, g, b] = hexToRgb(survivingHex[k]);
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      layersMeta.push({
        lum,
        negCnt: -counts[k],
        color: survivingHex[k],
        mask: rawLayers[k],
      });
    }
  }

  layersMeta.sort((a, b) => (a.lum !== b.lum ? a.lum - b.lum : a.negCnt - b.negCnt));
  // Lighter chromatic layers first, crisp dark ink last
  return layersMeta.reverse().map((l) => ({ color: l.color, mask: l.mask, cc: l.cc || null }));
}

/* ---------------- Vectorizer 1: Sub-Pixel Marching Squares + Corner-Pinned Cubic Bezier ---------------- */

function extractComponentLoops(localMask, pw, ph, ox, oy, hiScale, smoothing) {
  // Size-adaptive local smoothing: delicate on small glyphs, silky on large shapes, keeping 1px wires unbroken
  const n = pw * ph;
  const rawF = new Float32Array(n);
  for (let i = 0; i < n; i++) rawF[i] = localMask[i] ? 255 : 0;
  const isLarge = Math.max(pw, ph) > 32 * hiScale;
  const sigma = isLarge ? 0.44 * hiScale : (smoothing >= 2.0 ? 0.60 : 0.48);
  const field = gaussianBlurFloat(rawF, pw, ph, sigma);

  for (let y = 1; y < ph - 1; y++) {
    const r = y * pw;
    for (let x = 1; x < pw - 1; x++) {
      const i = r + x;
      if (!localMask[i]) {
        // Guard tiny 1-2 hi-px white counters & inter-stroke gaps from closing under Gaussian blur
        if (field[i] > 114) {
          const gapH = localMask[i - pw] && localMask[i + pw];
          const gapV = localMask[i - 1] && localMask[i + 1];
          const openCore = !localMask[i - pw] && !localMask[i + pw] && !localMask[i - 1] && !localMask[i + 1];
          if (gapH || gapV || openCore) {
            field[i] = 112;
          }
        }
        continue;
      }
      if (field[i] >= 136) continue;
      const thinH = !localMask[i - pw] && !localMask[i + pw];
      const thinV = !localMask[i - 1] && !localMask[i + 1];
      const allOrtho = localMask[i - pw] && localMask[i + pw] && localMask[i - 1] && localMask[i + 1];
      if (thinH || thinV || allOrtho) {
        field[i] = 140;
      }
    }
  }

  const iso = 127.5;
  const nextEdge = new Map();
  const edgePt = new Map();
  const lerpT = (va, vb) => clamp((iso - va) / (vb - va || 1e-6), 0.03, 0.97);

  for (let cy = 0; cy < ph - 1; cy++) {
    const r0 = cy * pw;
    const r1 = r0 + pw;
    for (let cx = 0; cx < pw - 1; cx++) {
      const v0 = field[r0 + cx];
      const v1 = field[r0 + cx + 1];
      const v2 = field[r1 + cx + 1];
      const v3 = field[r1 + cx];
      const code =
        (v0 >= iso ? 8 : 0) |
        (v1 >= iso ? 4 : 0) |
        (v2 >= iso ? 2 : 0) |
        (v3 >= iso ? 1 : 0);
      if (code === 0 || code === 15) continue;

      const eTop = (cy * pw + cx) * 2;
      const eLeft = eTop + 1;
      const eRight = (cy * pw + cx + 1) * 2 + 1;
      const eBot = ((cy + 1) * pw + cx) * 2;

      const getPt = (eid) => {
        const existing = edgePt.get(eid);
        if (existing) return existing;
        let pt;
        if (eid === eTop) pt = [ox + cx + 0.5 + lerpT(v0, v1), oy + cy + 0.5];
        else if (eid === eRight) pt = [ox + cx + 1.5, oy + cy + 0.5 + lerpT(v1, v2)];
        else if (eid === eBot) pt = [ox + cx + 0.5 + lerpT(v3, v2), oy + cy + 1.5];
        else pt = [ox + cx + 0.5, oy + cy + 0.5 + lerpT(v0, v3)];
        edgePt.set(eid, pt);
        return pt;
      };

      const addSeg = (ea, eb) => {
        getPt(ea);
        getPt(eb);
        nextEdge.set(ea, eb);
      };

      switch (code) {
        case 1: addSeg(eBot, eLeft); break;
        case 2: addSeg(eRight, eBot); break;
        case 3: addSeg(eRight, eLeft); break;
        case 4: addSeg(eTop, eRight); break;
        case 5: {
          const vc = 0.25 * (v0 + v1 + v2 + v3);
          if (vc >= iso) { addSeg(eTop, eLeft); addSeg(eBot, eRight); }
          else { addSeg(eTop, eRight); addSeg(eBot, eLeft); }
          break;
        }
        case 6: addSeg(eTop, eBot); break;
        case 7: addSeg(eTop, eLeft); break;
        case 8: addSeg(eLeft, eTop); break;
        case 9: addSeg(eBot, eTop); break;
        case 10: {
          const vc = 0.25 * (v0 + v1 + v2 + v3);
          if (vc >= iso) { addSeg(eLeft, eBot); addSeg(eRight, eTop); }
          else { addSeg(eLeft, eTop); addSeg(eRight, eBot); }
          break;
        }
        case 11: addSeg(eRight, eTop); break;
        case 12: addSeg(eLeft, eRight); break;
        case 13: addSeg(eBot, eRight); break;
        case 14: addSeg(eLeft, eBot); break;
      }
    }
  }

  const loops = [];
  const visited = new Set();
  for (const startEdge of nextEdge.keys()) {
    if (visited.has(startEdge)) continue;
    const loop = [];
    let cur = startEdge;
    let safety = 0;
    const maxSteps = nextEdge.size + 4;
    while (cur !== undefined && !visited.has(cur) && safety++ < maxSteps) {
      visited.add(cur);
      const pt = edgePt.get(cur);
      if (pt) loop.push(pt);
      cur = nextEdge.get(cur);
    }
    if (loop.length >= 4 && cur === startEdge) {
      loops.push(loop);
    }
  }
  return loops;
}

function rdpOpenRange(arr, eps) {
  if (arr.length <= 2) return arr;
  const first = arr[0];
  const last = arr[arr.length - 1];
  const dx = last[0] - first[0];
  const dy = last[1] - first[1];
  const len = Math.hypot(dx, dy);
  let maxD = -1;
  let idx = 0;
  for (let i = 1; i < arr.length - 1; i++) {
    const p = arr[i];
    const d =
      len < 1e-6
        ? Math.hypot(p[0] - first[0], p[1] - first[1])
        : Math.abs(dy * p[0] - dx * p[1] + last[0] * first[1] - last[1] * first[0]) / len;
    if (d > maxD) { maxD = d; idx = i; }
  }
  if (maxD > eps) {
    const l = rdpOpenRange(arr.slice(0, idx + 1), eps);
    const r = rdpOpenRange(arr.slice(idx), eps);
    return l.slice(0, -1).concat(r);
  }
  return [first, last];
}

function taubinAndSimplifyLoop(rawPts, hiScale, smoothing) {
  // 1. Prune micro-collinear vertices without collapsing tiny stroke ends
  const pts = [];
  const nRaw = rawPts.length;
  for (let i = 0; i < nRaw; i++) {
    const prev = rawPts[(i - 1 + nRaw) % nRaw];
    const cur = rawPts[i];
    const nxt = rawPts[(i + 1) % nRaw];
    const dx = nxt[0] - prev[0];
    const dy = nxt[1] - prev[1];
    const l = Math.hypot(dx, dy);
    const perp = l > 1e-6 ? Math.abs(dy * cur[0] - dx * cur[1] + nxt[0] * prev[1] - nxt[1] * prev[0]) / l : 0;
    if (perp > 0.025) pts.push(cur);
  }
  if (pts.length < 3) return [];

  // 2. Multi-step chord angle corner detection (captures sharp corners reliably on dense sub-pixel loops)
  const n = pts.length;
  const isCorner = new Uint8Array(n);
  const kStep = Math.min(3, Math.max(1, Math.floor(n / 10)));
  if (n >= 6) {
    const turnScore = new Float32Array(n).fill(1);
    for (let i = 0; i < n; i++) {
      const p0 = pts[(i - kStep + n) % n];
      const p1 = pts[i];
      const p2 = pts[(i + kStep) % n];
      const v1x = p1[0] - p0[0], v1y = p1[1] - p0[1];
      const v2x = p2[0] - p1[0], v2y = p2[1] - p1[1];
      const l1 = Math.hypot(v1x, v1y);
      const l2 = Math.hypot(v2x, v2y);
      if (l1 >= 0.65 * hiScale && l2 >= 0.65 * hiScale) {
        turnScore[i] = (v1x * v2x + v1y * v2y) / (l1 * l2);
      }
    }
    for (let i = 0; i < n; i++) {
      const sc = turnScore[i];
      if (sc < 0.64 && sc <= turnScore[(i - 1 + n) % n] && sc <= turnScore[(i + 1) % n]) {
        isCorner[i] = 1;
      }
    }
  }

  // 3. Corner-pinned micro Taubin smoothing (silky edges, zero shrinkage, zero blobbiness)
  let cur = pts.map((p) => [p[0], p[1]]);
  const passes = smoothing >= 1.8 ? 2 : 1;
  for (let p = 0; p < passes; p++) {
    for (const lam of [0.34, -0.35]) {
      cur = cur.map((pt, i) => {
        if (isCorner[i]) return pt;
        const a = cur[(i - 1 + n) % n];
        const b = cur[(i + 1) % n];
        return [
          pt[0] + lam * (0.5 * (a[0] + b[0]) - pt[0]),
          pt[1] + lam * (0.5 * (a[1] + b[1]) - pt[1]),
        ];
      });
    }
  }

  // 4. Split at pinned corners so sharp vertices survive ultra-fine RDP simplification intact
  const cornerIdx = [];
  for (let i = 0; i < n; i++) if (isCorner[i]) cornerIdx.push(i);
  const eps = Math.max(0.14, (0.095 + smoothing * 0.06) * hiScale);

  let outPts;
  if (cornerIdx.length >= 2) {
    outPts = [];
    for (let c = 0; c < cornerIdx.length; c++) {
      const i0 = cornerIdx[c];
      const i1 = cornerIdx[(c + 1) % cornerIdx.length];
      const chain = [];
      let k = i0;
      while (true) {
        chain.push(cur[k]);
        if (k === i1) break;
        k = (k + 1) % n;
      }
      const simpSeg = rdpOpenRange(chain, eps);
      for (let m = 0; m < simpSeg.length - 1; m++) outPts.push(simpSeg[m]);
    }
  } else {
    outPts = rdpOpenRange([...cur, cur[0]], eps).slice(0, -1);
  }
  return outPts.length >= 3 ? outPts : cur;
}

function closedLoopToSvgSubpath(pts, invScale) {
  const n = pts.length;
  if (n < 3) return "";
  const scaled = pts.map(([x, y]) => [x * invScale, y * invScale]);
  const parts = [`M${fmtNum(scaled[0][0])} ${fmtNum(scaled[0][1])}`];

  if (n === 3) {
    parts.push(`L${fmtNum(scaled[1][0])} ${fmtNum(scaled[1][1])} L${fmtNum(scaled[2][0])} ${fmtNum(scaled[2][1])} Z`);
    return parts.join(" ");
  }

  const isSharp = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const p0 = scaled[(i - 1 + n) % n];
    const p1 = scaled[i];
    const p2 = scaled[(i + 1) % n];
    const v1x = p1[0] - p0[0], v1y = p1[1] - p0[1];
    const v2x = p2[0] - p1[0], v2y = p2[1] - p1[1];
    const d1 = Math.hypot(v1x, v1y);
    const d2 = Math.hypot(v2x, v2y);
    if (d1 > 1e-3 && d2 > 1e-3) {
      const cosA = (v1x * v2x + v1y * v2y) / (d1 * d2);
      if (cosA < 0.60) isSharp[i] = 1;
    }
  }

  for (let i = 0; i < n; i++) {
    const p0 = scaled[(i - 1 + n) % n];
    const p1 = scaled[i];
    const p2 = scaled[(i + 1) % n];
    const p3 = scaled[(i + 2) % n];
    if (isSharp[i] && isSharp[(i + 1) % n]) {
      parts.push(`L${fmtNum(p2[0])} ${fmtNum(p2[1])}`);
      continue;
    }
    const tension = 0.18;
    let t1x = isSharp[i] ? 0 : (p2[0] - p0[0]) * tension;
    let t1y = isSharp[i] ? 0 : (p2[1] - p0[1]) * tension;
    let t2x = isSharp[(i + 1) % n] ? 0 : (p3[0] - p1[0]) * tension;
    let t2y = isSharp[(i + 1) % n] ? 0 : (p3[1] - p1[1]) * tension;
    const segLen = Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
    const maxHandle = segLen * 0.36;
    const l1 = Math.hypot(t1x, t1y);
    if (l1 > maxHandle && l1 > 1e-6) { t1x *= maxHandle / l1; t1y *= maxHandle / l1; }
    const l2 = Math.hypot(t2x, t2y);
    if (l2 > maxHandle && l2 > 1e-6) { t2x *= maxHandle / l2; t2y *= maxHandle / l2; }
    const c1x = p1[0] + t1x;
    const c1y = p1[1] + t1y;
    const c2x = p2[0] - t2x;
    const c2y = p2[1] - t2y;
    parts.push(
      `C${fmtNum(c1x)} ${fmtNum(c1y)} ${fmtNum(c2x)} ${fmtNum(c2y)} ${fmtNum(p2[0])} ${fmtNum(p2[1])}`
    );
  }
  parts.push("Z");
  return parts.join(" ");
}

function vectorizeContourBezier(layers, width, height, hiW, hiH, hiScale, smoothing) {
  const invScale = 1.0 / hiScale;
  const pathAttrs = [];
  const colorsSeen = [];
  const colorSet = new Set();
  let idx = 1;

  for (const { color, mask, cc: cachedCc } of layers) {
    const cc = cachedCc || connectedComponentsWithStats(mask, hiW, hiH);
    const normCol = color.toLowerCase();
    for (let cid = 1; cid < cc.numLabels; cid++) {
      if (cc.areas[cid] < hiScale * hiScale) continue;
      const x0 = Math.max(0, cc.minX[cid] - 1);
      const y0 = Math.max(0, cc.minY[cid] - 1);
      const x1 = Math.min(hiW, cc.maxX[cid] + 2);
      const y1 = Math.min(hiH, cc.maxY[cid] + 2);
      const pw = x1 - x0 + 2;
      const ph = y1 - y0 + 2;
      const ox = x0 - 1;
      const oy = y0 - 1;

      // Local-only buffer prevents full-frame RAM spikes while isolating each character/component
      const localMask = new Uint8Array(pw * ph);
      for (let y = cc.minY[cid]; y <= cc.maxY[cid]; y++) {
        const row = y * hiW;
        const lRow = (y - oy) * pw;
        for (let x = cc.minX[cid]; x <= cc.maxX[cid]; x++) {
          if (cc.labels[row + x] === cid) localMask[lRow + (x - ox)] = 255;
        }
      }

      const loops = [];
      for (const loop of extractComponentLoops(localMask, pw, ph, ox, oy, hiScale, smoothing)) {
        const smoothed = taubinAndSimplifyLoop(loop, hiScale, smoothing);
        if (smoothed.length >= 3) {
          const dSub = closedLoopToSvgSubpath(smoothed, invScale);
          if (dSub) loops.push(dSub);
        }
      }
      if (loops.length === 0) continue;
      if (!colorSet.has(normCol)) { colorSet.add(normCol); colorsSeen.push(normCol); }
      pathAttrs.push(
        `<path id="vt-${idx++}" data-engine="vtracer" fill="${escapeXml(normCol)}" fill-rule="evenodd" stroke="${escapeXml(normCol)}" stroke-width="0" stroke-linecap="round" stroke-linejoin="round" paint-order="stroke fill" d="${loops.join(" ")}"/>`
      );
    }
  }

  const svg = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`,
    '  <g id="ink-layer" data-engine="vtracer">',
    ...pathAttrs.map((p) => `    ${p}`),
    "  </g>",
    "</svg>",
  ].join("\n");
  return { svg, pathCount: pathAttrs.length, colors: colorsSeen };
}

/* ---------------- Vectorizer 2: Zhang-Suen Centerline Strokes ---------------- */

function zhangSuenThin(src, w, h) {
  const img = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) img[i] = src[i] > 0 ? 1 : 0;
  const del = new Uint8Array(w * h);
  let changed = true;
  let maxIter = 45;

  while (changed && maxIter-- > 0) {
    changed = false;
    for (let step = 0; step < 2; step++) {
      del.fill(0);
      for (let y = 1; y < h - 1; y++) {
        const r = y * w;
        for (let x = 1; x < w - 1; x++) {
          const i = r + x;
          if (img[i] === 0) continue;
          const p2 = img[i - w];
          const p3 = img[i - w + 1];
          const p4 = img[i + 1];
          const p5 = img[i + w + 1];
          const p6 = img[i + w];
          const p7 = img[i + w - 1];
          const p8 = img[i - 1];
          const p9 = img[i - w - 1];
          const B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
          if (B < 2 || B > 6) continue;
          let A = 0;
          if (p2 === 0 && p3 === 1) A++;
          if (p3 === 0 && p4 === 1) A++;
          if (p4 === 0 && p5 === 1) A++;
          if (p5 === 0 && p6 === 1) A++;
          if (p6 === 0 && p7 === 1) A++;
          if (p7 === 0 && p8 === 1) A++;
          if (p8 === 0 && p9 === 1) A++;
          if (p9 === 0 && p2 === 1) A++;
          if (A !== 1) continue;
          if (step === 0) {
            if (p2 * p4 * p6 === 0 && p4 * p6 * p8 === 0) { del[i] = 1; changed = true; }
          } else {
            if (p2 * p4 * p8 === 0 && p2 * p6 * p8 === 0) { del[i] = 1; changed = true; }
          }
        }
      }
      for (let i = 0; i < w * h; i++) if (del[i]) img[i] = 0;
    }
  }
  return img;
}

function vectorizeCenterline(layers, width, height, hiW, hiH, hiScale, smoothing, strokeScale) {
  const nbrs8 = [[-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0]];
  const pathAttrs = [];
  const colorsSeen = [];
  const colorSet = new Set();
  let idx = 1;

  for (const { color, mask } of layers) {
    const m1x = hiScale > 1 ? resizeAreaUint8Mask(mask, hiW, hiH, width, height, 85) : mask;
    const skel = zhangSuenThin(m1x, width, height);
    const normCol = color.toLowerCase();
    const visited = new Uint8Array(width * height);

    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const start = y * width + x;
        if (skel[start] === 0 || visited[start]) continue;

        // Prefer starting at endpoints (degree == 1)
        let deg = 0;
        for (const [dx, dy] of nbrs8) {
          if (skel[(y + dy) * width + (x + dx)]) deg++;
        }
        if (deg > 2) continue;

        const pts = [[x, y]];
        visited[start] = 1;
        let cx = x, cy = y;
        let px = -1, py = -1;

        while (true) {
          let bestN = null;
          let bestAlign = -9;
          const vx = px >= 0 ? cx - px : 0;
          const vy = py >= 0 ? cy - py : 0;
          for (const [dx, dy] of nbrs8) {
            const nx = cx + dx;
            const ny = cy + dy;
            if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
            const ni = ny * width + nx;
            if (!skel[ni] || visited[ni]) continue;
            const align = vx * dx + vy * dy;
            if (align > bestAlign) { bestAlign = align; bestN = [nx, ny]; }
          }
          if (!bestN) break;
          visited[bestN[1] * width + bestN[0]] = 1;
          pts.push(bestN);
          px = cx; py = cy;
          cx = bestN[0]; cy = bestN[1];
          if (pts.length > 4000) break;
        }

        if (pts.length < 2) continue;
        const eps = Math.max(0.45, smoothing * 0.65);
        const simp = rdpClosed(pts.length > 3 ? [...pts, pts[pts.length - 1]] : pts, eps);
        const cleanPts = simp.length >= 2 ? simp : pts;
        const sw = Math.max(1.2, Math.min(8.0, 2.2 * strokeScale));

        const parts = [`M${fmtNum(cleanPts[0][0])} ${fmtNum(cleanPts[0][1])}`];
        if (cleanPts.length === 2) {
          parts.push(`L${fmtNum(cleanPts[1][0])} ${fmtNum(cleanPts[1][1])}`);
        } else {
          for (let k = 1; k < cleanPts.length - 1; k++) {
            const mx = (cleanPts[k][0] + cleanPts[k + 1][0]) * 0.5;
            const my = (cleanPts[k][1] + cleanPts[k + 1][1]) * 0.5;
            parts.push(`Q${fmtNum(cleanPts[k][0])} ${fmtNum(cleanPts[k][1])} ${fmtNum(mx)} ${fmtNum(my)}`);
          }
          const last = cleanPts[cleanPts.length - 1];
          parts.push(`L${fmtNum(last[0])} ${fmtNum(last[1])}`);
        }

        if (!colorSet.has(normCol)) { colorSet.add(normCol); colorsSeen.push(normCol); }
        pathAttrs.push(
          `<path id="st-${idx++}" data-engine="centerline" fill="none" stroke="${escapeXml(normCol)}" stroke-width="${sw.toFixed(2)}" stroke-linecap="round" stroke-linejoin="round" d="${parts.join(" ")}"/>`
        );
      }
    }
  }

  const svg = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`,
    '  <g id="ink-layer" data-engine="centerline">',
    ...pathAttrs.map((p) => `    ${p}`),
    "  </g>",
    "</svg>",
  ].join("\n");
  return { svg, pathCount: pathAttrs.length, colors: colorsSeen };
}

/* ---------------- Full Conversion Pipeline ---------------- */

function runFullConversion(rawRgba, rawW, rawH, opts) {
  const qualityMode = opts.qualityMode || "high";
  const maxDimMap = { high: 3000, pencil: 2600, balanced: 1900 };
  const targetMaxDim = opts.maxDimension > 0 ? Math.min(3200, opts.maxDimension) : (maxDimMap[qualityMode] || 3000);

  let rgba = rawRgba;
  let w = rawW;
  let h = rawH;

  let usedCorners = [[0, 0], [1, 0], [1, 1], [0, 1]];
  if (Array.isArray(opts.corners) && opts.corners.length === 4) {
    usedCorners = opts.corners;
    const warped = warpPageQuadRGBA(rgba, w, h, opts.corners);
    rgba = warped.rgba; w = warped.width; h = warped.height;
  } else if (opts.autoCrop !== false) {
    const det = detectPageCornersRGBA(rgba, w, h);
    if (det.detected) {
      usedCorners = det.corners;
      const warped = warpPageQuadRGBA(rgba, w, h, det.corners);
      rgba = warped.rgba; w = warped.width; h = warped.height;
    }
  }

  if (Math.max(w, h) > targetMaxDim) {
    const s = targetMaxDim / Math.max(w, h);
    const nw = Math.max(1, Math.round(w * s));
    const nh = Math.max(1, Math.round(h * s));
    rgba = resizeAreaRGBA(rgba, w, h, nw, nh);
    w = nw; h = nh;
  }

  let { normalizedRgba, bgGray } = removeShadowAndBackground(rgba, w, h, opts.shadowStrength ?? 65);

  if (opts.autoDeskew !== false) {
    const deskewed = deskewDocumentRGBA(rgba, normalizedRgba, bgGray, w, h);
    rgba = deskewed.croppedRgba;
    normalizedRgba = deskewed.normalizedRgba;
  }

  let hasRuledLines = false;
  if (opts.removeLines !== false) {
    const cleaned = suppressRuledLinesWithMeta(normalizedRgba, w, h);
    normalizedRgba = cleaned.rgba;
    hasRuledLines = cleaned.hasRuledLines;
  }

  // High-precision supersampling (3x up to ~3.4MP like 2000x1500, 4x on compact photos)
  const n = w * h;
  let hiScale = 2;
  if (qualityMode !== "balanced") {
    if (n <= 1150000) hiScale = 4;
    else if (n <= 3400000) hiScale = 3;
  }
  const hiW = w * hiScale;
  const hiH = h * hiScale;
  const nHi = hiW * hiH;

  const gf = rgbaToGrayFloat(normalizedRgba, w, h);
  const r15 = gaussianBlurFloat(gf, w, h, 1.5);

  const smoothVals = [];
  for (let i = 0; i < n; i++) {
    if (bgGray[i] >= 100 && gf[i] > 235 && Math.abs(r15[i] - gf[i]) < 3.0) {
      smoothVals.push(gf[i]);
    }
  }
  let paperStd = 2.8;
  let paperMed = 253.0;
  if (smoothVals.length > 200) {
    smoothVals.sort((a, b) => a - b);
    paperMed = smoothVals[Math.floor(smoothVals.length * 0.5)];
    let mean = 0;
    for (const v of smoothVals) mean += v;
    mean /= smoothVals.length;
    let varSum = 0;
    for (const v of smoothVals) varSum += (v - mean) * (v - mean);
    paperStd = clamp(Math.sqrt(varSum / smoothVals.length), 1.2, 8.0);
  }

  const ridgeThr1x = Math.max(5.5, 2.1 * paperStd);
  const depthThr1x = paperMed - Math.max(9.0, 3.5 * paperStd);
  const coreVals = [];
  for (let i = 0; i < n; i++) {
    if (bgGray[i] >= 100 && r15[i] - gf[i] >= ridgeThr1x && gf[i] < depthThr1x) {
      coreVals.push(gf[i]);
    }
  }
  let darkCoreFrac = 0;
  let contrastGain = 1.0;
  if (coreVals.length >= 80) {
    let darkCnt = 0;
    for (const v of coreVals) if (v < 145) darkCnt++;
    darkCoreFrac = darkCnt / coreVals.length;
    coreVals.sort((a, b) => a - b);
    const p10 = coreVals[Math.floor(coreVals.length * 0.1)];
    const inkDepth = Math.max(25, paperMed - p10);
    contrastGain = clamp(140 / inkDepth, 1.0, 1.7);
  }

  const gfWork = new Float32Array(n);
  if (contrastGain > 1.03) {
    const dead = 2.2 * paperStd;
    for (let i = 0; i < n; i++) {
      const d = Math.max(0, paperMed - gf[i]);
      const bd = d > dead ? dead + (d - dead) * contrastGain : d;
      gfWork[i] = clamp(paperMed - bd, 0, 255);
    }
  } else {
    gfWork.set(gf);
  }

  const { da: da1x, db: db1x, chroma: chroma1x } = rgbBytesToLabAb(normalizedRgba, w, h);
  for (let i = 0; i < n; i++) {
    if (bgGray[i] < 80) { da1x[i] = 0; db1x[i] = 0; chroma1x[i] = 0; }
  }

  const sens = clamp(Number(opts.sensitivity ?? 50), 0, 100);
  const adj = clamp(Math.round(opts.thicknessAdjust ?? 0), -3, 3);
  let tSeed = clamp(160 + sens * 0.76 + adj * 8, 125, 228);
  let tWeak = Math.min(236, tSeed + 19);
  const solidCoreT = clamp(92 + sens * 0.46 + adj * 8, 65, 150);
  const outerHaloFloor = -2.2 - adj * 0.6;
  let deltaStrong = Math.max(4.5, 16.5 - sens * 0.12 - adj * 1.5);
  let deltaWeak = Math.max(2.4, deltaStrong * 0.56);
  if (qualityMode === "pencil") {
    tSeed = Math.min(232, tSeed + 14);
    tWeak = Math.min(242, tSeed + 18);
    deltaStrong *= 0.72;
    deltaWeak *= 0.72;
  }

  const isDarkPenLined = hasRuledLines && darkCoreFrac >= 0.2 && qualityMode !== "pencil";
  const useColor = (opts.colorMode || "color") === "color";
  const lowResBoost = clamp((1550 - Math.min(w, h)) / 550, 0, 1);

  // Smooth low-frequency 1x reference fields (saves ~600MB RAM & 5x CPU vs full 3x blurs!)
  const bMed1x = gaussianBlurFloat(gfWork, w, h, 1.5);
  const bWide1x = gaussianBlurFloat(gfWork, w, h, 3.1);
  const chMean1x = useColor ? gaussianBlurFloat(chroma1x, w, h, 1.5) : null;
  const darkPrint1x = new Uint8Array(n);
  for (let i = 0; i < n; i++) darkPrint1x[i] = gf[i] < 176 ? 255 : 0;
  const nearDarkHalo1x = morphRectU8(darkPrint1x, w, h, isDarkPenLined ? 3 : 4, isDarkPenLined ? 3 : 4, true);

  const rawFaintCeil = Math.min(229, paperMed - Math.max(14.5, 5.0 * paperStd));
  const rawFaintWeakCeil = Math.min(236, rawFaintCeil + 6.0);
  const effStd = paperStd * (1 + 0.45 * (contrastGain - 1));
  const sensScale = clamp(1.18 - (sens / 100) * 0.36, 0.78, 1.25);
  const fFineMin = Math.max(4.8, 2.05 * effStd) * sensScale;
  const fMedMin = Math.max(8.0, 2.9 * effStd) * sensScale;
  const chSeedMin = Math.max(8.5, 14.8 - sens * 0.08);
  const chWeakMin = Math.max(6.2, chSeedMin * 0.68);
  const strokeCeil = paperMed - Math.max(12, 4.4 * paperStd);

  // Precompute 1D horizontal linear interpolation indices/weights for 1x reference sampling
  const hx0 = new Int32Array(hiW);
  const hx1 = new Int32Array(hiW);
  const hwx = new Float32Array(hiW);
  const hnx = new Int32Array(hiW);
  for (let hx = 0; hx < hiW; hx++) {
    const sx = Math.min(w - 1, Math.max(0, (hx + 0.5) / hiScale - 0.5));
    const ix0 = Math.floor(sx);
    hx0[hx] = ix0;
    hx1[hx] = Math.min(w - 1, ix0 + 1);
    hwx[hx] = sx - ix0;
    hnx[hx] = clamp(Math.floor(hx / hiScale), 0, w - 1);
  }

  const BIT_WEAK_DARK = 1;
  const BIT_STRONG_DARK = 2;
  const BIT_CORE_172 = 4;
  const BIT_WEAK_COL = 8;
  const BIT_STRONG_COL = 16;
  const BIT_IS_CHROMA = 32;

  const hiFlags = new Uint8Array(nHi);
  const STRIP_H = 192;
  const PAD = 12;
  const stepD = hiScale;

  for (let y0 = 0; y0 < h; y0 += STRIP_H) {
    const y1 = Math.min(h, y0 + STRIP_H);
    const sy0 = Math.max(0, y0 - PAD);
    const sy1 = Math.min(h, y1 + PAD);
    const sh = sy1 - sy0;
    const shHi = sh * hiScale;

    const gfWorkSlice = gfWork.subarray(sy0 * w, sy1 * w);
    const upGrayStrip = hiScale > 1 ? resizeBicubicFloat(gfWorkSlice, w, sh, hiW, shHi) : gfWorkSlice;
    const upRawStrip =
      contrastGain > 1.03
        ? (hiScale > 1 ? resizeBicubicFloat(gf.subarray(sy0 * w, sy1 * w), w, sh, hiW, shHi) : gf.subarray(sy0 * w, sy1 * w))
        : upGrayStrip;

    // Universal sub-pixel PSF valley deconvolution separates narrow counters & crisps thin strokes
    let workStrip = upGrayStrip;
    if (hiScale >= 2) {
      const psfBlur = gaussianBlurFloat(upGrayStrip, hiW, shHi, 0.62 * hiScale);
      const valleyGain = 0.72 + 0.35 * lowResBoost;
      const ridgeGain = 0.38 + 0.30 * lowResBoost;
      const deadPsf = 1.1 * paperStd;
      workStrip = new Float32Array(hiW * shHi);
      for (let i = 0; i < workStrip.length; i++) {
        const detail = upGrayStrip[i] - psfBlur[i];
        let boost = 0;
        if (detail > deadPsf) {
          boost = (detail - deadPsf) * valleyGain;
        } else if (detail < -deadPsf && upRawStrip[i] < strokeCeil) {
          boost = (detail + deadPsf) * ridgeGain;
        }
        workStrip[i] = clamp(upGrayStrip[i] + boost, 0, 255);
      }
    }

    const bUltraRawStrip = gaussianBlurFloat(upRawStrip, hiW, shHi, 0.52 * hiScale);
    const bFineStrip = gaussianBlurFloat(workStrip, hiW, shHi, 0.88 * hiScale);
    let chromaStrip = null;
    let chBlurFineStrip = null;
    if (useColor) {
      const daSub = da1x.subarray(sy0 * w, sy1 * w);
      const dbSub = db1x.subarray(sy0 * w, sy1 * w);
      const daS = hiScale > 1 ? resizeLinearFloat(daSub, w, sh, hiW, shHi) : daSub;
      const dbS = hiScale > 1 ? resizeLinearFloat(dbSub, w, sh, hiW, shHi) : dbSub;
      chromaStrip = new Float32Array(hiW * shHi);
      for (let i = 0; i < chromaStrip.length; i++) chromaStrip[i] = Math.hypot(daS[i], dbS[i]);
      chBlurFineStrip = gaussianBlurFloat(chromaStrip, hiW, shHi, 0.95 * hiScale);
    }

    const hyStart = y0 * hiScale;
    const hyEnd = y1 * hiScale;
    for (let hy = hyStart; hy < hyEnd; hy++) {
      const lhy = hy - sy0 * hiScale;
      const sRow = lhy * hiW;
      const rowUp = Math.max(0, lhy - stepD) * hiW;
      const rowDn = Math.min(shHi - 1, lhy + stepD) * hiW;
      const dRow = hy * hiW;
      const syf = Math.min(h - 1, Math.max(0, (hy + 0.5) / hiScale - 0.5));
      const iy0 = Math.floor(syf);
      const iy1 = Math.min(h - 1, iy0 + 1);
      const wy = syf - iy0;
      const r0_1 = iy0 * w;
      const r1_1 = iy1 * w;
      const rNear = clamp(Math.floor(hy / hiScale), 0, h - 1) * w;

      for (let hx = 0; hx < hiW; hx++) {
        const si = sRow + hx;
        const ix0 = hx0[hx];
        const ix1 = hx1[hx];
        const wx = hwx[hx];
        const i00 = r0_1 + ix0, i10 = r0_1 + ix1, i01 = r1_1 + ix0, i11 = r1_1 + ix1;

        const aBg = bgGray[i00] + (bgGray[i10] - bgGray[i00]) * wx;
        const bBg = bgGray[i01] + (bgGray[i11] - bgGray[i01]) * wx;
        const bgVal = aBg + (bBg - aBg) * wy;

        const aMed = bMed1x[i00] + (bMed1x[i10] - bMed1x[i00]) * wx;
        const bMed = bMed1x[i01] + (bMed1x[i11] - bMed1x[i01]) * wx;
        const medVal = aMed + (bMed - aMed) * wy;

        const aWid = bWide1x[i00] + (bWide1x[i10] - bWide1x[i00]) * wx;
        const bWid = bWide1x[i01] + (bWide1x[i11] - bWide1x[i01]) * wx;
        const widVal = aWid + (bWid - aWid) * wy;

        const wg = workStrip[si];
        const ur = upRawStrip[si];
        const gUltra = bUltraRawStrip[si] - ur;
        const gFine = bFineStrip[si] - wg;
        const gMed = medVal - wg;
        const gWide = widVal - wg;
        const gDiff = isDarkPenLined ? Math.max(gMed, 1.15 * gFine) : Math.max(gMed, 1.24 * gFine);

        // 4-axis 1-native-px valley/saddle guard on smooth raw luma keeps counters open with silky outer edges
        const xm = hx >= stepD ? hx - stepD : 0;
        const xp = hx + stepD < hiW ? hx + stepD : hiW - 1;
        const vH = Math.min(ur - upRawStrip[sRow + xm], ur - upRawStrip[sRow + xp]);
        const vV = Math.min(ur - upRawStrip[rowUp + hx], ur - upRawStrip[rowDn + hx]);
        const vD1 = Math.min(ur - upRawStrip[rowUp + xm], ur - upRawStrip[rowDn + xp]);
        const vD2 = Math.min(ur - upRawStrip[rowUp + xp], ur - upRawStrip[rowDn + xm]);
        const vSaddle = Math.max(vH, vV, vD1, vD2);
        const isValleyGap =
          gUltra < 1.0 &&
          ((vSaddle >= 5.0 && ur > 85) ||
            (vSaddle >= 2.4 && gUltra < -0.5 && ur > 110));
        // Trim concave blurry outer halo skirts while keeping smooth stroke bodies completely unbroken
        const inStrokeEdge =
          !isValleyGap && (ur < solidCoreT || gUltra >= outerHaloFloor || (vSaddle <= 0 && ur < tSeed - 12));

        let f = 0;
        if (ur <= 172 && !isValleyGap) f |= BIT_CORE_172;
        if (inStrokeEdge && ((gDiff >= deltaStrong && wg < tSeed) || wg < solidCoreT)) {
          f |= BIT_STRONG_DARK;
        }
        if (inStrokeEdge && gDiff >= deltaWeak && wg < tWeak) {
          f |= BIT_WEAK_DARK;
        }

        const inCenterGutter = w > h * 1.05 && hx >= hiW * 0.465 && hx <= hiW * 0.535;
        if (bgVal >= 95 && !isValleyGap) {
          const widePos = Math.max(gWide, 1.0);
          if (isDarkPenLined) {
            // Recover sharp light pen strokes (e.g. light sanzui/kana) while rejecting ruled remnants & gutter dust
            if (
              !inCenterGutter &&
              !nearDarkHalo1x[rNear + hnx[hx]] &&
              gUltra >= 0.6 &&
              gFine >= Math.max(5.6, fFineMin * 1.15) &&
              gMed >= Math.max(8.8, fMedMin * 1.0) &&
              gFine >= 0.50 * widePos &&
              ur < Math.min(221, rawFaintCeil)
            ) {
              f |= BIT_STRONG_DARK;
            }
            if (
              !inCenterGutter &&
              gUltra >= outerHaloFloor &&
              gFine >= deltaWeak * 1.02 &&
              gFine >= 0.45 * widePos &&
              wg < Math.min(228, tWeak + 8)
            ) {
              f |= BIT_WEAK_DARK;
            }
          } else {
            if (
              !nearDarkHalo1x[rNear + hnx[hx]] &&
              gUltra >= 0.1 &&
              gFine >= fFineMin &&
              gMed >= fMedMin &&
              gFine >= 0.4 * widePos &&
              ur < rawFaintCeil
            ) {
              f |= BIT_STRONG_DARK;
            }
            if (
              gUltra >= outerHaloFloor &&
              gFine >= fFineMin * 0.65 &&
              gFine >= 0.35 * widePos &&
              ur < rawFaintWeakCeil
            ) {
              f |= BIT_WEAK_DARK;
            }
          }
        }

        if (useColor) {
          const ch = chromaStrip[si];
          const ug = upGrayStrip[si];
          if (
            (ug >= 145 && ch >= 12.5) ||
            (ug >= 105 && ch >= 18.0) ||
            ch >= 24.0
          ) {
            f |= BIT_IS_CHROMA;
          }
          if (bgVal >= 95 && !isValleyGap) {
            const aCh = chMean1x[i00] + (chMean1x[i10] - chMean1x[i00]) * wx;
            const bCh = chMean1x[i01] + (chMean1x[i11] - chMean1x[i01]) * wx;
            const chM = aCh + (bCh - aCh) * wy;
            const chD = ch - chM;
            const chFine = ch - chBlurFineStrip[si];
            if (ug < 239) {
              // Full-res luma inflection lock stops JPEG 4:2:0 chroma halos from filling small colored kanji holes
              if (
                gUltra >= -0.9 - adj * 0.4 &&
                gFine >= 1.3 &&
                ((chD >= 1.6 && ch >= chSeedMin) || (ch >= 22.0 && gFine >= 2.3))
              ) {
                f |= BIT_STRONG_COL;
              }
              if (
                gUltra >= -1.4 - adj * 0.4 &&
                gFine >= 0.45 &&
                ((chD >= 0.8 && ch >= chWeakMin) || (ch >= 16.0 && gFine >= 0.9))
              ) {
                f |= BIT_WEAK_COL;
              }
            } else if (ug < 251.5) {
              // Ultra-high-luminance pastel/yellow ink fallback using local fine chroma ridge
              if (chFine >= 2.4 && chD >= 2.4 && ch >= Math.max(14.0, chSeedMin)) {
                f |= BIT_STRONG_COL;
              }
              if (chFine >= 1.2 && chD >= 1.2 && ch >= Math.max(10.5, chWeakMin)) {
                f |= BIT_WEAK_COL;
              }
            }
          }
        }
        hiFlags[dRow + hx] = f;
      }
    }
  }

  const hiMask = new Uint8Array(nHi);
  hysteresisFromFlags(hiFlags, BIT_STRONG_DARK, BIT_WEAK_DARK, hiW, hiH, hiMask);
  if (useColor) {
    hysteresisFromFlags(hiFlags, BIT_STRONG_COL, BIT_WEAK_COL, hiW, hiH, hiMask);
  }

  const minSpeckle = Number(opts.minSpeckle ?? 1);
  const ccClean = cleanCombinedComponents(
    hiMask,
    hiFlags,
    hiW,
    hiH,
    hiScale,
    opts.cleanMargins !== false,
    minSpeckle > 0 ? minSpeckle * hiScale * hiScale : 0,
    BIT_CORE_172
  );

  const inkMask1x = hiScale > 1 ? resizeAreaUint8Mask(hiMask, hiW, hiH, w, h, 85) : new Uint8Array(hiMask);

  const layers = clusterHueAndBuildLayers(
    normalizedRgba,
    inkMask1x,
    hiMask,
    hiFlags,
    BIT_IS_CHROMA,
    da1x,
    db1x,
    chroma1x,
    w,
    h,
    hiW,
    hiH,
    hiScale,
    opts,
    ccClean
  );

  // Build cleaned RGBA buffer for Before/After comparison
  const cleanedRgba = new Uint8ClampedArray(n * 4);
  cleanedRgba.fill(255);
  for (const { color, mask } of layers) {
    const [r, g, b] = hexToRgb(color);
    const m1 = hiScale > 1 ? resizeAreaUint8Mask(mask, hiW, hiH, w, h, 85) : mask;
    for (let i = 0; i < n; i++) {
      if (m1[i] > 0) {
        cleanedRgba[i * 4] = r;
        cleanedRgba[i * 4 + 1] = g;
        cleanedRgba[i * 4 + 2] = b;
        cleanedRgba[i * 4 + 3] = 255;
      }
    }
  }

  const smoothing = clamp(Number(opts.smoothing ?? 1.2), 0.5, 4.5);
  const strokeScale = clamp(Number(opts.strokeScale ?? 1.0), 0.5, 2.5);
  const vec =
    opts.engine === "centerline"
      ? vectorizeCenterline(layers, w, h, hiW, hiH, hiScale, smoothing, strokeScale)
      : vectorizeContourBezier(layers, w, h, hiW, hiH, hiScale, smoothing);

  return {
    svg: vec.svg,
    width: w,
    height: h,
    pathCount: vec.pathCount,
    colors: vec.colors,
    engine: opts.engine || "vtracer",
    usedCorners,
    croppedRgba: rgba,
    cleanedRgba,
  };
}

self.onmessage = (e) => {
  const { id, cmd, rgba, width, height, options } = e.data || {};
  try {
    if (cmd === "detect") {
      const det = detectPageCornersRGBA(new Uint8ClampedArray(rgba), width, height);
      self.postMessage({ id, ok: true, result: { ...det, width, height } });
      return;
    }
    if (cmd === "convert") {
      const t0 = performance.now();
      const res = runFullConversion(new Uint8ClampedArray(rgba), width, height, options || {});
      const processingMs = Math.round((performance.now() - t0) * 10) / 10;
      const cropBuf = res.croppedRgba.buffer;
      const cleanBuf = res.cleanedRgba.buffer;
      self.postMessage(
        {
          id,
          ok: true,
          result: {
            svg: res.svg,
            width: res.width,
            height: res.height,
            path_count: res.pathCount,
            colors: res.colors,
            engine: res.engine,
            used_corners: res.usedCorners,
            processing_ms: processingMs,
            croppedRgba: cropBuf,
            cleanedRgba: cleanBuf,
          },
        },
        [cropBuf, cleanBuf]
      );
      return;
    }
    throw new Error(`Unknown worker command: ${cmd}`);
  } catch (err) {
    self.postMessage({ id, ok: false, error: err?.message || "スキャン処理に失敗しました。" });
  }
};
