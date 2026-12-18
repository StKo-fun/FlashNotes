/**
 * Interactive 120fps Apple Pencil / Stylus / Touch / Desktop SVG Vector Editor.
 * - Hardware-priority Apple Pencil palm rejection (active pen preempts resting palms & gestures)
 * - 240Hz coalesced samples rendered on an isolated HiDPI wet-ink <canvas> (zero SVG re-rasterization)
 * - Velocity-stabilized variable-width calligraphy outline generator + crisp uniform strokes
 * - O(1) Command-based Undo/Redo history & cached spatial bounding boxes (no layout thrash)
 * - Adjustable swept-capsule eraser (4..100px) with live circular cursor & geometry hit-testing
 */

const SVG_NS = "http://www.w3.org/2000/svg";
const MAX_HISTORY = 50;
const PALM_COOLDOWN_MS = 320;
const STALE_TOUCH_MS = 8000;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function parseMatrix(el) {
  const attr = el.getAttribute("transform");
  if (!attr) return new DOMMatrix();
  const mMatch = attr.trim().match(/^matrix\(\s*([^)]+)\s*\)$/i);
  if (mMatch) {
    const nums = mMatch[1].trim().split(/[\s,]+/).map(Number);
    if (nums.length === 6 && nums.every(Number.isFinite)) {
      return new DOMMatrix(nums);
    }
  }
  const list = el.transform?.baseVal;
  if (list && list.numberOfItems > 0) {
    let out = new DOMMatrix();
    for (let i = 0; i < list.numberOfItems; i++) {
      const m = list.getItem(i).matrix;
      out = out.multiply(new DOMMatrix([m.a, m.b, m.c, m.d, m.e, m.f]));
    }
    return out;
  }
  try {
    return new DOMMatrix(attr);
  } catch {
    return new DOMMatrix();
  }
}

function formatMatrix(m) {
  const r = (v) => {
    const rounded = Math.round(v * 10000) / 10000;
    return Object.is(rounded, -0) ? 0 : rounded;
  };
  return `matrix(${r(m.a)}, ${r(m.b)}, ${r(m.c)}, ${r(m.d)}, ${r(m.e)}, ${r(m.f)})`;
}

function transformBBoxLocal(bbox, matrix, pad = 0) {
  if (!matrix || matrix.isIdentity) {
    return {
      x: bbox.x - pad,
      y: bbox.y - pad,
      width: bbox.width + pad * 2,
      height: bbox.height + pad * 2,
    };
  }
  const x0 = bbox.x;
  const y0 = bbox.y;
  const x1 = bbox.x + bbox.width;
  const y1 = bbox.y + bbox.height;
  const corners = [
    new DOMPoint(x0, y0).matrixTransform(matrix),
    new DOMPoint(x1, y0).matrixTransform(matrix),
    new DOMPoint(x0, y1).matrixTransform(matrix),
    new DOMPoint(x1, y1).matrixTransform(matrix),
  ];
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const c of corners) {
    if (c.x < minX) minX = c.x;
    if (c.y < minY) minY = c.y;
    if (c.x > maxX) maxX = c.x;
    if (c.y > maxY) maxY = c.y;
  }
  return {
    x: minX - pad,
    y: minY - pad,
    width: maxX - minX + pad * 2,
    height: maxY - minY + pad * 2,
  };
}

function distSqPointToAABB(px, py, box) {
  const dx = px < box.minX ? box.minX - px : px > box.maxX ? px - box.maxX : 0;
  const dy = py < box.minY ? box.minY - py : py > box.maxY ? py - box.maxY : 0;
  return dx * dx + dy * dy;
}

function distSqSegToAABB(ax, ay, bx, by, box) {
  // Fast conservative check via bounding box + 3 sample points; sufficient & exact enough after segment bbox prune
  const sMinX = Math.min(ax, bx);
  const sMaxX = Math.max(ax, bx);
  const sMinY = Math.min(ay, by);
  const sMaxY = Math.max(ay, by);
  const dx = sMaxX < box.minX ? box.minX - sMaxX : sMinX > box.maxX ? sMinX - box.maxX : 0;
  const dy = sMaxY < box.minY ? box.minY - sMaxY : sMinY > box.maxY ? sMinY - box.maxY : 0;
  return Math.min(
    dx * dx + dy * dy,
    distSqPointToAABB(ax, ay, box),
    distSqPointToAABB(bx, by, box),
    distSqPointToAABB((ax + bx) * 0.5, (ay + by) * 0.5, box)
  );
}

function pointInPolygon(pt, polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x;
    const yi = polygon[i].y;
    const xj = polygon[j].x;
    const yj = polygon[j].y;
    const intersect =
      yi > pt.y !== yj > pt.y &&
      pt.x < ((xj - xi) * (pt.y - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function simplifyStrokePoints(points, eps) {
  if (points.length <= 3 || eps <= 0) return points;
  const epsSq = eps * eps;
  const rdp = (arr, start, end, out) => {
    const a = arr[start];
    const b = arr[end];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const lenSq = dx * dx + dy * dy;
    let maxDSq = -1;
    let idx = start;
    for (let i = start + 1; i < end; i++) {
      const p = arr[i];
      let dSq;
      if (lenSq < 1e-8) {
        dSq = (p.x - a.x) * (p.x - a.x) + (p.y - a.y) * (p.y - a.y);
      } else {
        const cross = dy * p.x - dx * p.y + b.x * a.y - b.y * a.x;
        dSq = (cross * cross) / lenSq;
      }
      if (dSq > maxDSq) {
        maxDSq = dSq;
        idx = i;
      }
    }
    if (maxDSq > epsSq) {
      rdp(arr, start, idx, out);
      rdp(arr, idx, end, out);
    } else {
      out.push(b);
    }
  };
  const out = [points[0]];
  rdp(points, 0, points.length - 1, out);
  return out;
}

function pointsToSmoothSvgD(points) {
  if (points.length === 0) return "";
  if (points.length === 1) {
    const p = points[0];
    return `M${p.x.toFixed(2)} ${p.y.toFixed(2)} L${(p.x + 0.1).toFixed(2)} ${p.y.toFixed(2)}`;
  }
  if (points.length === 2) {
    return `M${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)} L${points[1].x.toFixed(2)} ${points[1].y.toFixed(2)}`;
  }
  const parts = [`M${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`];
  for (let i = 1; i < points.length - 1; i++) {
    const midX = (points[i].x + points[i + 1].x) * 0.5;
    const midY = (points[i].y + points[i + 1].y) * 0.5;
    parts.push(`Q${points[i].x.toFixed(2)} ${points[i].y.toFixed(2)} ${midX.toFixed(2)} ${midY.toFixed(2)}`);
  }
  const last = points[points.length - 1];
  parts.push(`L${last.x.toFixed(2)} ${last.y.toFixed(2)}`);
  return parts.join(" ");
}

function radiusForPressure(baseWidth, pressure) {
  const p = clamp(pressure > 0 ? pressure : 0.5, 0.05, 1.0);
  return Math.max(0.35, baseWidth * 0.5 * (0.42 + 0.95 * Math.pow(p, 0.85)));
}

function buildPressureOutlineSvgD(points, baseWidth) {
  if (!points || points.length === 0) return "";
  const f2 = (v) => (Math.round(v * 100) / 100).toString();
  if (points.length === 1) {
    const p = points[0];
    const r = radiusForPressure(baseWidth, p.p);
    return `M${f2(p.x - r)} ${f2(p.y)} A${f2(r)} ${f2(r)} 0 1 0 ${f2(p.x + r)} ${f2(p.y)} A${f2(r)} ${f2(r)} 0 1 0 ${f2(p.x - r)} ${f2(p.y)} Z`;
  }

  const n = points.length;
  const radii = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    radii[i] = radiusForPressure(baseWidth, points[i].p);
  }
  // Rate-limit radius deltas along segments so rapid lifts/taps never bulge unnaturally
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 1; i < n; i++) {
      const seg = Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y);
      const maxD = Math.max(0.15, seg * 0.42);
      if (radii[i] - radii[i - 1] > maxD) radii[i] = radii[i - 1] + maxD;
      else if (radii[i - 1] - radii[i] > maxD) radii[i] = radii[i - 1] - maxD;
    }
    for (let i = n - 2; i >= 0; i--) {
      const seg = Math.hypot(points[i + 1].x - points[i].x, points[i + 1].y - points[i].y);
      const maxD = Math.max(0.15, seg * 0.42);
      if (radii[i] - radii[i + 1] > maxD) radii[i] = radii[i + 1] + maxD;
    }
  }

  const left = [];
  const right = [];
  let prevTx = 1;
  let prevTy = 0;
  for (let i = 0; i < n; i++) {
    const pPrev = points[Math.max(0, i - 1)];
    const pNext = points[Math.min(n - 1, i + 1)];
    let tx = pNext.x - pPrev.x;
    let ty = pNext.y - pPrev.y;
    const len = Math.hypot(tx, ty);
    if (len > 1e-4) {
      tx /= len;
      ty /= len;
      prevTx = tx;
      prevTy = ty;
    } else {
      tx = prevTx;
      ty = prevTy;
    }
    const nx = -ty;
    const ny = tx;
    const r = radii[i];
    left.push({ x: points[i].x + nx * r, y: points[i].y + ny * r });
    right.push({ x: points[i].x - nx * r, y: points[i].y - ny * r });
  }

  // Forward left envelope
  const parts = [`M${f2(left[0].x)} ${f2(left[0].y)}`];
  for (let i = 1; i < left.length - 1; i++) {
    const mx = (left[i].x + left[i + 1].x) * 0.5;
    const my = (left[i].y + left[i + 1].y) * 0.5;
    parts.push(`Q${f2(left[i].x)} ${f2(left[i].y)} ${f2(mx)} ${f2(my)}`);
  }
  const lLast = left[left.length - 1];
  const rLast = right[right.length - 1];
  const rEnd = radii[n - 1];
  parts.push(`L${f2(lLast.x)} ${f2(lLast.y)}`);

  // Semicircle round endcap at stroke end
  const endDir = (() => {
    const dx = points[n - 1].x - points[Math.max(0, n - 2)].x;
    const dy = points[n - 1].y - points[Math.max(0, n - 2)].y;
    const l = Math.hypot(dx, dy) || 1;
    return { x: dx / l, y: dy / l };
  })();
  const endTip = {
    x: points[n - 1].x + endDir.x * rEnd * 1.15,
    y: points[n - 1].y + endDir.y * rEnd * 1.15,
  };
  parts.push(`Q${f2(lLast.x + endDir.x * rEnd)} ${f2(lLast.y + endDir.y * rEnd)} ${f2(endTip.x)} ${f2(endTip.y)}`);
  parts.push(`Q${f2(rLast.x + endDir.x * rEnd)} ${f2(rLast.y + endDir.y * rEnd)} ${f2(rLast.x)} ${f2(rLast.y)}`);

  // Backward right envelope
  for (let i = right.length - 2; i >= 1; i--) {
    const mx = (right[i].x + right[i - 1].x) * 0.5;
    const my = (right[i].y + right[i - 1].y) * 0.5;
    parts.push(`Q${f2(right[i].x)} ${f2(right[i].y)} ${f2(mx)} ${f2(my)}`);
  }
  const rFirst = right[0];
  const lFirst = left[0];
  const rStart = radii[0];
  parts.push(`L${f2(rFirst.x)} ${f2(rFirst.y)}`);

  // Semicircle round endcap at stroke start
  const startDir = (() => {
    const dx = points[0].x - points[Math.min(n - 1, 1)].x;
    const dy = points[0].y - points[Math.min(n - 1, 1)].y;
    const l = Math.hypot(dx, dy) || 1;
    return { x: dx / l, y: dy / l };
  })();
  const startTip = {
    x: points[0].x + startDir.x * rStart * 1.15,
    y: points[0].y + startDir.y * rStart * 1.15,
  };
  parts.push(`Q${f2(rFirst.x + startDir.x * rStart)} ${f2(rFirst.y + startDir.y * rStart)} ${f2(startTip.x)} ${f2(startTip.y)}`);
  parts.push(`Q${f2(lFirst.x + startDir.x * rStart)} ${f2(lFirst.y + startDir.y * rStart)} ${f2(lFirst.x)} ${f2(lFirst.y)}`);
  parts.push("Z");
  return parts.join(" ");
}

function computeAnalyticStrokeBBox(points, pad = 0, strokeWidth = 0) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  if (!isFinite(minX)) return null;
  const totalPad = Math.max(0.75, pad + strokeWidth * 0.5);
  minX -= totalPad;
  minY -= totalPad;
  maxX += totalPad;
  maxY += totalPad;
  return {
    minX,
    minY,
    maxX,
    maxY,
    x: minX,
    y: minY,
    width: Math.max(0.2, maxX - minX),
    height: Math.max(0.2, maxY - minY),
    invMatrix: new DOMMatrix(),
    sw: strokeWidth,
  };
}

export class VectorEditor {
  constructor({
    stageEl,
    viewportEl,
    svgEl,
    wetCanvasEl = null,
    eraserCursorEl = null,
    onSelectionChange,
    onHistoryChange,
    onZoomChange,
    onContentChange,
  }) {
    this.stageEl = stageEl;
    this.viewportEl = viewportEl;
    this.svgEl = svgEl;
    this.inkLayer = svgEl.querySelector("#ink-layer");
    this.overlayLayer = svgEl.querySelector("#editor-overlay");
    this.wetCanvasEl = wetCanvasEl || stageEl.querySelector("#wet-ink-canvas");
    this.wetCtx = this.wetCanvasEl ? this.wetCanvasEl.getContext("2d") : null;
    this.eraserCursorEl = eraserCursorEl || stageEl.querySelector("#eraser-cursor");

    this.onSelectionChange = onSelectionChange || (() => {});
    this.onHistoryChange = onHistoryChange || (() => {});
    this.onZoomChange = onZoomChange || (() => {});
    this.onContentChange = onContentChange || (() => {});

    this.width = 1200;
    this.height = 900;
    this.zoom = 1;
    this.panX = 24;
    this.panY = 24;
    this._stageRect = null;
    this._canvasDpr = 1;

    this.tool = "select"; // select | lasso | pen | marker | eraser | pan
    this.pencilOnly = false;
    this.usePressure = true;
    this.eraserSize = 20;
    this.penStyle = {
      color: "#1a1a2e",
      width: 3.0,
      opacity: 1.0,
    };

    this.selected = new Set();
    this.cmdHistory = [];
    this.historyIdx = -1;
    this.idCounter = 1;

    // Separated pointer state: Apple Pencil unconditionally preempts resting touch palms
    this.activePenId = null;
    this.lastPenUpTime = 0;
    this.touchPointers = new Map();
    this.mousePointerActive = false;
    this.pinchState = null;
    this.interaction = null;
    this.spacePressed = false;

    this._bboxCache = new Map();
    this._pressureData = new WeakMap();
    this._pendingWetStrokes = [];
    this._wetFlushTimer = null;
    this._wetFlushDelayMs = 520;
    this._lastSelectTap = { ts: 0, x: 0, y: 0 };

    this._bindEvents();
    this._syncStageMetrics();
    this.resetHistory();
    this.fitToScreen();
  }

  _syncStageMetrics() {
    const rect = this.stageEl.getBoundingClientRect();
    this._stageRect = rect;
    if (this.wetCanvasEl && rect.width > 0 && rect.height > 0) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      const targetW = Math.max(1, Math.round(rect.width * dpr));
      const targetH = Math.max(1, Math.round(rect.height * dpr));
      if (this.wetCanvasEl.width !== targetW || this.wetCanvasEl.height !== targetH || this._canvasDpr !== dpr) {
        this.wetCanvasEl.width = targetW;
        this.wetCanvasEl.height = targetH;
        this._canvasDpr = dpr;
        if (this.wetCtx) {
          this.wetCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }
        if (this._pendingWetStrokes.length > 0) {
          this._redrawPendingWetCanvas(this.interaction?.kind === "draw" ? this.interaction : null);
        }
      }
    }
  }

  _clearWetCanvas() {
    if (!this.wetCtx || !this.wetCanvasEl) return;
    this.wetCtx.save();
    this.wetCtx.setTransform(1, 0, 0, 1, 0, 0);
    this.wetCtx.clearRect(0, 0, this.wetCanvasEl.width, this.wetCanvasEl.height);
    this.wetCtx.restore();
  }

  _bindEvents() {
    if (typeof ResizeObserver !== "undefined") {
      this._resizeObs = new ResizeObserver(() => this._syncStageMetrics());
      this._resizeObs.observe(this.stageEl);
    }
    window.addEventListener("resize", () => this._syncStageMetrics(), { passive: true });
    window.addEventListener(
      "scroll",
      () => {
        this._stageRect = this.stageEl.getBoundingClientRect();
      },
      { passive: true, capture: true }
    );

    this.stageEl.addEventListener("pointerdown", (e) => this._onPointerDown(e), { passive: false });
    window.addEventListener("pointermove", (e) => this._onPointerMove(e));
    window.addEventListener("pointerup", (e) => this._onPointerUp(e));
    window.addEventListener("pointercancel", (e) => this._onPointerCancel(e));
    this.stageEl.addEventListener("pointerleave", (e) => {
      if (e.pointerType !== "touch" && !this.interaction) {
        this._hideEraserCursor();
      }
    });

    // Block iPadOS Scribble / double-tap zoom / long-press callout / native pan delays inside canvas stage
    const blockTouchDefault = (e) => {
      if (
        e.target?.closest?.(
          ".tool-dock, .eraser-quick-bar, .empty-hero, .split-compare-view, .image-compare-view, .loading-overlay, button, input, select, a, label"
        )
      ) {
        return;
      }
      if (e.cancelable) e.preventDefault();
    };
    this.stageEl.addEventListener("touchstart", blockTouchDefault, { passive: false });
    this.stageEl.addEventListener("touchmove", blockTouchDefault, { passive: false });
    this.stageEl.addEventListener("touchend", blockTouchDefault, { passive: false });
    this.stageEl.addEventListener("contextmenu", (e) => e.preventDefault());

    const clearAllInputs = () => {
      this.touchPointers.clear();
      this.pinchState = null;
      this.mousePointerActive = false;
      if (this.interaction?.kind === "draw" && this.interaction.points?.length >= 1) {
        this._finishDrawing(this.interaction);
        this.interaction = null;
      } else if (this.activePenId !== null || this.interaction) {
        this._cancelActiveInteraction();
      }
      this.activePenId = null;
      this.flushPendingInk();
      this._hideEraserCursor();
    };
    window.addEventListener("blur", clearAllInputs);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) clearAllInputs();
    });

    this.stageEl.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.flushPendingInk();
        this._syncStageMetrics();
        const rect = this._stageRect;
        const cx = e.clientX - rect.left;
        const cy = e.clientY - rect.top;
        if (e.ctrlKey || e.metaKey || Math.abs(e.deltaY) > 0) {
          const factor = e.deltaY < 0 ? 1.1 : 0.91;
          this.setZoom(this.zoom * factor, cx, cy);
        }
      },
      { passive: false }
    );

    window.addEventListener("keydown", (e) => {
      if (e.target && ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;
      if (e.code === "Space") {
        this.spacePressed = true;
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) this.redo();
        else this.undo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        this.redo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "d") {
        e.preventDefault();
        this.duplicateSelected();
      } else if (e.key === "Delete" || e.key === "Backspace") {
        if (this.selected.size > 0) {
          e.preventDefault();
          this.deleteSelected();
        }
      } else if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(e.key)) {
        if (this.selected.size > 0) {
          e.preventDefault();
          const step = e.shiftKey ? 12 : 3;
          const dx = e.key === "ArrowLeft" ? -step : e.key === "ArrowRight" ? step : 0;
          const dy = e.key === "ArrowUp" ? -step : e.key === "ArrowDown" ? step : 0;
          this.nudgeSelected(dx, dy);
        }
      }
    });

    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") this.spacePressed = false;
    });
  }

  isInteracting() {
    return Boolean(this.interaction || this.pinchState || this.activePenId !== null);
  }

  setTool(tool) {
    if (this.tool !== tool) {
      this.flushPendingInk();
    }
    this.tool = tool;
    this.stageEl.classList.toggle("ink-passthrough", tool !== "select");
    this.stageEl.style.cursor =
      tool === "pan" ? "grab"
      : tool === "pen" || tool === "marker" ? "crosshair"
      : tool === "eraser" ? "none"
      : "default";
    if (tool !== "eraser") {
      this._hideEraserCursor();
    }
    this._renderOverlay();
  }

  setPencilOnly(enabled) {
    this.pencilOnly = Boolean(enabled);
  }

  setUsePressure(enabled) {
    this.usePressure = Boolean(enabled);
  }

  setEraserSize(sizePx) {
    const val = Math.round(clamp(Number(sizePx) || 20, 4, 100));
    this.eraserSize = val;
    if (this.eraserCursorEl && !this.eraserCursorEl.classList.contains("hidden")) {
      this.eraserCursorEl.style.width = `${val}px`;
      this.eraserCursorEl.style.height = `${val}px`;
    }
    return val;
  }

  _updateEraserCursor(clientX, clientY) {
    if (!this.eraserCursorEl || this.tool !== "eraser") return;
    const rect = this._stageRect || this.stageEl.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    if (sx < -20 || sy < -20 || sx > rect.width + 20 || sy > rect.height + 20) {
      this._hideEraserCursor();
      return;
    }
    const sz = this.eraserSize;
    const r = sz * 0.5;
    this.eraserCursorEl.style.width = `${sz}px`;
    this.eraserCursorEl.style.height = `${sz}px`;
    this.eraserCursorEl.style.transform = `translate(${(sx - r).toFixed(1)}px, ${(sy - r).toFixed(1)}px)`;
    this.eraserCursorEl.classList.remove("hidden");
  }

  _hideEraserCursor() {
    if (this.eraserCursorEl) {
      this.eraserCursorEl.classList.add("hidden");
    }
  }

  setDimensions(width, height) {
    this.width = width;
    this.height = height;
    this.svgEl.setAttribute("width", String(width));
    this.svgEl.setAttribute("height", String(height));
    this.svgEl.setAttribute("viewBox", `0 0 ${width} ${height}`);
  }

  loadInkContent({ width, height, inkHtml, engine = "drawn", resetZoom = true }) {
    clearTimeout(this._wetFlushTimer);
    this._wetFlushTimer = null;
    this._pendingWetStrokes = [];
    this._clearWetCanvas();
    this.setDimensions(width, height);
    this.inkLayer.setAttribute("data-engine", engine);
    this.inkLayer.innerHTML = inkHtml;
    this._bboxCache.clear();
    this.selected.clear();
    this._renderOverlay();
    this.resetHistory();
    if (resetZoom) {
      this.fitToScreen();
    }
    this._emitSelection();
    this.onContentChange();
  }

  getPageSnapshot() {
    this.flushPendingInk();
    return {
      width: this.width,
      height: this.height,
      inkHtml: this.inkLayer.innerHTML,
      engine: this.inkLayer.getAttribute("data-engine") || "drawn",
      history: [],
      historyIdx: 0,
    };
  }

  loadPageSnapshot(snapshot, { resetZoom = true } = {}) {
    if (!snapshot) return;
    clearTimeout(this._wetFlushTimer);
    this._wetFlushTimer = null;
    this._pendingWetStrokes = [];
    this._clearWetCanvas();
    this.interaction = null;
    this.pinchState = null;
    this.activePenId = null;
    this.setDimensions(snapshot.width || 1200, snapshot.height || 900);
    this.inkLayer.setAttribute("data-engine", snapshot.engine || "drawn");
    this.inkLayer.innerHTML = snapshot.inkHtml || "";
    this._bboxCache.clear();
    this.selected.clear();
    this._renderOverlay();
    this.resetHistory();
    if (resetZoom) {
      this.fitToScreen();
    }
    this._emitSelection();
  }

  getInkPaths() {
    this.flushPendingInk();
    return Array.from(this.inkLayer.querySelectorAll("path, polyline, polygon, line, circle, ellipse, rect"));
  }

  getPathCount() {
    return this.inkLayer.childElementCount + this._pendingWetStrokes.length;
  }

  hasContent() {
    return Boolean(this.inkLayer.firstElementChild || this._pendingWetStrokes.length > 0);
  }

  applyTransform() {
    this.viewportEl.style.transform = `translate(${this.panX}px, ${this.panY}px) scale(${this.zoom})`;
    this.onZoomChange(this.zoom);
  }

  setZoom(newZoom, pivotX = null, pivotY = null) {
    this.flushPendingInk();
    this._syncStageMetrics();
    const clamped = clamp(newZoom, 0.15, 6.0);
    const rect = this._stageRect;
    if (pivotX === null || pivotY === null) {
      pivotX = rect.width / 2;
      pivotY = rect.height / 2;
    }
    const worldX = (pivotX - this.panX) / this.zoom;
    const worldY = (pivotY - this.panY) / this.zoom;
    this.zoom = clamped;
    this.panX = pivotX - worldX * this.zoom;
    this.panY = pivotY - worldY * this.zoom;
    this.applyTransform();
    this._renderOverlay();
  }

  fitToScreen() {
    this.flushPendingInk();
    this._syncStageMetrics();
    const rect = this._stageRect;
    const padX = rect.width < 640 ? 16 : 36;
    const padY = rect.height < 640 ? 20 : 36;
    const availW = Math.max(120, rect.width - padX * 2);
    const availH = Math.max(120, rect.height - padY * 2 - 44);
    const scale = Math.min(availW / this.width, availH / this.height, 1.25);
    this.zoom = Math.max(0.12, scale);
    this.panX = (rect.width - this.width * this.zoom) / 2;
    this.panY = Math.max(14, (rect.height - 52 - this.height * this.zoom) / 2);
    this.applyTransform();
    this._renderOverlay();
  }

  clientToSvg(clientX, clientY) {
    const rect = this._stageRect || (this._stageRect = this.stageEl.getBoundingClientRect());
    return {
      x: (clientX - rect.left - this.panX) / this.zoom,
      y: (clientY - rect.top - this.panY) / this.zoom,
    };
  }

  svgToStage(svgX, svgY) {
    return {
      x: svgX * this.zoom + this.panX,
      y: svgY * this.zoom + this.panY,
    };
  }

  /* ---------------- Spatial BBox Cache ---------------- */

  _getCachedBBox(el) {
    let cached = this._bboxCache.get(el);
    if (cached) return cached;
    try {
      const localBox = el.getBBox();
      const mat = parseMatrix(el);
      const sw = parseFloat(el.getAttribute("stroke-width") || "0");
      const pad = Math.max(0.75, sw * 0.5);
      const tb = transformBBoxLocal(localBox, mat, pad);
      let invMatrix;
      try {
        invMatrix = mat.isIdentity ? mat : mat.inverse();
      } catch {
        invMatrix = new DOMMatrix();
      }
      cached = {
        minX: tb.x,
        minY: tb.y,
        maxX: tb.x + tb.width,
        maxY: tb.y + tb.height,
        x: tb.x,
        y: tb.y,
        width: tb.width,
        height: tb.height,
        invMatrix,
        sw,
      };
      this._bboxCache.set(el, cached);
      return cached;
    } catch {
      return null;
    }
  }

  _invalidateBBox(el) {
    this._bboxCache.delete(el);
  }

  /* ---------------- O(1) Reversible Command History ---------------- */

  resetHistory() {
    this.cmdHistory = [];
    this.historyIdx = -1;
    this.onHistoryChange(false, false);
  }

  _pushCommand(cmd) {
    if (!cmd) return;
    if (this.historyIdx < this.cmdHistory.length - 1) {
      this.cmdHistory = this.cmdHistory.slice(0, this.historyIdx + 1);
    }
    this.cmdHistory.push(cmd);
    if (this.cmdHistory.length > MAX_HISTORY) {
      this.cmdHistory.shift();
    }
    this.historyIdx = this.cmdHistory.length - 1;
    this.onHistoryChange(this.canUndo(), this.canRedo());
    this.onContentChange();
  }

  canUndo() {
    return this.historyIdx >= 0 || this._pendingWetStrokes.length > 0;
  }

  canRedo() {
    return this.historyIdx < this.cmdHistory.length - 1;
  }

  _insertEntry({ el, parent, nextSibling }) {
    const targetParent = parent || this.inkLayer;
    if (nextSibling && nextSibling.parentNode === targetParent) {
      targetParent.insertBefore(el, nextSibling);
    } else {
      targetParent.appendChild(el);
    }
    this._invalidateBBox(el);
  }

  undo() {
    this.flushPendingInk();
    if (!this.canUndo()) return;
    const cmd = this.cmdHistory[this.historyIdx--];
    if (cmd.type === "add") {
      for (const entry of cmd.entries) {
        this._invalidateBBox(entry.el);
        entry.el.remove();
      }
    } else if (cmd.type === "remove") {
      for (let i = cmd.entries.length - 1; i >= 0; i--) {
        this._insertEntry(cmd.entries[i]);
      }
    } else if (cmd.type === "attrs") {
      for (const ch of cmd.changes) {
        if (ch.prev === null || ch.prev === undefined) ch.el.removeAttribute(ch.attr);
        else ch.el.setAttribute(ch.attr, ch.prev);
        this._invalidateBBox(ch.el);
      }
    } else if (cmd.type === "order") {
      for (const entry of cmd.before) {
        this._insertEntry(entry);
      }
    } else if (cmd.type === "page-rotate") {
      this.setDimensions(cmd.prevWidth, cmd.prevHeight);
      for (const ch of cmd.changes) {
        if (ch.prev === null || ch.prev === undefined) ch.el.removeAttribute(ch.attr);
        else ch.el.setAttribute(ch.attr, ch.prev);
      }
      this._bboxCache.clear();
      this.fitToScreen();
    }
    this.selected.clear();
    this._renderOverlay();
    this._emitSelection();
    this.onHistoryChange(this.canUndo(), this.canRedo());
    this.onContentChange();
  }

  redo() {
    this.flushPendingInk();
    if (!this.canRedo()) return;
    const cmd = this.cmdHistory[++this.historyIdx];
    if (cmd.type === "add") {
      for (const entry of cmd.entries) {
        this._insertEntry(entry);
      }
    } else if (cmd.type === "remove") {
      for (const entry of cmd.entries) {
        this._invalidateBBox(entry.el);
        entry.el.remove();
      }
    } else if (cmd.type === "attrs") {
      for (const ch of cmd.changes) {
        if (ch.next === null || ch.next === undefined) ch.el.removeAttribute(ch.attr);
        else ch.el.setAttribute(ch.attr, ch.next);
        this._invalidateBBox(ch.el);
      }
    } else if (cmd.type === "order") {
      for (const entry of cmd.after) {
        this._insertEntry(entry);
      }
    } else if (cmd.type === "page-rotate") {
      this.setDimensions(cmd.nextWidth, cmd.nextHeight);
      for (const ch of cmd.changes) {
        if (ch.next === null || ch.next === undefined) ch.el.removeAttribute(ch.attr);
        else ch.el.setAttribute(ch.attr, ch.next);
      }
      this._bboxCache.clear();
      this.fitToScreen();
    }
    this.selected.clear();
    this._renderOverlay();
    this._emitSelection();
    this.onHistoryChange(this.canUndo(), this.canRedo());
    this.onContentChange();
  }

  /* ---------------- Selection & Style Editing ---------------- */

  _emitSelection() {
    const els = Array.from(this.selected).filter((el) => this.inkLayer.contains(el));
    if (els.length !== this.selected.size) {
      this.selected = new Set(els);
    }
    this.onSelectionChange(els);
  }

  selectAll() {
    this.flushPendingInk();
    this.selected = new Set(this.getInkPaths());
    this._renderOverlay();
    this._emitSelection();
  }

  deselectAll() {
    this.flushPendingInk();
    this.selected.clear();
    this._renderOverlay();
    this._emitSelection();
  }

  selectSameColor(targetColor = null) {
    this.flushPendingInk();
    const paths = this.getInkPaths();
    let refColor = targetColor;
    if (!refColor && this.selected.size > 0) {
      const first = Array.from(this.selected)[0];
      refColor = this.getElementColor(first);
    }
    if (!refColor) return;
    const norm = refColor.toLowerCase();
    this.selected = new Set(
      paths.filter((el) => this.getElementColor(el).toLowerCase() === norm)
    );
    this._renderOverlay();
    this._emitSelection();
  }

  getElementColor(el) {
    const engine = el.getAttribute("data-engine");
    if (engine === "vtracer" || engine === "pen-pressure") {
      return el.getAttribute("fill") || el.getAttribute("stroke") || "#1a1a2e";
    }
    const stroke = el.getAttribute("stroke");
    if (stroke && stroke !== "none") return stroke;
    return el.getAttribute("fill") || "#1a1a2e";
  }

  getElementStrokeWidth(el) {
    if (el.getAttribute("data-engine") === "pen-pressure") {
      return parseFloat(el.getAttribute("data-base-width") || "3.0");
    }
    return parseFloat(el.getAttribute("stroke-width") || "0");
  }

  setSelectedStrokeWidth(widthPx) {
    const val = clamp(Number(widthPx), 0, 48);
    if (this.selected.size === 0) {
      this.penStyle.width = Math.max(0.5, val);
      return;
    }
    const changes = [];
    for (const el of this.selected) {
      const engine = el.getAttribute("data-engine");
      if (engine === "pen-pressure" && this._pressureData.has(el)) {
        const pData = this._pressureData.get(el);
        const newW = Math.max(0.5, val);
        const prevD = el.getAttribute("d");
        const nextD = buildPressureOutlineSvgD(pData.points, newW);
        const prevBW = el.getAttribute("data-base-width");
        const nextBW = newW.toFixed(2);
        changes.push({ el, attr: "d", prev: prevD, next: nextD });
        changes.push({ el, attr: "data-base-width", prev: prevBW, next: nextBW });
        el.setAttribute("d", nextD);
        el.setAttribute("data-base-width", nextBW);
        this._invalidateBBox(el);
        continue;
      }
      if (engine === "vtracer") {
        const fill = el.getAttribute("fill") || "#1a1a2e";
        for (const [attr, next] of [
          ["stroke", fill],
          ["stroke-linejoin", "round"],
          ["stroke-linecap", "round"],
          ["paint-order", "stroke fill"],
        ]) {
          const prev = el.getAttribute(attr);
          if (prev !== next) {
            changes.push({ el, attr, prev, next });
            el.setAttribute(attr, next);
          }
        }
      }
      const prevW = el.getAttribute("stroke-width");
      const nextW = val.toFixed(2);
      if (prevW !== nextW) {
        changes.push({ el, attr: "stroke-width", prev: prevW, next: nextW });
        el.setAttribute("stroke-width", nextW);
        this._invalidateBBox(el);
      }
    }
    if (changes.length) {
      this._pushCommand({ type: "attrs", changes });
    }
    this._renderOverlay();
    this._emitSelection();
  }

  setSelectedColor(hexColor) {
    if (this.selected.size === 0) {
      this.penStyle.color = hexColor;
      return;
    }
    const changes = [];
    for (const el of this.selected) {
      const engine = el.getAttribute("data-engine");
      if (engine === "vtracer" || engine === "pen-pressure") {
        for (const attr of ["fill", "stroke"]) {
          const prev = el.getAttribute(attr);
          if (prev !== hexColor) {
            changes.push({ el, attr, prev, next: hexColor });
            el.setAttribute(attr, hexColor);
          }
        }
      } else {
        const fill = el.getAttribute("fill");
        if (fill && fill !== "none") {
          changes.push({ el, attr: "fill", prev: fill, next: hexColor });
          el.setAttribute("fill", hexColor);
        }
        const prevS = el.getAttribute("stroke");
        if (prevS !== hexColor) {
          changes.push({ el, attr: "stroke", prev: prevS, next: hexColor });
          el.setAttribute("stroke", hexColor);
        }
      }
    }
    if (changes.length) {
      this._pushCommand({ type: "attrs", changes });
    }
    this._emitSelection();
  }

  setSelectedOpacity(opacity01) {
    const val = clamp(Number(opacity01), 0.05, 1.0);
    if (this.selected.size === 0) {
      this.penStyle.opacity = val;
      return;
    }
    const changes = [];
    const nextOp = val.toFixed(2);
    for (const el of this.selected) {
      const prevOp = el.getAttribute("opacity");
      if (prevOp !== nextOp) {
        changes.push({ el, attr: "opacity", prev: prevOp, next: nextOp });
        el.setAttribute("opacity", nextOp);
      }
    }
    if (changes.length) {
      this._pushCommand({ type: "attrs", changes });
    }
    this._emitSelection();
  }

  nudgeSelected(dx, dy) {
    if (this.selected.size === 0) return;
    const delta = new DOMMatrix().translate(dx, dy);
    const changes = [];
    for (const el of this.selected) {
      const prev = el.getAttribute("transform");
      const next = formatMatrix(delta.multiply(parseMatrix(el)));
      changes.push({ el, attr: "transform", prev, next });
      el.setAttribute("transform", next);
      this._invalidateBBox(el);
    }
    this._pushCommand({ type: "attrs", changes });
    this._renderOverlay();
  }

  duplicateSelected() {
    if (this.selected.size === 0) return;
    const copies = [];
    const entries = [];
    const delta = new DOMMatrix().translate(18, 18);
    for (const el of this.selected) {
      const clone = el.cloneNode(true);
      clone.setAttribute("id", `dup-${Date.now().toString(36)}-${this.idCounter++}`);
      const next = delta.multiply(parseMatrix(clone));
      clone.setAttribute("transform", formatMatrix(next));
      if (this._pressureData.has(el)) {
        const pd = this._pressureData.get(el);
        this._pressureData.set(clone, { points: pd.points.map((pt) => ({ ...pt })), baseWidth: pd.baseWidth });
      }
      this.inkLayer.appendChild(clone);
      entries.push({ el: clone, parent: this.inkLayer, nextSibling: null });
      copies.push(clone);
    }
    this.selected = new Set(copies);
    this._pushCommand({ type: "add", entries });
    this._renderOverlay();
    this._emitSelection();
  }

  deleteSelected() {
    if (this.selected.size === 0) return;
    const ordered = this.getInkPaths().filter((el) => this.selected.has(el));
    const entries = ordered.map((el) => ({
      el,
      parent: el.parentNode || this.inkLayer,
      nextSibling: el.nextSibling,
    }));
    for (const el of ordered) {
      this._invalidateBBox(el);
      el.remove();
    }
    this.selected.clear();
    if (entries.length) {
      this._pushCommand({ type: "remove", entries });
    }
    this._renderOverlay();
    this._emitSelection();
  }

  bringToFront() {
    if (this.selected.size === 0) return;
    const ordered = this.getInkPaths().filter((el) => this.selected.has(el));
    const before = ordered.map((el) => ({ el, parent: el.parentNode, nextSibling: el.nextSibling }));
    for (const el of ordered) {
      this.inkLayer.appendChild(el);
    }
    const after = ordered.map((el) => ({ el, parent: el.parentNode, nextSibling: el.nextSibling }));
    this._pushCommand({ type: "order", before, after });
  }

  rotatePage(direction = "cw") {
    this.flushPendingInk();
    this._cancelActiveInteraction();
    const prevWidth = this.width;
    const prevHeight = this.height;
    const nextWidth = prevHeight;
    const nextHeight = prevWidth;
    const rotMat =
      direction === "ccw"
        ? new DOMMatrix([0, -1, 1, 0, 0, prevWidth])
        : new DOMMatrix([0, 1, -1, 0, prevHeight, 0]);

    const paths = this.getInkPaths();
    const changes = [];
    for (const el of paths) {
      const prev = el.getAttribute("transform");
      const next = formatMatrix(rotMat.multiply(parseMatrix(el)));
      changes.push({ el, attr: "transform", prev, next });
      el.setAttribute("transform", next);
    }

    this.setDimensions(nextWidth, nextHeight);
    this._bboxCache.clear();
    this._pushCommand({
      type: "page-rotate",
      prevWidth,
      prevHeight,
      nextWidth,
      nextHeight,
      changes,
    });
    this.fitToScreen();
    this._renderOverlay();
  }

  sendToBack() {
    if (this.selected.size === 0) return;
    const ordered = this.getInkPaths().filter((el) => this.selected.has(el));
    const before = ordered.map((el) => ({ el, parent: el.parentNode, nextSibling: el.nextSibling }));
    const first = this.inkLayer.firstChild;
    for (const el of ordered) {
      this.inkLayer.insertBefore(el, first);
    }
    const after = ordered.map((el) => ({ el, parent: el.parentNode, nextSibling: el.nextSibling }));
    this._pushCommand({ type: "order", before, after });
  }

  /* ---------------- Pointer & Gesture Handling (Hardware Pen Priority) ---------------- */

  _pruneStaleTouches(now) {
    for (const [id, info] of this.touchPointers.entries()) {
      if (now - info.ts > STALE_TOUCH_MS) {
        this.touchPointers.delete(id);
      }
    }
  }

  _cancelActiveInteraction() {
    const inter = this.interaction;
    if (!inter) return;
    if (inter.kind === "draw") {
      if (this._pendingWetStrokes.length > 0) {
        this._redrawPendingWetCanvas(null);
      } else {
        this._clearWetCanvas();
      }
    } else if (inter.kind === "eraser" && inter.removedEntries?.length) {
      // Restore partial erasures if gesture aborted unexpectedly
      for (let i = inter.removedEntries.length - 1; i >= 0; i--) {
        this._insertEntry(inter.removedEntries[i]);
      }
    } else if (inter.kind === "marquee" || inter.kind === "lasso") {
      this._clearTempOverlayShapes();
    } else if (inter.kind === "move" || inter.kind === "scale" || inter.kind === "rotate") {
      this._finalizeDragGroup(false, inter);
    }
    this.interaction = null;
  }

  _selectHorizontalLineFromElement(hitEl) {
    if (!hitEl) return;
    const refBox = this._getCachedBBox(hitEl);
    if (!refBox) return;
    const yMin = refBox.y - 6;
    const yMax = refBox.y + refBox.height + 6;
    this.selected = new Set(
      this.getInkPaths().filter((el) => {
        const b = this._getCachedBBox(el);
        return b && b.y + b.height >= yMin && b.y <= yMax;
      })
    );
    this._renderOverlay();
    this._emitSelection();
  }

  _onPointerDown(e) {
    if (
      e.target?.closest?.(
        ".empty-hero, .split-compare-view, .image-compare-view, .loading-overlay, button, input, select, a, label"
      )
    ) {
      return;
    }
    if (e.button !== 0 && e.pointerType === "mouse") return;
    if (e.cancelable) e.preventDefault();

    const now = performance.now();
    if (!this._stageRect || this._stageRect.width <= 0) {
      this._syncStageMetrics();
    }
    if (this.touchPointers.size > 0) {
      this._pruneStaleTouches(now);
    }

    if (e.pointerType === "pen") {
      // Pause deferred SVG flush immediately when pen touches down while drawing
      if (this.tool === "pen" || this.tool === "marker") {
        clearTimeout(this._wetFlushTimer);
        this._wetFlushTimer = null;
      }
      // Hardware Apple Pencil unconditionally preempts resting palms & touch gestures
      this.touchPointers.clear();
      this.pinchState = null;
      if (this.interaction) {
        if (this.interaction.kind === "draw" && this.interaction.points?.length >= 1) {
          this._finishDrawing(this.interaction);
          this.interaction = null;
        } else {
          this._cancelActiveInteraction();
        }
      }
      this.activePenId = e.pointerId;
    } else if (e.pointerType === "touch") {
      // Reject palm/finger touches while Apple Pencil is active or within post-lift cooldown
      if (this.activePenId !== null || now - this.lastPenUpTime < PALM_COOLDOWN_MS) {
        return;
      }
      this.touchPointers.set(e.pointerId, { x: e.clientX, y: e.clientY, ts: now });

      if (this.touchPointers.size === 2) {
        this._cancelActiveInteraction();
        this.flushPendingInk();
        const pts = Array.from(this.touchPointers.values());
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        const rect = this._stageRect;
        this.pinchState = {
          startDist: Math.max(10, dist),
          startZoom: this.zoom,
          startPanX: this.panX,
          startPanY: this.panY,
          startMidX: (pts[0].x + pts[1].x) * 0.5 - rect.left,
          startMidY: (pts[0].y + pts[1].y) * 0.5 - rect.top,
        };
        return;
      }
      if (this.touchPointers.size > 2) return;
    } else {
      if (this.tool === "pen" || this.tool === "marker") {
        clearTimeout(this._wetFlushTimer);
        this._wetFlushTimer = null;
      }
      this.mousePointerActive = true;
    }

    const isDrawingOrErasingTool = this.tool === "pen" || this.tool === "marker" || this.tool === "eraser";
    if (
      this.tool === "pan" ||
      this.spacePressed ||
      (this.pencilOnly && isDrawingOrErasingTool && e.pointerType === "touch")
    ) {
      this.flushPendingInk();
      this.interaction = {
        kind: "pan",
        pointerId: e.pointerId,
        pointerType: e.pointerType,
        startX: e.clientX,
        startY: e.clientY,
        startPanX: this.panX,
        startPanY: this.panY,
      };
      return;
    }

    const svgPt = this.clientToSvg(e.clientX, e.clientY);

    if (this.tool === "pen" || this.tool === "marker") {
      this._startDrawing(svgPt, e);
      return;
    }

    // All non-draw tools operate on SVG DOM paths; flush any wet batch synchronously first
    this.flushPendingInk();

    if (this.tool === "eraser") {
      this._updateEraserCursor(e.clientX, e.clientY);
      this.interaction = {
        kind: "eraser",
        pointerId: e.pointerId,
        pointerType: e.pointerType,
        prevSvgPt: svgPt,
        removedEntries: [],
      };
      this._eraseAlongSegment(svgPt, svgPt);
      return;
    }

    if (this.tool === "lasso") {
      const box = this._computeSelectionBBox();
      if (
        box &&
        svgPt.x >= box.x &&
        svgPt.x <= box.x + box.width &&
        svgPt.y >= box.y &&
        svgPt.y <= box.y + box.height
      ) {
        this._startMoveSelected(svgPt, e);
        return;
      }
      this.interaction = { kind: "lasso", pointerId: e.pointerId, pointerType: e.pointerType, points: [svgPt] };
      this._renderLassoPreview([svgPt]);
      return;
    }

    const handleRole = e.target?.getAttribute?.("data-handle");
    if (handleRole && this.selected.size > 0) {
      this._startHandleTransform(handleRole, svgPt, e);
      return;
    }

    const hitEl = e.target?.closest?.(
      "#ink-layer path, #ink-layer polyline, #ink-layer polygon, #ink-layer line, #ink-layer circle, #ink-layer ellipse, #ink-layer rect"
    );
    if (hitEl) {
      const isDoubleTap =
        !e.shiftKey &&
        now - this._lastSelectTap.ts < 320 &&
        Math.hypot(e.clientX - this._lastSelectTap.x, e.clientY - this._lastSelectTap.y) < 18;
      this._lastSelectTap = { ts: now, x: e.clientX, y: e.clientY };
      if (isDoubleTap) {
        this._selectHorizontalLineFromElement(hitEl);
        return;
      }
      if (e.shiftKey) {
        if (this.selected.has(hitEl)) this.selected.delete(hitEl);
        else this.selected.add(hitEl);
        this._renderOverlay();
        this._emitSelection();
        return;
      }
      if (!this.selected.has(hitEl)) {
        this.selected = new Set([hitEl]);
        this._renderOverlay();
        this._emitSelection();
      }
      this._startMoveSelected(svgPt, e);
      return;
    }

    this._lastSelectTap = { ts: 0, x: 0, y: 0 };

    const box = this._computeSelectionBBox();
    if (
      box &&
      svgPt.x >= box.x &&
      svgPt.x <= box.x + box.width &&
      svgPt.y >= box.y &&
      svgPt.y <= box.y + box.height
    ) {
      this._startMoveSelected(svgPt, e);
      return;
    }

    if (!e.shiftKey) {
      this.selected.clear();
      this._emitSelection();
    }
    this.interaction = { kind: "marquee", pointerId: e.pointerId, pointerType: e.pointerType, start: svgPt, current: svgPt };
    this._renderMarqueePreview(svgPt, svgPt);
  }

  _onPointerMove(e) {
    // Live eraser ring tracking on hover too (Apple Pencil / Mouse)
    if (this.tool === "eraser" && (e.pointerType !== "touch" || !this.pencilOnly) && !this.pinchState) {
      if (!this.interaction || e.pointerId === this.interaction.pointerId) {
        this._updateEraserCursor(e.clientX, e.clientY);
      }
    }

    if (e.pointerType === "touch") {
      if (this.activePenId !== null) return;
      if (this.touchPointers.has(e.pointerId)) {
        this.touchPointers.set(e.pointerId, { x: e.clientX, y: e.clientY, ts: performance.now() });
      }
      if (this.touchPointers.size === 2 && this.pinchState) {
        const pts = Array.from(this.touchPointers.values());
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        const rect = this._stageRect || (this._stageRect = this.stageEl.getBoundingClientRect());
        const midX = (pts[0].x + pts[1].x) * 0.5 - rect.left;
        const midY = (pts[0].y + pts[1].y) * 0.5 - rect.top;
        const newZoom = clamp(this.pinchState.startZoom * (dist / this.pinchState.startDist), 0.15, 6.0);
        const worldX = (this.pinchState.startMidX - this.pinchState.startPanX) / this.pinchState.startZoom;
        const worldY = (this.pinchState.startMidY - this.pinchState.startPanY) / this.pinchState.startZoom;
        this.zoom = newZoom;
        this.panX = midX - worldX * newZoom;
        this.panY = midY - worldY * newZoom;
        this.applyTransform();
        this._renderOverlay();
        return;
      }
    }

    const inter = this.interaction;
    if (!inter || e.pointerId !== inter.pointerId) return;

    if (inter.kind === "pan") {
      this.panX = inter.startPanX + (e.clientX - inter.startX);
      this.panY = inter.startPanY + (e.clientY - inter.startY);
      this.applyTransform();
      return;
    }

    if (inter.kind === "draw") {
      this._continueDrawing(e);
      return;
    }

    if (inter.kind === "eraser") {
      const coalesced = typeof e.getCoalescedEvents === "function" ? e.getCoalescedEvents() : null;
      const samples = coalesced && coalesced.length > 0 ? coalesced : [e];
      for (const s of samples) {
        const curPt = this.clientToSvg(s.clientX, s.clientY);
        this._eraseAlongSegment(inter.prevSvgPt, curPt);
        inter.prevSvgPt = curPt;
      }
      return;
    }

    const svgPt = this.clientToSvg(e.clientX, e.clientY);

    if (inter.kind === "marquee") {
      inter.current = svgPt;
      this._renderMarqueePreview(inter.start, svgPt);
      return;
    }

    if (inter.kind === "lasso") {
      const pts = inter.points;
      const last = pts[pts.length - 1];
      if (Math.hypot(svgPt.x - last.x, svgPt.y - last.y) >= 3.0 / this.zoom) {
        pts.push(svgPt);
        this._renderLassoPreview(pts);
      }
      return;
    }

    if (inter.kind === "move") {
      const dx = svgPt.x - inter.start.x;
      const dy = svgPt.y - inter.start.y;
      const delta = new DOMMatrix().translate(dx, dy);
      inter.deltaMatrix = delta;
      inter.dragGroup.setAttribute("transform", formatMatrix(delta));
      inter.moved = Math.hypot(dx, dy) > 0.5;
      this._renderOverlayForBox(this._transformBBox(inter.startBBox, delta));
      return;
    }

    if (inter.kind === "scale") {
      const { anchor, origDist, startBBox, dragGroup } = inter;
      const curDist = Math.max(8, Math.hypot(svgPt.x - anchor.x, svgPt.y - anchor.y));
      const s = clamp(curDist / origDist, 0.1, 10.0);
      const delta = new DOMMatrix()
        .translate(anchor.x, anchor.y)
        .scale(s, s)
        .translate(-anchor.x, -anchor.y);
      inter.deltaMatrix = delta;
      dragGroup.setAttribute("transform", formatMatrix(delta));
      inter.moved = true;
      this._renderOverlayForBox(this._transformBBox(startBBox, delta));
      return;
    }

    if (inter.kind === "rotate") {
      const { center, startAngle, startBBox, dragGroup } = inter;
      const angle = Math.atan2(svgPt.y - center.y, svgPt.x - center.x);
      const deg = ((angle - startAngle) * 180) / Math.PI;
      const delta = new DOMMatrix()
        .translate(center.x, center.y)
        .rotate(deg)
        .translate(-center.x, -center.y);
      inter.deltaMatrix = delta;
      dragGroup.setAttribute("transform", formatMatrix(delta));
      inter.moved = true;
      this._renderOverlayForBox(this._transformBBox(startBBox, delta));
    }
  }

  _onPointerCancel(e) {
    if (e.pointerType === "touch") {
      this.touchPointers.delete(e.pointerId);
      if (this.touchPointers.size < 2) this.pinchState = null;
    } else if (e.pointerType === "pen") {
      if (this.activePenId === e.pointerId) {
        this.activePenId = null;
        this.lastPenUpTime = performance.now();
      }
    } else {
      this.mousePointerActive = false;
    }

    if (this.interaction && this.interaction.pointerId === e.pointerId) {
      if (this.interaction.kind === "draw" && this.interaction.points.length >= 1) {
        this._finishDrawing(this.interaction);
        this.interaction = null;
      } else {
        this._cancelActiveInteraction();
      }
    }
  }

  _onPointerUp(e) {
    if (e.pointerType === "touch") {
      this.touchPointers.delete(e.pointerId);
      if (this.touchPointers.size < 2) this.pinchState = null;
    } else if (e.pointerType === "pen") {
      if (this.activePenId === e.pointerId) {
        this.activePenId = null;
        this.lastPenUpTime = performance.now();
      }
    } else {
      this.mousePointerActive = false;
    }

    const inter = this.interaction;
    if (!inter || e.pointerId !== inter.pointerId) return;
    this.interaction = null;

    if (inter.kind === "draw") {
      // Process coalesced samples if present AND always capture exact final lift-off coordinate e
      const coalesced = typeof e.getCoalescedEvents === "function" ? e.getCoalescedEvents() : null;
      if (coalesced && coalesced.length > 0) {
        for (const s of coalesced) {
          this._appendDrawSample(inter, s, { isFinal: false });
        }
      }
      this._appendDrawSample(inter, e, { isFinal: true });
      this._finishDrawing(inter);
      return;
    }

    if (inter.kind === "eraser") {
      if (e.pointerType === "touch") this._hideEraserCursor();
      if (inter.removedEntries.length > 0) {
        this._pushCommand({ type: "remove", entries: inter.removedEntries });
        this._renderOverlay();
        this._emitSelection();
      }
      return;
    }

    if (inter.kind === "marquee") {
      const x1 = Math.min(inter.start.x, inter.current.x);
      const y1 = Math.min(inter.start.y, inter.current.y);
      const x2 = Math.max(inter.start.x, inter.current.x);
      const y2 = Math.max(inter.start.y, inter.current.y);
      this._clearTempOverlayShapes();
      if (x2 - x1 > 4 || y2 - y1 > 4) {
        for (const el of this.getInkPaths()) {
          const b = this._getCachedBBox(el);
          if (b && b.maxX >= x1 && b.minX <= x2 && b.maxY >= y1 && b.minY <= y2) {
            this.selected.add(el);
          }
        }
      }
      this._renderOverlay();
      this._emitSelection();
      return;
    }

    if (inter.kind === "lasso") {
      this._clearTempOverlayShapes();
      if (inter.points.length >= 3) {
        this.selected.clear();
        for (const el of this.getInkPaths()) {
          const b = this._getCachedBBox(el);
          if (!b) continue;
          const center = { x: (b.minX + b.maxX) * 0.5, y: (b.minY + b.maxY) * 0.5 };
          if (pointInPolygon(center, inter.points)) {
            this.selected.add(el);
          }
        }
      }
      this._renderOverlay();
      this._emitSelection();
      return;
    }

    if (inter.kind === "move" || inter.kind === "scale" || inter.kind === "rotate") {
      this._finalizeDragGroup(Boolean(inter.moved), inter);
      this._renderOverlay();
    }
  }

  /* ---------------- Zero-Lag Wet-Ink Canvas + Deferred Batch SVG Commit ---------------- */

  _scheduleWetFlush(delayMs = this._wetFlushDelayMs) {
    clearTimeout(this._wetFlushTimer);
    if (this._pendingWetStrokes.length === 0) {
      this._wetFlushTimer = null;
      return;
    }
    this._wetFlushTimer = setTimeout(() => {
      this._wetFlushTimer = null;
      if (this.isInteracting()) {
        this._scheduleWetFlush(220);
        return;
      }
      this.flushPendingInk();
    }, delayMs);
  }

  _drawPendingStrokeOnCtx(ctx, s) {
    ctx.globalAlpha = s.opacity;
    if (typeof Path2D !== "undefined") {
      try {
        if (!s.path2d) s.path2d = new Path2D(s.dStr);
        if (s.isPressurePen) {
          ctx.fillStyle = s.color;
          ctx.fill(s.path2d);
        } else {
          ctx.strokeStyle = s.color;
          ctx.lineWidth = s.baseWidth;
          ctx.lineCap = "round";
          ctx.lineJoin = "round";
          ctx.stroke(s.path2d);
        }
        return;
      } catch {
        // Fallback below
      }
    }
    const pts = s.simpPts;
    if (!pts || !pts.length) return;
    ctx.strokeStyle = s.color;
    ctx.fillStyle = s.color;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    if (pts.length === 1) {
      const r = s.isPressurePen ? radiusForPressure(s.baseWidth, pts[0].p) : s.baseWidth * 0.5;
      ctx.beginPath();
      ctx.arc(pts[0].x, pts[0].y, Math.max(0.4, r), 0, Math.PI * 2);
      ctx.fill();
      return;
    }
    ctx.lineWidth = s.baseWidth;
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i].x, pts[i].y);
    }
    ctx.stroke();
  }

  _redrawPendingWetCanvas(activeInter = null) {
    if (!this.wetCtx || !this.wetCanvasEl) return;
    this._clearWetCanvas();
    const ctx = this.wetCtx;
    ctx.save();
    ctx.translate(this.panX, this.panY);
    ctx.scale(this.zoom, this.zoom);

    for (let i = 0; i < this._pendingWetStrokes.length; i++) {
      this._drawPendingStrokeOnCtx(ctx, this._pendingWetStrokes[i]);
    }

    if (activeInter && activeInter.points?.length > 0) {
      const pts = activeInter.points;
      ctx.globalAlpha = activeInter.opacity;
      ctx.strokeStyle = activeInter.color;
      ctx.fillStyle = activeInter.color;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      if (pts.length === 1) {
        const r = activeInter.isPressurePen
          ? radiusForPressure(activeInter.baseWidth, pts[0].p)
          : Math.max(0.4, activeInter.baseWidth * 0.5);
        ctx.beginPath();
        ctx.arc(pts[0].x, pts[0].y, r, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.lineWidth = activeInter.baseWidth;
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let i = 1; i < pts.length - 1; i++) {
          const mx = (pts[i].x + pts[i + 1].x) * 0.5;
          const my = (pts[i].y + pts[i + 1].y) * 0.5;
          ctx.quadraticCurveTo(pts[i].x, pts[i].y, mx, my);
        }
        const last = pts[pts.length - 1];
        ctx.lineTo(last.x, last.y);
        ctx.stroke();
      }
    }

    ctx.globalAlpha = 1;
    ctx.restore();
  }

  _startDrawing(svgPt, e) {
    clearTimeout(this._wetFlushTimer);
    this._wetFlushTimer = null;

    const isMarker = this.tool === "marker";
    const isPressurePen =
      !isMarker && this.usePressure && (e.pointerType === "pen" || (e.pressure > 0 && e.pressure !== 0.5));
    const baseW = isMarker ? Math.max(12, this.penStyle.width * 3.5) : this.penStyle.width;
    const hasInitialPressure = e.pressure > 0;
    const p0 = hasInitialPressure
      ? clamp(e.pressure, 0.08, 1.0)
      : e.pointerType === "pen"
        ? 0.30
        : 0.50;
    const opacity = isMarker ? 0.35 : this.penStyle.opacity;
    const pt0 = { x: svgPt.x, y: svgPt.y, p: p0 };
    const st0 = this.svgToStage(svgPt.x, svgPt.y);

    const inter = {
      kind: "draw",
      pointerId: e.pointerId,
      pointerType: e.pointerType,
      isMarker,
      isPressurePen,
      color: this.penStyle.color,
      baseWidth: baseW,
      opacity,
      needsInitialPressureSync: e.pointerType === "pen" && !hasInitialPressure,
      points: [pt0],
      smoothedPt: { ...pt0 },
      lastMidScreen: { ...st0 },
      lastScreen: { ...st0 },
    };
    this.interaction = inter;

    if (this.wetCanvasEl && this.wetCtx) {
      this.wetCanvasEl.style.opacity = "1";
      if (isMarker || opacity < 0.99) {
        this._redrawPendingWetCanvas(inter);
      } else {
        const rPx = isPressurePen
          ? radiusForPressure(baseW, p0) * this.zoom
          : Math.max(0.5, baseW * 0.5 * this.zoom);
        this.wetCtx.globalAlpha = 1;
        this.wetCtx.fillStyle = this.penStyle.color;
        this.wetCtx.strokeStyle = this.penStyle.color;
        this.wetCtx.lineCap = "round";
        this.wetCtx.lineJoin = "round";
        this.wetCtx.beginPath();
        this.wetCtx.arc(st0.x, st0.y, Math.max(0.6, rPx), 0, Math.PI * 2);
        this.wetCtx.fill();
      }
    }
  }

  _appendDrawSample(inter, ev, { isFinal = false } = {}) {
    const rawSvg = this.clientToSvg(ev.clientX, ev.clientY);
    const pts = inter.points;
    const last = pts[pts.length - 1];
    const minStep = isFinal ? 0.03 / this.zoom : Math.max(0.06, 0.22 / this.zoom);
    const dx = rawSvg.x - last.x;
    const dy = rawSvg.y - last.y;
    const svgDist = Math.hypot(dx, dy);

    if (svgDist < minStep) {
      if (isFinal && this.wetCtx && !inter.isMarker && inter.opacity >= 0.99) {
        const tailDist = Math.hypot(inter.lastScreen.x - inter.lastMidScreen.x, inter.lastScreen.y - inter.lastMidScreen.y);
        if (tailDist > 0.05) {
          this.wetCtx.strokeStyle = inter.color;
          this.wetCtx.lineWidth = inter.isPressurePen
            ? Math.max(0.8, radiusForPressure(inter.baseWidth, last.p) * 2 * this.zoom)
            : Math.max(0.8, inter.baseWidth * this.zoom);
          this.wetCtx.beginPath();
          this.wetCtx.moveTo(inter.lastMidScreen.x, inter.lastMidScreen.y);
          this.wetCtx.lineTo(inter.lastScreen.x, inter.lastScreen.y);
          this.wetCtx.stroke();
          inter.lastMidScreen = { ...inter.lastScreen };
        }
      }
      return;
    }

    // Minimal-lag EMA stabilization; snap to exact pointerup position on lift-off
    const screenDist = svgDist * this.zoom;
    const alpha = isFinal ? 1.0 : clamp(0.78 + screenDist * 0.06, 0.78, 0.98);
    const sx = isFinal ? rawSvg.x : inter.smoothedPt.x + (rawSvg.x - inter.smoothedPt.x) * alpha;
    const sy = isFinal ? rawSvg.y : inter.smoothedPt.y + (rawSvg.y - inter.smoothedPt.y) * alpha;
    const rawP = ev.pressure > 0 ? clamp(ev.pressure, 0.05, 1.0) : inter.smoothedPt.p;
    if (inter.needsInitialPressureSync && ev.pressure > 0) {
      inter.needsInitialPressureSync = false;
      pts[0].p = pts[0].p * 0.3 + rawP * 0.7;
    }
    const sp = inter.smoothedPt.p + (rawP - inter.smoothedPt.p) * 0.55;
    inter.smoothedPt = { x: sx, y: sy, p: sp };
    const nextPt = { x: sx, y: sy, p: sp };
    pts.push(nextPt);

    if (this.wetCtx) {
      if (inter.isMarker || inter.opacity < 0.99) {
        this._redrawPendingWetCanvas(inter);
        return;
      }
      const curSt = this.svgToStage(sx, sy);
      const prevSt = inter.lastScreen;
      const endSt = isFinal ? curSt : { x: (prevSt.x + curSt.x) * 0.5, y: (prevSt.y + curSt.y) * 0.5 };
      const segW = inter.isPressurePen
        ? Math.max(0.8, radiusForPressure(inter.baseWidth, sp) * 2 * this.zoom)
        : Math.max(0.8, inter.baseWidth * this.zoom);
      this.wetCtx.strokeStyle = inter.color;
      this.wetCtx.lineWidth = segW;
      this.wetCtx.beginPath();
      this.wetCtx.moveTo(inter.lastMidScreen.x, inter.lastMidScreen.y);
      this.wetCtx.quadraticCurveTo(prevSt.x, prevSt.y, endSt.x, endSt.y);
      this.wetCtx.stroke();
      inter.lastMidScreen = endSt;
      inter.lastScreen = curSt;
    }
  }

  _continueDrawing(e) {
    const inter = this.interaction;
    if (!inter || inter.kind !== "draw") return;
    const coalesced = typeof e.getCoalescedEvents === "function" ? e.getCoalescedEvents() : null;
    const samples = coalesced && coalesced.length > 0 ? coalesced : [e];
    for (const s of samples) {
      this._appendDrawSample(inter, s, { isFinal: false });
    }
  }

  _finishDrawing(inter) {
    const rawPts = inter.points;
    if (!rawPts || rawPts.length === 0) return;

    const prevCanUndo = this.canUndo();
    const wasEmpty = !this.hasContent();
    const simpPts = simplifyStrokePoints(rawPts, Math.max(0.08, 0.20 / this.zoom));
    const isPressureStroke = inter.isPressurePen && simpPts.length >= 1;
    const dStr = isPressureStroke
      ? buildPressureOutlineSvgD(simpPts, inter.baseWidth)
      : pointsToSmoothSvgD(simpPts);
    const analyticBBox = isPressureStroke
      ? computeAnalyticStrokeBBox(simpPts, Math.max(1.5, inter.baseWidth * 0.85), 0)
      : computeAnalyticStrokeBBox(simpPts, 0.75, inter.baseWidth);

    if (this.historyIdx < this.cmdHistory.length - 1) {
      this.cmdHistory = this.cmdHistory.slice(0, this.historyIdx + 1);
    }

    const strokeDesc = {
      id: `draw-${Date.now().toString(36)}-${this.idCounter++}`,
      simpPts,
      dStr,
      analyticBBox,
      isMarker: inter.isMarker,
      isPressurePen: isPressureStroke,
      color: inter.color,
      baseWidth: inter.baseWidth,
      opacity: inter.opacity,
      path2d: null,
    };
    this._pendingWetStrokes.push(strokeDesc);

    if (inter.isMarker || inter.opacity < 0.99) {
      this._redrawPendingWetCanvas(null);
    }

    if (!prevCanUndo) {
      this.onHistoryChange(true, false);
    }
    if (wasEmpty) {
      this.onContentChange();
    }

    this._scheduleWetFlush(inter.isMarker ? 180 : this._wetFlushDelayMs);
  }

  flushPendingInk() {
    clearTimeout(this._wetFlushTimer);
    this._wetFlushTimer = null;

    if (this._pendingWetStrokes.length === 0) {
      return false;
    }

    const batch = this._pendingWetStrokes;
    this._pendingWetStrokes = [];
    const fgFrag = document.createDocumentFragment();
    const bgMarkers = [];
    const cmds = [];

    for (let i = 0; i < batch.length; i++) {
      const s = batch[i];
      const pathEl = document.createElementNS(SVG_NS, "path");
      pathEl.setAttribute("id", s.id);
      if (s.isPressurePen) {
        pathEl.setAttribute("data-engine", "pen-pressure");
        pathEl.setAttribute("data-base-width", s.baseWidth.toFixed(2));
        pathEl.setAttribute("fill", s.color);
        pathEl.setAttribute("stroke", s.color);
        pathEl.setAttribute("stroke-width", "0");
        pathEl.setAttribute("stroke-linejoin", "round");
        pathEl.setAttribute("stroke-linecap", "round");
        pathEl.setAttribute("paint-order", "stroke fill");
        pathEl.setAttribute("d", s.dStr);
        this._pressureData.set(pathEl, { points: s.simpPts, baseWidth: s.baseWidth });
      } else {
        pathEl.setAttribute("data-engine", "drawn");
        pathEl.setAttribute("fill", "none");
        pathEl.setAttribute("stroke", s.color);
        pathEl.setAttribute("stroke-width", s.baseWidth.toFixed(2));
        pathEl.setAttribute("stroke-linecap", "round");
        pathEl.setAttribute("stroke-linejoin", "round");
        pathEl.setAttribute("d", s.dStr);
      }
      if (s.opacity < 0.99) {
        pathEl.setAttribute("opacity", s.opacity.toFixed(2));
      }
      if (s.analyticBBox) {
        this._bboxCache.set(pathEl, s.analyticBBox);
      }

      if (s.isMarker) {
        bgMarkers.push({ el: pathEl, s });
      } else {
        fgFrag.appendChild(pathEl);
        cmds.push({
          type: "add",
          entries: [{ el: pathEl, parent: this.inkLayer, nextSibling: null }],
        });
      }
    }

    for (let i = 0; i < bgMarkers.length; i++) {
      const { el } = bgMarkers[i];
      const nextSibling = this.inkLayer.firstChild || null;
      if (nextSibling) {
        this.inkLayer.insertBefore(el, nextSibling);
      } else {
        this.inkLayer.appendChild(el);
      }
      cmds.unshift({
        type: "add",
        entries: [{ el, parent: this.inkLayer, nextSibling }],
      });
    }

    if (fgFrag.childNodes.length > 0) {
      this.inkLayer.appendChild(fgFrag);
    }

    this._clearWetCanvas();

    if (this.historyIdx < this.cmdHistory.length - 1) {
      this.cmdHistory = this.cmdHistory.slice(0, this.historyIdx + 1);
    }
    for (let i = 0; i < cmds.length; i++) {
      this.cmdHistory.push(cmds[i]);
      if (this.cmdHistory.length > MAX_HISTORY) {
        this.cmdHistory.shift();
      }
    }
    this.historyIdx = this.cmdHistory.length - 1;
    this.onHistoryChange(this.canUndo(), this.canRedo());
    this.onContentChange();
    return true;
  }

  /* ---------------- Adjustable Swept-Capsule Spatial Eraser ---------------- */

  _eraseAlongSegment(p0, p1) {
    const rSvg = Math.max(1.5, (this.eraserSize * 0.5) / this.zoom);
    const rSq = rSvg * rSvg;
    const capMinX = Math.min(p0.x, p1.x) - rSvg;
    const capMaxX = Math.max(p0.x, p1.x) + rSvg;
    const capMinY = Math.min(p0.y, p1.y) - rSvg;
    const capMaxY = Math.max(p0.y, p1.y) + rSvg;

    const segLen = Math.hypot(p1.x - p0.x, p1.y - p0.y);
    const stepSpacing = Math.max(1.2, rSvg * 0.48);
    const nSteps = Math.max(1, Math.min(28, Math.ceil(segLen / stepSpacing)));

    // Precompute probe rings for narrowphase SVG geometry tests (at most 5 probes per step)
    const r65 = rSvg * 0.65;
    const r92 = rSvg * 0.92;
    const probeOffsets = rSvg > 2.4
      ? [[0, 0], [r65, 0], [-r65, 0], [0, r65], [0, -r65], [r92, r92 * 0.4], [-r92, -r92 * 0.4]]
      : [[0, 0]];

    const children = Array.from(this.inkLayer.children);
    const toRemove = [];

    for (let i = 0; i < children.length; i++) {
      const el = children[i];
      if (!el.matches?.("path, polyline, polygon, line, circle, ellipse, rect")) continue;
      const box = this._getCachedBBox(el);
      if (!box) continue;
      if (box.maxX < capMinX || box.minX > capMaxX || box.maxY < capMinY || box.minY > capMaxY) {
        continue;
      }
      if (distSqSegToAABB(p0.x, p0.y, p1.x, p1.y, box) > rSq) {
        continue;
      }

      // Tiny dots/glyphs strictly enveloped near segment hit cleanly
      const smallDot = box.width <= rSvg * 1.45 && box.height <= rSvg * 1.45;
      let hit = smallDot;

      if (!hit && typeof el.isPointInFill === "function") {
        const fill = el.getAttribute("fill");
        const stroke = el.getAttribute("stroke");
        const useFill = fill && fill !== "none";
        const useStroke = stroke && stroke !== "none" && box.sw > 0;
        const invM = box.invMatrix;

        for (let s = 0; s <= nSteps && !hit; s++) {
          const t = nSteps === 0 ? 0 : s / nSteps;
          const cx = p0.x + (p1.x - p0.x) * t;
          const cy = p0.y + (p1.y - p0.y) * t;
          for (const [ox, oy] of probeOffsets) {
            const px = cx + ox;
            const py = cy + oy;
            if (px < box.minX || px > box.maxX || py < box.minY || py > box.maxY) continue;
            const localPt = invM.isIdentity ? { x: px, y: py } : new DOMPoint(px, py).matrixTransform(invM);
            if ((useFill && el.isPointInFill(localPt)) || (useStroke && el.isPointInStroke(localPt))) {
              hit = true;
              break;
            }
          }
        }
      } else if (!hit) {
        hit = true;
      }

      if (hit) {
        toRemove.push({ el, parent: el.parentNode || this.inkLayer, nextSibling: el.nextSibling });
      }
    }

    if (toRemove.length > 0) {
      for (const entry of toRemove) {
        this.selected.delete(entry.el);
        this._invalidateBBox(entry.el);
        entry.el.remove();
        if (this.interaction?.removedEntries) {
          this.interaction.removedEntries.push(entry);
        }
      }
    }
  }

  /* ---------------- Selection Transform Group ---------------- */

  _createDragGroup() {
    const startBBox = this._computeSelectionBBox();
    const dragGroup = document.createElementNS(SVG_NS, "g");
    dragGroup.setAttribute("id", "active-drag-group");

    const ordered = this.getInkPaths().filter((el) => this.selected.has(el));
    const items = ordered.map((el) => ({
      el,
      parent: el.parentNode || this.inkLayer,
      nextSibling: el.nextSibling,
      startAttr: el.getAttribute("transform"),
      startMatrix: parseMatrix(el),
    }));

    this.inkLayer.appendChild(dragGroup);
    for (const item of items) {
      dragGroup.appendChild(item.el);
    }
    return { dragGroup, items, startBBox, deltaMatrix: new DOMMatrix() };
  }

  _finalizeDragGroup(applyTransform, inter = this.interaction) {
    if (!inter || !inter.dragGroup) return;
    const { dragGroup, items, deltaMatrix } = inter;
    const delta = deltaMatrix || new DOMMatrix();
    const changes = [];

    for (let i = items.length - 1; i >= 0; i--) {
      const item = items[i];
      if (applyTransform) {
        const nextStr = formatMatrix(delta.multiply(item.startMatrix));
        item.el.setAttribute("transform", nextStr);
        changes.push({ el: item.el, attr: "transform", prev: item.startAttr, next: nextStr });
        this._invalidateBBox(item.el);
      }
      const targetParent = item.parent || this.inkLayer;
      if (item.nextSibling && item.nextSibling.parentNode === targetParent) {
        targetParent.insertBefore(item.el, item.nextSibling);
      } else {
        targetParent.appendChild(item.el);
      }
    }
    dragGroup.remove();

    if (applyTransform && changes.length > 0) {
      this._pushCommand({ type: "attrs", changes });
    }
  }

  _transformBBox(box, matrix) {
    if (!box) return null;
    const tb = transformBBoxLocal(box, matrix, 0);
    return {
      x: tb.x,
      y: tb.y,
      width: Math.max(12, tb.width),
      height: Math.max(12, tb.height),
    };
  }

  _startMoveSelected(svgPt, e) {
    const groupData = this._createDragGroup();
    this.interaction = {
      kind: "move",
      pointerId: e.pointerId,
      pointerType: e.pointerType,
      start: svgPt,
      ...groupData,
      moved: false,
    };
  }

  _startHandleTransform(role, svgPt, e) {
    const box = this._computeSelectionBBox();
    if (!box) return;
    const groupData = this._createDragGroup();

    if (role === "rotate") {
      const center = { x: box.x + box.width / 2, y: box.y + box.height / 2 };
      const startAngle = Math.atan2(svgPt.y - center.y, svgPt.x - center.x);
      this.interaction = {
        kind: "rotate",
        pointerId: e.pointerId,
        pointerType: e.pointerType,
        center,
        startAngle,
        ...groupData,
        moved: false,
      };
      return;
    }

    const anchors = {
      nw: { x: box.x + box.width, y: box.y + box.height },
      ne: { x: box.x, y: box.y + box.height },
      sw: { x: box.x + box.width, y: box.y },
      se: { x: box.x, y: box.y },
    };
    const anchor = anchors[role] || anchors.nw;
    const origDist = Math.max(8, Math.hypot(svgPt.x - anchor.x, svgPt.y - anchor.y));
    this.interaction = {
      kind: "scale",
      pointerId: e.pointerId,
      pointerType: e.pointerType,
      anchor,
      origDist,
      ...groupData,
      moved: false,
    };
  }

  /* ---------------- Selection Box & Preview Overlay ---------------- */

  _computeSelectionBBox() {
    if (this.selected.size === 0) return null;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const el of this.selected) {
      if (!this.inkLayer.contains(el)) continue;
      const b = this._getCachedBBox(el);
      if (!b) continue;
      minX = Math.min(minX, b.minX);
      minY = Math.min(minY, b.minY);
      maxX = Math.max(maxX, b.maxX);
      maxY = Math.max(maxY, b.maxY);
    }
    if (!isFinite(minX)) return null;
    const pad = 6;
    return {
      x: minX - pad,
      y: minY - pad,
      width: Math.max(12, maxX - minX + pad * 2),
      height: Math.max(12, maxY - minY + pad * 2),
    };
  }

  _clearTempOverlayShapes() {
    this.overlayLayer.querySelectorAll("[data-temp='1']").forEach((n) => n.remove());
  }

  _renderMarqueePreview(p1, p2) {
    this._clearTempOverlayShapes();
    const rect = document.createElementNS(SVG_NS, "rect");
    rect.setAttribute("data-temp", "1");
    rect.setAttribute("x", String(Math.min(p1.x, p2.x)));
    rect.setAttribute("y", String(Math.min(p1.y, p2.y)));
    rect.setAttribute("width", String(Math.abs(p2.x - p1.x)));
    rect.setAttribute("height", String(Math.abs(p2.y - p1.y)));
    rect.setAttribute("fill", "rgba(37, 99, 235, 0.10)");
    rect.setAttribute("stroke", "#2563eb");
    rect.setAttribute("stroke-width", String(1.5 / this.zoom));
    rect.setAttribute("stroke-dasharray", `${5 / this.zoom} ${3 / this.zoom}`);
    this.overlayLayer.appendChild(rect);
  }

  _renderLassoPreview(pts) {
    this._clearTempOverlayShapes();
    const poly = document.createElementNS(SVG_NS, "polygon");
    poly.setAttribute("data-temp", "1");
    poly.setAttribute("points", pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" "));
    poly.setAttribute("fill", "rgba(37, 99, 235, 0.10)");
    poly.setAttribute("stroke", "#2563eb");
    poly.setAttribute("stroke-width", String(1.5 / this.zoom));
    poly.setAttribute("stroke-dasharray", `${5 / this.zoom} ${3 / this.zoom}`);
    this.overlayLayer.appendChild(poly);
  }

  _renderOverlay() {
    if (this.selected.size === 0 || !["select", "lasso"].includes(this.tool)) {
      this.overlayLayer.innerHTML = "";
      return;
    }
    const box = this._computeSelectionBBox();
    this._renderOverlayForBox(box);
  }

  _renderOverlayForBox(box) {
    this.overlayLayer.innerHTML = "";
    if (!box || this.selected.size === 0 || !["select", "lasso"].includes(this.tool)) {
      return;
    }

    const invScale = 1 / this.zoom;
    const sw = 1.5 * invScale;
    const handleR = 6 * invScale;

    const rect = document.createElementNS(SVG_NS, "rect");
    rect.setAttribute("x", String(box.x));
    rect.setAttribute("y", String(box.y));
    rect.setAttribute("width", String(box.width));
    rect.setAttribute("height", String(box.height));
    rect.setAttribute("fill", "none");
    rect.setAttribute("stroke", "#2563eb");
    rect.setAttribute("stroke-width", String(sw));
    rect.setAttribute("stroke-dasharray", `${5 * invScale} ${3 * invScale}`);
    rect.setAttribute("pointer-events", "none");
    this.overlayLayer.appendChild(rect);

    const topCx = box.x + box.width / 2;
    const rotY = box.y - 22 * invScale;
    const stem = document.createElementNS(SVG_NS, "line");
    stem.setAttribute("x1", String(topCx));
    stem.setAttribute("y1", String(box.y));
    stem.setAttribute("x2", String(topCx));
    stem.setAttribute("y2", String(rotY));
    stem.setAttribute("stroke", "#2563eb");
    stem.setAttribute("stroke-width", String(sw));
    stem.setAttribute("pointer-events", "none");
    this.overlayLayer.appendChild(stem);

    const rotHandle = document.createElementNS(SVG_NS, "circle");
    rotHandle.setAttribute("cx", String(topCx));
    rotHandle.setAttribute("cy", String(rotY));
    rotHandle.setAttribute("r", String(handleR * 1.15));
    rotHandle.setAttribute("fill", "#ffffff");
    rotHandle.setAttribute("stroke", "#2563eb");
    rotHandle.setAttribute("stroke-width", String(sw * 1.2));
    rotHandle.setAttribute("data-handle", "rotate");
    rotHandle.style.cursor = "grab";
    this.overlayLayer.appendChild(rotHandle);

    const corners = [
      ["nw", box.x, box.y, "nwse-resize"],
      ["ne", box.x + box.width, box.y, "nesw-resize"],
      ["sw", box.x, box.y + box.height, "nesw-resize"],
      ["se", box.x + box.width, box.y + box.height, "nwse-resize"],
    ];
    for (const [role, cx, cy, cursor] of corners) {
      const h = document.createElementNS(SVG_NS, "rect");
      h.setAttribute("x", String(cx - handleR));
      h.setAttribute("y", String(cy - handleR));
      h.setAttribute("width", String(handleR * 2));
      h.setAttribute("height", String(handleR * 2));
      h.setAttribute("rx", String(2 * invScale));
      h.setAttribute("fill", "#ffffff");
      h.setAttribute("stroke", "#2563eb");
      h.setAttribute("stroke-width", String(sw * 1.2));
      h.setAttribute("data-handle", role);
      h.style.cursor = cursor;
      this.overlayLayer.appendChild(h);
    }
  }
}
