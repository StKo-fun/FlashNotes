/**
 * Interactive iPad/Apple Pencil-ready SVG Vector Editor with multi-page snapshot support.
 * Supports freehand pen/marker drawing, lasso/marquee/tap selection,
 * move/scale/rotate via DOMMatrix, stroke width/color/opacity editing,
 * eraser, pinch-zoom & pan, palm rejection, and 50-step Undo/Redo per page.
 */

const SVG_NS = "http://www.w3.org/2000/svg";
const MAX_HISTORY = 50;

function parseMatrix(el) {
  const attr = el.getAttribute("transform");
  if (!attr) return new DOMMatrix();
  try {
    return new DOMMatrix(attr);
  } catch {
    return new DOMMatrix();
  }
}

function formatMatrix(m) {
  const r = (v) => Math.round(v * 10000) / 10000;
  return `matrix(${r(m.a)} ${r(m.b)} ${r(m.c)} ${r(m.d)} ${r(m.e)} ${r(m.f)})`;
}

function getSvgBBoxInRoot(el, svgEl) {
  const bbox = el.getBBox();
  const ctm = el.getCTM();
  const svgCtm = svgEl.getCTM();
  if (!ctm || !svgCtm) {
    return { x: bbox.x, y: bbox.y, width: bbox.width, height: bbox.height };
  }
  const rel = svgCtm.inverse().multiply(ctm);
  const corners = [
    new DOMPoint(bbox.x, bbox.y).matrixTransform(rel),
    new DOMPoint(bbox.x + bbox.width, bbox.y).matrixTransform(rel),
    new DOMPoint(bbox.x, bbox.y + bbox.height).matrixTransform(rel),
    new DOMPoint(bbox.x + bbox.width, bbox.y + bbox.height).matrixTransform(rel),
  ];
  const xs = corners.map((p) => p.x);
  const ys = corners.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  return { x: minX, y: minY, width: maxX - minX, height: maxY - minY };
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

function pointsToSmoothSvgD(points) {
  if (points.length === 0) return "";
  if (points.length === 1) {
    const p = points[0];
    return `M${p.x.toFixed(1)} ${p.y.toFixed(1)} L${(p.x + 0.1).toFixed(1)} ${p.y.toFixed(1)}`;
  }
  if (points.length === 2) {
    return `M${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)} L${points[1].x.toFixed(1)} ${points[1].y.toFixed(1)}`;
  }
  const parts = [`M${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`];
  for (let i = 1; i < points.length - 1; i++) {
    const midX = (points[i].x + points[i + 1].x) / 2;
    const midY = (points[i].y + points[i + 1].y) / 2;
    parts.push(`Q${points[i].x.toFixed(1)} ${points[i].y.toFixed(1)} ${midX.toFixed(1)} ${midY.toFixed(1)}`);
  }
  const last = points[points.length - 1];
  parts.push(`L${last.x.toFixed(1)} ${last.y.toFixed(1)}`);
  return parts.join(" ");
}

export class VectorEditor {
  constructor({ stageEl, viewportEl, svgEl, onSelectionChange, onHistoryChange, onZoomChange, onContentChange }) {
    this.stageEl = stageEl;
    this.viewportEl = viewportEl;
    this.svgEl = svgEl;
    this.inkLayer = svgEl.querySelector("#ink-layer");
    this.overlayLayer = svgEl.querySelector("#editor-overlay");

    this.onSelectionChange = onSelectionChange || (() => {});
    this.onHistoryChange = onHistoryChange || (() => {});
    this.onZoomChange = onZoomChange || (() => {});
    this.onContentChange = onContentChange || (() => {});

    this.width = 1200;
    this.height = 900;
    this.zoom = 1;
    this.panX = 24;
    this.panY = 24;

    this.tool = "select"; // select | lasso | pen | marker | eraser | pan
    this.pencilOnly = false;
    this.usePressure = true;
    this.penStyle = {
      color: "#1a1a2e",
      width: 3.0,
      opacity: 1.0,
    };

    this.selected = new Set();
    this.history = [];
    this.historyIdx = -1;
    this.idCounter = 1;

    this.activePointers = new Map();
    this.pinchState = null;
    this.interaction = null;
    this.spacePressed = false;

    this._bindEvents();
    this.resetHistory();
    this.fitToScreen();
  }

  _bindEvents() {
    this.stageEl.addEventListener("pointerdown", (e) => this._onPointerDown(e));
    this.stageEl.addEventListener("dblclick", (e) => this._onDoubleClick(e));
    window.addEventListener("pointermove", (e) => this._onPointerMove(e));
    window.addEventListener("pointerup", (e) => this._onPointerUp(e));
    window.addEventListener("pointercancel", (e) => this._onPointerUp(e));

    this.stageEl.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const rect = this.stageEl.getBoundingClientRect();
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

  setTool(tool) {
    this.tool = tool;
    this.stageEl.style.cursor =
      tool === "pan" ? "grab" : tool === "pen" || tool === "marker" ? "crosshair" : "default";
    this._renderOverlay();
  }

  setPencilOnly(enabled) {
    this.pencilOnly = Boolean(enabled);
  }

  setUsePressure(enabled) {
    this.usePressure = Boolean(enabled);
  }

  setDimensions(width, height) {
    this.width = width;
    this.height = height;
    this.svgEl.setAttribute("width", String(width));
    this.svgEl.setAttribute("height", String(height));
    this.svgEl.setAttribute("viewBox", `0 0 ${width} ${height}`);
  }

  loadInkContent({ width, height, inkHtml, engine = "drawn", resetZoom = true }) {
    this.setDimensions(width, height);
    this.inkLayer.setAttribute("data-engine", engine);
    this.inkLayer.innerHTML = inkHtml;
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
    return {
      width: this.width,
      height: this.height,
      inkHtml: this.inkLayer.innerHTML,
      engine: this.inkLayer.getAttribute("data-engine") || "drawn",
      history: [...this.history],
      historyIdx: this.historyIdx,
    };
  }

  loadPageSnapshot(snapshot, { resetZoom = true } = {}) {
    if (!snapshot) return;
    this.setDimensions(snapshot.width || 1200, snapshot.height || 900);
    this.inkLayer.setAttribute("data-engine", snapshot.engine || "drawn");
    this.inkLayer.innerHTML = snapshot.inkHtml || "";
    this.selected.clear();
    this._renderOverlay();
    if (Array.isArray(snapshot.history) && snapshot.history.length > 0) {
      this.history = [...snapshot.history];
      this.historyIdx = Math.max(0, Math.min(snapshot.historyIdx ?? 0, this.history.length - 1));
    } else {
      this.history = [this.inkLayer.innerHTML];
      this.historyIdx = 0;
    }
    this.onHistoryChange(this.canUndo(), this.canRedo());
    if (resetZoom) {
      this.fitToScreen();
    }
    this._emitSelection();
  }

  getInkPaths() {
    return Array.from(this.inkLayer.querySelectorAll("path, polyline, polygon, line, circle, ellipse, rect"));
  }

  getPathCount() {
    return this.getInkPaths().length;
  }

  hasContent() {
    return this.getInkPaths().length > 0;
  }

  applyTransform() {
    this.viewportEl.style.transform = `translate(${this.panX}px, ${this.panY}px) scale(${this.zoom})`;
    this.onZoomChange(this.zoom);
  }

  setZoom(newZoom, pivotX = null, pivotY = null) {
    const clamped = Math.max(0.15, Math.min(6.0, newZoom));
    if (pivotX === null || pivotY === null) {
      const rect = this.stageEl.getBoundingClientRect();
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
    const rect = this.stageEl.getBoundingClientRect();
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
    const ctm = this.svgEl.getScreenCTM();
    if (!ctm) return { x: 0, y: 0 };
    const pt = new DOMPoint(clientX, clientY).matrixTransform(ctm.inverse());
    return { x: pt.x, y: pt.y };
  }

  /* ---------------- History (Undo / Redo) ---------------- */

  resetHistory() {
    this.history = [this.inkLayer.innerHTML];
    this.historyIdx = 0;
    this.onHistoryChange(this.canUndo(), this.canRedo());
  }

  commitHistory() {
    const snap = this.inkLayer.innerHTML;
    if (this.history[this.historyIdx] === snap) return;
    this.history = this.history.slice(0, this.historyIdx + 1);
    this.history.push(snap);
    if (this.history.length > MAX_HISTORY) {
      this.history.shift();
    }
    this.historyIdx = this.history.length - 1;
    this.onHistoryChange(this.canUndo(), this.canRedo());
    this.onContentChange();
  }

  canUndo() {
    return this.historyIdx > 0;
  }

  canRedo() {
    return this.historyIdx < this.history.length - 1;
  }

  undo() {
    if (!this.canUndo()) return;
    this.historyIdx -= 1;
    this.inkLayer.innerHTML = this.history[this.historyIdx];
    this.selected.clear();
    this._renderOverlay();
    this._emitSelection();
    this.onHistoryChange(this.canUndo(), this.canRedo());
    this.onContentChange();
  }

  redo() {
    if (!this.canRedo()) return;
    this.historyIdx += 1;
    this.inkLayer.innerHTML = this.history[this.historyIdx];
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
    this.selected = new Set(this.getInkPaths());
    this._renderOverlay();
    this._emitSelection();
  }

  deselectAll() {
    this.selected.clear();
    this._renderOverlay();
    this._emitSelection();
  }

  selectSameColor(targetColor = null) {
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
    if (engine === "vtracer") {
      return el.getAttribute("fill") || el.getAttribute("stroke") || "#1a1a2e";
    }
    const stroke = el.getAttribute("stroke");
    if (stroke && stroke !== "none") return stroke;
    return el.getAttribute("fill") || "#1a1a2e";
  }

  getElementStrokeWidth(el) {
    return parseFloat(el.getAttribute("stroke-width") || "0");
  }

  setSelectedStrokeWidth(widthPx) {
    const val = Math.max(0, Math.min(48, Number(widthPx)));
    if (this.selected.size === 0) {
      this.penStyle.width = Math.max(0.5, val);
      return;
    }
    for (const el of this.selected) {
      if (el.getAttribute("data-engine") === "vtracer") {
        const fill = el.getAttribute("fill") || "#1a1a2e";
        el.setAttribute("stroke", fill);
        el.setAttribute("stroke-linejoin", "round");
        el.setAttribute("stroke-linecap", "round");
        el.setAttribute("paint-order", "stroke fill");
      }
      el.setAttribute("stroke-width", val.toFixed(2));
    }
    this.commitHistory();
    this._renderOverlay();
    this._emitSelection();
  }

  setSelectedColor(hexColor) {
    if (this.selected.size === 0) {
      this.penStyle.color = hexColor;
      return;
    }
    for (const el of this.selected) {
      const engine = el.getAttribute("data-engine");
      if (engine === "vtracer") {
        el.setAttribute("fill", hexColor);
        el.setAttribute("stroke", hexColor);
      } else {
        const fill = el.getAttribute("fill");
        if (fill && fill !== "none") {
          el.setAttribute("fill", hexColor);
        }
        el.setAttribute("stroke", hexColor);
      }
    }
    this.commitHistory();
    this._emitSelection();
  }

  setSelectedOpacity(opacity01) {
    const val = Math.max(0.05, Math.min(1.0, Number(opacity01)));
    if (this.selected.size === 0) {
      this.penStyle.opacity = val;
      return;
    }
    for (const el of this.selected) {
      el.setAttribute("opacity", val.toFixed(2));
    }
    this.commitHistory();
    this._emitSelection();
  }

  nudgeSelected(dx, dy) {
    if (this.selected.size === 0) return;
    const delta = new DOMMatrix().translate(dx, dy);
    for (const el of this.selected) {
      const next = delta.multiply(parseMatrix(el));
      el.setAttribute("transform", formatMatrix(next));
    }
    this.commitHistory();
    this._renderOverlay();
  }

  duplicateSelected() {
    if (this.selected.size === 0) return;
    const copies = [];
    const delta = new DOMMatrix().translate(18, 18);
    for (const el of this.selected) {
      const clone = el.cloneNode(true);
      clone.setAttribute("id", `dup-${Date.now().toString(36)}-${this.idCounter++}`);
      const next = delta.multiply(parseMatrix(clone));
      clone.setAttribute("transform", formatMatrix(next));
      this.inkLayer.appendChild(clone);
      copies.push(clone);
    }
    this.selected = new Set(copies);
    this.commitHistory();
    this._renderOverlay();
    this._emitSelection();
  }

  deleteSelected() {
    if (this.selected.size === 0) return;
    for (const el of this.selected) {
      el.remove();
    }
    this.selected.clear();
    this.commitHistory();
    this._renderOverlay();
    this._emitSelection();
  }

  bringToFront() {
    if (this.selected.size === 0) return;
    for (const el of this.selected) {
      this.inkLayer.appendChild(el);
    }
    this.commitHistory();
  }

  sendToBack() {
    if (this.selected.size === 0) return;
    const first = this.inkLayer.firstChild;
    for (const el of this.selected) {
      this.inkLayer.insertBefore(el, first);
    }
    this.commitHistory();
  }

  /* ---------------- Pointer & Gesture Handling ---------------- */

  _onDoubleClick(e) {
    if (this.tool !== "select") return;
    const hitEl = e.target?.closest?.(
      "#ink-layer path, #ink-layer polyline, #ink-layer polygon, #ink-layer line, #ink-layer circle, #ink-layer ellipse, #ink-layer rect"
    );
    if (!hitEl) return;
    const refBox = getSvgBBoxInRoot(hitEl, this.svgEl);
    const yMin = refBox.y - 6;
    const yMax = refBox.y + refBox.height + 6;
    this.selected = new Set(
      this.getInkPaths().filter((el) => {
        const b = getSvgBBoxInRoot(el, this.svgEl);
        return b.y + b.height >= yMin && b.y <= yMax;
      })
    );
    this._renderOverlay();
    this._emitSelection();
  }

  _onPointerDown(e) {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY, type: e.pointerType });

    if (this.activePointers.size === 2) {
      this._finalizeDragGroup(false);
      this.interaction = null;
      this._clearTempOverlayShapes();
      const pts = Array.from(this.activePointers.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      const rect = this.stageEl.getBoundingClientRect();
      const midX = (pts[0].x + pts[1].x) / 2 - rect.left;
      const midY = (pts[0].y + pts[1].y) / 2 - rect.top;
      this.pinchState = {
        startDist: Math.max(10, dist),
        startZoom: this.zoom,
        startPanX: this.panX,
        startPanY: this.panY,
        startMidX: midX,
        startMidY: midY,
      };
      return;
    }

    if (this.activePointers.size > 2) return;

    const isDrawingOrErasingTool = ["pen", "marker", "eraser"].includes(this.tool);
    if (
      this.tool === "pan" ||
      this.spacePressed ||
      (this.pencilOnly && isDrawingOrErasingTool && e.pointerType === "touch")
    ) {
      this.interaction = {
        kind: "pan",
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

    if (this.tool === "eraser") {
      this.interaction = { kind: "eraser", erasedAny: false };
      this._eraseAtClientPoint(e.clientX, e.clientY);
      return;
    }

    if (this.tool === "lasso") {
      this.interaction = { kind: "lasso", points: [svgPt] };
      this._renderLassoPreview([svgPt]);
      return;
    }

    const handleRole = e.target?.getAttribute?.("data-handle");
    if (handleRole && this.selected.size > 0) {
      this._startHandleTransform(handleRole, svgPt);
      return;
    }

    const hitEl = e.target?.closest?.(
      "#ink-layer path, #ink-layer polyline, #ink-layer polygon, #ink-layer line, #ink-layer circle, #ink-layer ellipse, #ink-layer rect"
    );
    if (hitEl) {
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
      this._startMoveSelected(svgPt);
      return;
    }

    const box = this._computeSelectionBBox();
    if (
      box &&
      svgPt.x >= box.x &&
      svgPt.x <= box.x + box.width &&
      svgPt.y >= box.y &&
      svgPt.y <= box.y + box.height
    ) {
      this._startMoveSelected(svgPt);
      return;
    }

    if (!e.shiftKey) {
      this.selected.clear();
      this._emitSelection();
    }
    this.interaction = { kind: "marquee", start: svgPt, current: svgPt };
    this._renderMarqueePreview(svgPt, svgPt);
  }

  _onPointerMove(e) {
    if (!this.activePointers.has(e.pointerId)) return;
    this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY, type: e.pointerType });

    if (this.activePointers.size === 2 && this.pinchState) {
      const pts = Array.from(this.activePointers.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      const rect = this.stageEl.getBoundingClientRect();
      const midX = (pts[0].x + pts[1].x) / 2 - rect.left;
      const midY = (pts[0].y + pts[1].y) / 2 - rect.top;
      const newZoom = Math.max(0.15, Math.min(6.0, this.pinchState.startZoom * (dist / this.pinchState.startDist)));
      const worldX = (this.pinchState.startMidX - this.pinchState.startPanX) / this.pinchState.startZoom;
      const worldY = (this.pinchState.startMidY - this.pinchState.startPanY) / this.pinchState.startZoom;
      this.zoom = newZoom;
      this.panX = midX - worldX * newZoom;
      this.panY = midY - worldY * newZoom;
      this.applyTransform();
      this._renderOverlay();
      return;
    }

    if (!this.interaction) return;

    if (this.interaction.kind === "pan") {
      this.panX = this.interaction.startPanX + (e.clientX - this.interaction.startX);
      this.panY = this.interaction.startPanY + (e.clientY - this.interaction.startY);
      this.applyTransform();
      return;
    }

    const svgPt = this.clientToSvg(e.clientX, e.clientY);

    if (this.interaction.kind === "draw") {
      const pts = this.interaction.points;
      const last = pts[pts.length - 1];
      if (Math.hypot(svgPt.x - last.x, svgPt.y - last.y) >= 1.5) {
        pts.push(svgPt);
        if (e.pointerType === "pen" && this.usePressure && e.pressure > 0) {
          this.interaction.pressures.push(e.pressure);
        }
        this.interaction.pathEl.setAttribute("d", pointsToSmoothSvgD(pts));
      }
      return;
    }

    if (this.interaction.kind === "eraser") {
      this._eraseAtClientPoint(e.clientX, e.clientY);
      return;
    }

    if (this.interaction.kind === "marquee") {
      this.interaction.current = svgPt;
      this._renderMarqueePreview(this.interaction.start, svgPt);
      return;
    }

    if (this.interaction.kind === "lasso") {
      const pts = this.interaction.points;
      const last = pts[pts.length - 1];
      if (Math.hypot(svgPt.x - last.x, svgPt.y - last.y) >= 4) {
        pts.push(svgPt);
        this._renderLassoPreview(pts);
      }
      return;
    }

    if (this.interaction.kind === "move") {
      const dx = svgPt.x - this.interaction.start.x;
      const dy = svgPt.y - this.interaction.start.y;
      const delta = new DOMMatrix().translate(dx, dy);
      this.interaction.deltaMatrix = delta;
      this.interaction.dragGroup.setAttribute("transform", formatMatrix(delta));
      this.interaction.moved = Math.hypot(dx, dy) > 0.5;
      this._renderOverlayForBox(
        this._transformBBox(this.interaction.startBBox, delta)
      );
      return;
    }

    if (this.interaction.kind === "scale") {
      const { anchor, origDist, startBBox, dragGroup } = this.interaction;
      const curDist = Math.max(8, Math.hypot(svgPt.x - anchor.x, svgPt.y - anchor.y));
      const s = Math.max(0.1, Math.min(10.0, curDist / origDist));
      const delta = new DOMMatrix()
        .translate(anchor.x, anchor.y)
        .scale(s, s)
        .translate(-anchor.x, -anchor.y);
      this.interaction.deltaMatrix = delta;
      dragGroup.setAttribute("transform", formatMatrix(delta));
      this.interaction.moved = true;
      this._renderOverlayForBox(this._transformBBox(startBBox, delta));
      return;
    }

    if (this.interaction.kind === "rotate") {
      const { center, startAngle, startBBox, dragGroup } = this.interaction;
      const angle = Math.atan2(svgPt.y - center.y, svgPt.x - center.x);
      const deg = ((angle - startAngle) * 180) / Math.PI;
      const delta = new DOMMatrix()
        .translate(center.x, center.y)
        .rotate(deg)
        .translate(-center.x, -center.y);
      this.interaction.deltaMatrix = delta;
      dragGroup.setAttribute("transform", formatMatrix(delta));
      this.interaction.moved = true;
      this._renderOverlayForBox(this._transformBBox(startBBox, delta));
    }
  }

  _onPointerUp(e) {
    this.activePointers.delete(e.pointerId);
    if (this.activePointers.size < 2) {
      this.pinchState = null;
    }

    const inter = this.interaction;
    if (!inter) return;
    this.interaction = null;

    if (inter.kind === "draw") {
      if (inter.points.length === 1) {
        inter.pathEl.setAttribute("d", pointsToSmoothSvgD(inter.points));
      }
      if (inter.pressures.length > 0 && this.tool === "pen") {
        const avgP = inter.pressures.reduce((a, b) => a + b, 0) / inter.pressures.length;
        const scaled = Math.max(1.0, this.penStyle.width * (0.65 + avgP * 0.8));
        inter.pathEl.setAttribute("stroke-width", scaled.toFixed(2));
      }
      this.commitHistory();
      return;
    }

    if (inter.kind === "eraser") {
      if (inter.erasedAny) {
        this.commitHistory();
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
          const b = getSvgBBoxInRoot(el, this.svgEl);
          const overlaps =
            b.x + b.width >= x1 && b.x <= x2 && b.y + b.height >= y1 && b.y <= y2;
          if (overlaps) this.selected.add(el);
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
          const b = getSvgBBoxInRoot(el, this.svgEl);
          const center = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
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
      if (inter.moved) {
        this.commitHistory();
      }
      this._renderOverlay();
    }
  }

  _startDrawing(svgPt, e) {
    const isMarker = this.tool === "marker";
    const pathEl = document.createElementNS(SVG_NS, "path");
    pathEl.setAttribute("id", `draw-${Date.now().toString(36)}-${this.idCounter++}`);
    pathEl.setAttribute("data-engine", "drawn");
    pathEl.setAttribute("fill", "none");
    pathEl.setAttribute("stroke", this.penStyle.color);
    pathEl.setAttribute(
      "stroke-width",
      (isMarker ? Math.max(12, this.penStyle.width * 3.5) : this.penStyle.width).toFixed(2)
    );
    pathEl.setAttribute("stroke-linecap", "round");
    pathEl.setAttribute("stroke-linejoin", "round");
    if (isMarker) {
      pathEl.setAttribute("opacity", "0.35");
      this.inkLayer.insertBefore(pathEl, this.inkLayer.firstChild);
    } else {
      if (this.penStyle.opacity < 0.99) {
        pathEl.setAttribute("opacity", this.penStyle.opacity.toFixed(2));
      }
      this.inkLayer.appendChild(pathEl);
    }
    pathEl.setAttribute("d", pointsToSmoothSvgD([svgPt]));

    const pressures =
      e.pointerType === "pen" && this.usePressure && e.pressure > 0 ? [e.pressure] : [];
    this.interaction = {
      kind: "draw",
      pathEl,
      points: [svgPt],
      pressures,
    };
  }

  _eraseAtClientPoint(clientX, clientY) {
    const radius = 10;
    const offsets = [
      [0, 0],
      [-radius, 0],
      [radius, 0],
      [0, -radius],
      [0, radius],
    ];
    for (const [ox, oy] of offsets) {
      const hits = document.elementsFromPoint(clientX + ox, clientY + oy);
      for (const hit of hits) {
        if (hit.parentElement === this.inkLayer || hit.closest?.("#ink-layer") === this.inkLayer) {
          if (hit !== this.inkLayer) {
            this.selected.delete(hit);
            hit.remove();
            if (this.interaction) this.interaction.erasedAny = true;
          }
        }
      }
    }
  }

  _createDragGroup() {
    const startBBox = this._computeSelectionBBox();
    const dragGroup = document.createElementNS(SVG_NS, "g");
    dragGroup.setAttribute("id", "active-drag-group");

    const ordered = this.getInkPaths().filter((el) => this.selected.has(el));
    const items = ordered.map((el) => ({
      el,
      parent: el.parentNode,
      nextSibling: el.nextSibling,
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

    for (const item of items) {
      if (applyTransform) {
        const next = delta.multiply(item.startMatrix);
        item.el.setAttribute("transform", formatMatrix(next));
      }
      const targetParent = item.parent || this.inkLayer;
      if (item.nextSibling && item.nextSibling.parentNode === targetParent) {
        targetParent.insertBefore(item.el, item.nextSibling);
      } else {
        targetParent.appendChild(item.el);
      }
    }
    dragGroup.remove();
  }

  _transformBBox(box, matrix) {
    if (!box) return null;
    const pts = [
      new DOMPoint(box.x, box.y).matrixTransform(matrix),
      new DOMPoint(box.x + box.width, box.y).matrixTransform(matrix),
      new DOMPoint(box.x, box.y + box.height).matrixTransform(matrix),
      new DOMPoint(box.x + box.width, box.y + box.height).matrixTransform(matrix),
    ];
    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    return {
      x: minX,
      y: minY,
      width: Math.max(12, maxX - minX),
      height: Math.max(12, maxY - minY),
    };
  }

  _startMoveSelected(svgPt) {
    const groupData = this._createDragGroup();
    this.interaction = {
      kind: "move",
      start: svgPt,
      ...groupData,
      moved: false,
    };
  }

  _startHandleTransform(role, svgPt) {
    const box = this._computeSelectionBBox();
    if (!box) return;
    const groupData = this._createDragGroup();

    if (role === "rotate") {
      const center = { x: box.x + box.width / 2, y: box.y + box.height / 2 };
      const startAngle = Math.atan2(svgPt.y - center.y, svgPt.x - center.x);
      this.interaction = { kind: "rotate", center, startAngle, ...groupData, moved: false };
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
    this.interaction = { kind: "scale", anchor, origDist, ...groupData, moved: false };
  }

  /* ---------------- Selection Box & Preview Overlay ---------------- */

  _computeSelectionBBox() {
    if (this.selected.size === 0) return null;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const el of this.selected) {
      if (!this.inkLayer.contains(el)) continue;
      const b = getSvgBBoxInRoot(el, this.svgEl);
      minX = Math.min(minX, b.x);
      minY = Math.min(minY, b.y);
      maxX = Math.max(maxX, b.x + b.width);
      maxY = Math.max(maxY, b.y + b.height);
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
