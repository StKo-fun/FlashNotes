/**
 * Unified Scan & Vectorization Client.
 * Decodes uploaded images in-browser and runs the pure Web Worker OpenCV-grade pipeline
 * (plus uses local Python FastAPI `/api/convert` if explicitly running against FastAPI).
 */

function rgbaBufferToDataUrl(buffer, width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const imgData = new ImageData(new Uint8ClampedArray(buffer), width, height);
  ctx.putImageData(imgData, 0, 0);
  return canvas.toDataURL("image/png");
}

async function decodeFileToRgba(file, maxDimension = 3000) {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  try {
    let w = bitmap.width;
    let h = bitmap.height;
    const maxD = Math.max(w, h);
    if (maxDimension > 0 && maxD > maxDimension) {
      const s = maxDimension / maxD;
      w = Math.max(1, Math.round(w * s));
      h = Math.max(1, Math.round(h * s));
    }

    // Progressive 2x halving prevents single-step bilinear aliasing on 12MP-24MP smartphone photos
    let curSource = bitmap;
    let curW = bitmap.width;
    let curH = bitmap.height;
    while (curW > w * 2.05 && curH > h * 2.05) {
      const halfW = Math.max(w, Math.round(curW * 0.5));
      const halfH = Math.max(h, Math.round(curH * 0.5));
      const stepCanvas = document.createElement("canvas");
      stepCanvas.width = halfW;
      stepCanvas.height = halfH;
      const stepCtx = stepCanvas.getContext("2d");
      stepCtx.imageSmoothingEnabled = true;
      stepCtx.imageSmoothingQuality = "high";
      stepCtx.drawImage(curSource, 0, 0, halfW, halfH);
      curSource = stepCanvas;
      curW = halfW;
      curH = halfH;
    }

    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(curSource, 0, 0, w, h);
    const imgData = ctx.getImageData(0, 0, w, h);
    return {
      width: w,
      height: h,
      rgba: imgData.data.buffer,
    };
  } finally {
    bitmap.close();
  }
}

export class ScannerClient {
  constructor() {
    this.worker = null;
    this.pending = new Map();
    this.nextId = 1;
    this._localBackendChecked = false;
    this._hasLocalBackend = false;
  }

  async _checkLocalBackend() {
    if (this._localBackendChecked) return this._hasLocalBackend;
    this._localBackendChecked = true;
    const host = window.location.hostname;
    if (!["localhost", "127.0.0.1"].includes(host) && !host.endsWith(".local")) {
      this._hasLocalBackend = false;
      return false;
    }
    try {
      const res = await fetch("./api/health", { method: "GET" });
      this._hasLocalBackend = res.ok;
    } catch {
      this._hasLocalBackend = false;
    }
    return this._hasLocalBackend;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    this.worker = new Worker(new URL("./scanner_worker.js", import.meta.url));
    this.worker.onmessage = (e) => {
      const { id, ok, result, error } = e.data || {};
      const entry = this.pending.get(id);
      if (!entry) return;
      this.pending.delete(id);
      if (ok) entry.resolve(result);
      else entry.reject(new Error(error || "スキャン処理でエラーが発生しました。"));
    };
    this.worker.onerror = (err) => {
      for (const entry of this.pending.values()) {
        entry.reject(new Error(err.message || "Web Worker の初期化に失敗しました。"));
      }
      this.pending.clear();
      this.worker = null;
    };
    return this.worker;
  }

  _runWorker(cmd, payload, transfer = []) {
    const worker = this._ensureWorker();
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      worker.postMessage({ id, cmd, ...payload }, transfer);
    });
  }

  async detectPageCorners(file) {
    if (await this._checkLocalBackend()) {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch("./api/detect-page", { method: "POST", body: fd });
      if (res.ok) return await res.json();
    }
    const decoded = await decodeFileToRgba(file, 1200);
    return await this._runWorker(
      "detect",
      { rgba: decoded.rgba, width: decoded.width, height: decoded.height },
      [decoded.rgba]
    );
  }

  async convertImage(file, options, signal = null) {
    if (await this._checkLocalBackend()) {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("quality_mode", options.qualityMode || "high");
      fd.append("engine", options.engine || "vtracer");
      fd.append("color_mode", options.colorMode || "color");
      fd.append("mono_color", options.monoColor || "#111827");
      fd.append("max_colors", String(options.maxColors ?? 5));
      fd.append("sensitivity", String(options.sensitivity ?? 50));
      fd.append("shadow_strength", String(options.shadowStrength ?? 65));
      fd.append("remove_lines", String(options.removeLines !== false));
      fd.append("auto_crop", String(options.autoCrop !== false));
      fd.append("auto_deskew", String(options.autoDeskew !== false));
      fd.append("clean_margins", String(options.cleanMargins !== false));
      if (options.corners && options.corners.length === 4) {
        fd.append("corners", JSON.stringify(options.corners));
      }
      fd.append("min_speckle", String(options.minSpeckle ?? 1));
      fd.append("thickness_adjust", String(options.thicknessAdjust ?? 0));
      fd.append("smoothing", String(options.smoothing ?? 1.2));
      fd.append("stroke_scale", String(options.strokeScale ?? 1.0));
      fd.append("max_dimension", "0");

      const res = await fetch("./api/convert", { method: "POST", body: fd, signal });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "変換に失敗しました。" }));
        throw new Error(err.detail || "変換エラー");
      }
      return await res.json();
    }

    const targetDecodeMax = options.qualityMode === "balanced" ? 1900 : options.qualityMode === "pencil" ? 2600 : 3000;
    const decoded = await decodeFileToRgba(file, targetDecodeMax);
    if (signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
    const rawResult = await this._runWorker(
      "convert",
      {
        rgba: decoded.rgba,
        width: decoded.width,
        height: decoded.height,
        options,
      },
      [decoded.rgba]
    );
    if (signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }

    return {
      svg: rawResult.svg,
      width: rawResult.width,
      height: rawResult.height,
      path_count: rawResult.path_count,
      colors: rawResult.colors,
      engine: rawResult.engine,
      used_corners: rawResult.used_corners,
      processing_ms: rawResult.processing_ms,
      preview_original_data_url: rgbaBufferToDataUrl(
        rawResult.croppedRgba,
        rawResult.width,
        rawResult.height
      ),
      preview_cleaned_data_url: rgbaBufferToDataUrl(
        rawResult.cleanedRgba,
        rawResult.width,
        rawResult.height
      ),
    };
  }
}
