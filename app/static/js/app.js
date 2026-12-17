import { VectorEditor } from "./editor.js";
import { downloadSvg, exportPng, parseImportedSvg, serializeCleanSvg } from "./svg_io.js";

const state = {
  currentFile: null,
  originalDataUrl: null,
  croppedOriginalDataUrl: null,
  cleanedDataUrl: null,
  activeView: "svg", // svg | split | cleaned
  currentNoteId: null,
  qualityMode: "high",
  engine: "vtracer",
  colorMode: "color",
  paperStyle: "white",
  customCorners: null,
  cropModalCorners: [[0, 0], [1, 0], [1, 1], [0, 1]],
  convertController: null,
  reconvertTimer: null,
  heroDismissed: false,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, durationMs = 2600) {
  const toast = $("toast");
  toast.textContent = msg;
  toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => toast.classList.add("hidden"), durationMs);
}

function updateEmptyHeroVisibility() {
  const hide = state.heroDismissed || editor.hasContent() || Boolean(state.currentFile);
  $("empty-hero").classList.toggle("hidden", hide);
}

function updatePenDockIndicator() {
  const dot = $("dock-pen-dot");
  if (dot) {
    dot.style.background = editor.penStyle.color;
  }
}

const editor = new VectorEditor({
  stageEl: $("canvas-stage"),
  viewportEl: $("viewport-transform"),
  svgEl: $("editor-svg"),
  onSelectionChange: (selected) => updateInspector(selected),
  onHistoryChange: (canUndo, canRedo) => {
    $("btn-undo").disabled = !canUndo;
    $("btn-redo").disabled = !canRedo;
  },
  onZoomChange: (zoom) => {
    $("btn-zoom-reset").textContent = `${Math.round(zoom * 100)}%`;
  },
  onContentChange: () => {
    updateEmptyHeroVisibility();
  },
});

/* ---------------- Theme (Dark / Light Studio) ---------------- */

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("flashnotes_theme", theme);
  const isDark = theme === "dark";
  $("ico-sun").classList.toggle("hidden", !isDark);
  $("ico-moon").classList.toggle("hidden", isDark);
}

function initTheme() {
  const saved = localStorage.getItem("flashnotes_theme") || "dark";
  applyTheme(saved === "light" ? "light" : "dark");
  $("btn-theme-toggle").addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(current === "dark" ? "light" : "dark");
  });
}

/* ---------------- Panel Toggles (iPad & Desktop) ---------------- */

function setupResponsivePanels() {
  if (window.innerWidth <= 1024) {
    $("left-panel").classList.add("collapsed");
    $("right-panel").classList.add("collapsed");
  }
  $("btn-toggle-left").addEventListener("click", () => {
    $("left-panel").classList.toggle("collapsed");
  });
  $("btn-close-left").addEventListener("click", () => {
    $("left-panel").classList.add("collapsed");
  });
  $("btn-toggle-right").addEventListener("click", () => {
    $("right-panel").classList.toggle("collapsed");
  });
  $("btn-close-right").addEventListener("click", () => {
    $("right-panel").classList.add("collapsed");
  });
}

/* ---------------- View Switching, Split Curtain & Paper ---------------- */

function setView(view) {
  state.activeView = view;
  document.querySelectorAll("#view-tabs .tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });

  const splitView = $("split-compare-view");
  const compareView = $("image-compare-view");

  if (view === "svg") {
    splitView.classList.add("hidden");
    compareView.classList.add("hidden");
    return;
  }

  if (view === "split") {
    const beforeSrc = state.croppedOriginalDataUrl || state.originalDataUrl;
    if (!beforeSrc || !state.cleanedDataUrl) {
      showToast("先にノート画像を読み込んで変換してください");
      setView("svg");
      return;
    }
    $("split-img-before").src = beforeSrc;
    $("split-img-after").src = state.cleanedDataUrl;
    compareView.classList.add("hidden");
    splitView.classList.remove("hidden");
    return;
  }

  if (!state.cleanedDataUrl) {
    showToast("先にノート画像を読み込んで変換してください");
    setView("svg");
    return;
  }
  $("compare-img").src = state.cleanedDataUrl;
  splitView.classList.add("hidden");
  compareView.classList.remove("hidden");
}

function setupSplitComparisonDrag() {
  const splitView = $("split-compare-view");
  const frame = splitView.querySelector(".split-frame");
  let dragging = false;

  const updateFromClientX = (clientX) => {
    const rect = frame.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.max(2, Math.min(98, ((clientX - rect.left) / rect.width) * 100));
    splitView.style.setProperty("--split", `${pct.toFixed(2)}%`);
  };

  splitView.addEventListener("pointerdown", (e) => {
    dragging = true;
    updateFromClientX(e.clientX);
  });
  window.addEventListener("pointermove", (e) => {
    if (dragging) updateFromClientX(e.clientX);
  });
  window.addEventListener("pointerup", () => {
    dragging = false;
  });
  window.addEventListener("pointercancel", () => {
    dragging = false;
  });
}

function setPaperStyle(style) {
  state.paperStyle = style;
  $("paper-sheet").className = `paper-sheet paper-${style}`;
  $("paper-style-select").value = style;
}

/* ---------------- Image Upload, Sample & /api/convert ---------------- */

async function handleFileSelected(file) {
  if (!file) return;
  state.heroDismissed = true;
  updateEmptyHeroVisibility();

  if (file.name.toLowerCase().endsWith(".svg") || file.type === "image/svg+xml") {
    const text = await file.text();
    const parsed = parseImportedSvg(text);
    editor.loadInkContent({
      width: parsed.width,
      height: parsed.height,
      inkHtml: parsed.inkHtml,
      engine: parsed.engine,
    });
    state.currentFile = null;
    state.currentNoteId = null;
    $("note-title-input").value = file.name.replace(/\.svg$/i, "");
    setView("svg");
    showToast("SVGファイルを読み込みました");
    return;
  }

  state.currentFile = file;
  state.currentNoteId = null;
  state.customCorners = null;
  state.croppedOriginalDataUrl = null;
  $("note-title-input").value = file.name.replace(/\.[^.]+$/, "");
  $("source-filename").textContent = file.name;
  $("source-preview-card").classList.remove("hidden");
  $("btn-sub-crop").classList.remove("hidden");
  $("btn-reconvert").disabled = false;

  const reader = new FileReader();
  reader.onload = () => {
    state.originalDataUrl = String(reader.result);
    $("source-thumb").src = state.originalDataUrl;
    if (state.activeView === "split") {
      $("split-img-before").src = state.originalDataUrl;
    }
  };
  reader.readAsDataURL(file);

  await runConversion();
}

async function loadSampleNote() {
  $("loading-overlay").classList.remove("hidden");
  try {
    const res = await fetch("/api/sample-note");
    if (!res.ok) throw new Error("サンプルノートの取得に失敗しました");
    const blob = await res.blob();
    const file = new File([blob], "sample_note.png", { type: "image/png" });
    await handleFileSelected(file);
  } catch (err) {
    $("loading-overlay").classList.add("hidden");
    showToast(err.message || "サンプル読み込みエラー");
  }
}

async function runConversion() {
  if (!state.currentFile) return;

  if (state.convertController) {
    state.convertController.abort();
  }
  state.convertController = new AbortController();

  $("loading-overlay").classList.remove("hidden");
  const formData = new FormData();
  formData.append("file", state.currentFile);
  formData.append("quality_mode", state.qualityMode);
  formData.append("engine", state.engine);
  formData.append("color_mode", state.colorMode);
  formData.append("mono_color", $("opt-mono-color").value);
  formData.append("max_colors", $("opt-max-colors").value);
  formData.append("sensitivity", $("opt-sensitivity").value);
  formData.append("shadow_strength", $("opt-shadow").value);
  formData.append("remove_lines", String($("opt-remove-lines").checked));
  formData.append("auto_crop", String($("opt-auto-crop").checked));
  formData.append("auto_deskew", String($("opt-auto-deskew").checked));
  formData.append("clean_margins", String($("opt-clean-margins").checked));
  if (state.customCorners && state.customCorners.length === 4) {
    formData.append("corners", JSON.stringify(state.customCorners));
  }
  formData.append("min_speckle", $("opt-speckle").value);
  formData.append("thickness_adjust", $("opt-thickness").value);
  formData.append("smoothing", $("opt-smoothing").value);
  formData.append("stroke_scale", $("opt-stroke-scale").value);
  formData.append("max_dimension", "0");

  try {
    const res = await fetch("/api/convert", {
      method: "POST",
      body: formData,
      signal: state.convertController.signal,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "変換に失敗しました" }));
      throw new Error(err.detail || "変換エラー");
    }
    const data = await res.json();
    state.cleanedDataUrl = data.preview_cleaned_data_url;
    state.croppedOriginalDataUrl = data.preview_original_data_url || state.originalDataUrl;
    if (Array.isArray(data.used_corners) && data.used_corners.length === 4) {
      state.cropModalCorners = data.used_corners.map((pt) => [pt[0], pt[1]]);
    }
    $("convert-stats").textContent = `${data.path_count} paths · ${data.processing_ms}ms`;

    const parsed = parseImportedSvg(data.svg);
    editor.loadInkContent({
      width: data.width,
      height: data.height,
      inkHtml: parsed.inkHtml,
      engine: data.engine,
    });
    renderDetectedColors(data.colors || []);
    if (state.activeView === "split") {
      $("split-img-before").src = state.croppedOriginalDataUrl;
      $("split-img-after").src = state.cleanedDataUrl;
    } else if (state.activeView === "cleaned") {
      $("compare-img").src = state.cleanedDataUrl;
    } else {
      setView("svg");
    }
    showToast(`変換完了 (${data.path_count} パス / ${data.processing_ms}ms)`);
  } catch (err) {
    if (err.name === "AbortError") return;
    showToast(err.message || "変換に失敗しました", 3500);
  } finally {
    $("loading-overlay").classList.add("hidden");
  }
}

function scheduleAutoReconvert() {
  if (!state.currentFile || !$("opt-auto-reconvert").checked) return;
  clearTimeout(state.reconvertTimer);
  state.reconvertTimer = setTimeout(() => runConversion(), 320);
}

function renderDetectedColors(colors) {
  const section = $("detected-colors-section");
  const list = $("detected-colors-list");
  list.innerHTML = "";
  if (!colors.length) {
    section.classList.add("hidden");
    return;
  }
  section.classList.remove("hidden");
  for (const hex of colors) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "detected-chip";
    chip.innerHTML = `<span class="detected-dot" style="background:${hex}"></span><span>${hex}</span>`;
    chip.addEventListener("click", () => {
      editor.selectSameColor(hex);
      editor.setTool("select");
      updateToolButtons("select");
    });
    list.appendChild(chip);
  }
}

/* ---------------- Tool Dock & Inspector ---------------- */

function updateToolButtons(activeTool) {
  document.querySelectorAll(".tool-btn[data-tool]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tool === activeTool);
  });
}

function updateInspector(selected) {
  const count = selected.length;
  const hasSelection = count > 0;

  $("selection-status").textContent = hasSelection
    ? `${count}個のストロークを選択中`
    : "未選択（新規ペン設定）";

  $("btn-duplicate").disabled = !hasSelection;
  $("btn-delete").disabled = !hasSelection;
  $("btn-bring-front").disabled = !hasSelection;
  $("btn-send-back").disabled = !hasSelection;
  document.querySelectorAll(".nudge-btn").forEach((b) => {
    b.disabled = !hasSelection;
  });

  const hasVtracer = selected.some((el) => el.getAttribute("data-engine") === "vtracer");
  $("vtracer-width-hint").classList.toggle("hidden", !hasVtracer);

  if (hasSelection) {
    const first = selected[0];
    const sw = editor.getElementStrokeWidth(first);
    const col = editor.getElementColor(first);
    const op = parseFloat(first.getAttribute("opacity") || "1");

    $("insp-stroke-width").value = String(sw);
    $("val-insp-width").textContent = `${sw.toFixed(1)}px`;
    if (/^#[0-9a-f]{6}$/i.test(col)) {
      $("insp-color-picker").value = col;
    }
    $("insp-opacity").value = String(Math.round(op * 100));
    $("val-insp-opacity").textContent = `${Math.round(op * 100)}%`;
  } else {
    $("insp-stroke-width").value = String(editor.penStyle.width);
    $("val-insp-width").textContent = `${editor.penStyle.width.toFixed(1)}px`;
    $("insp-color-picker").value = editor.penStyle.color;
    $("insp-opacity").value = String(Math.round(editor.penStyle.opacity * 100));
    $("val-insp-opacity").textContent = `${Math.round(editor.penStyle.opacity * 100)}%`;
  }
  updatePenDockIndicator();
}

/* ---------------- Saved Notes (PC <-> iPad Sync) ---------------- */

async function refreshNotesList() {
  try {
    const res = await fetch("/api/notes");
    if (!res.ok) return;
    const notes = await res.json();
    $("notes-count-badge").textContent = String(notes.length);

    const list = $("notes-list");
    list.innerHTML = "";
    if (!notes.length) {
      list.innerHTML = '<p class="hint-text">まだ保存されたノートはありません。</p>';
      return;
    }

    for (const note of notes) {
      const card = document.createElement("div");
      card.className = "note-card";
      const dateStr = new Date(note.updated_at).toLocaleString("ja-JP", {
        month: "numeric",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
      card.innerHTML = `
        <div class="note-card-top">
          <span class="note-card-title">${escapeHtml(note.title)}</span>
          <span class="note-card-meta">${note.path_count} paths</span>
        </div>
        <div class="note-card-meta">${note.width}×${note.height} · 更新 ${dateStr}</div>
        <div class="note-card-actions">
          <button type="button" class="btn btn-primary btn-mini open-note-btn">開く</button>
          <button type="button" class="btn btn-danger btn-mini del-note-btn">削除</button>
        </div>
      `;
      card.querySelector(".open-note-btn").addEventListener("click", () => loadNoteFromServer(note.id));
      card.querySelector(".del-note-btn").addEventListener("click", () => deleteNoteFromServer(note.id));
      list.appendChild(card);
    }
  } catch {
    // Ignore transient offline error
  }
}

async function saveNoteToServer({ forceNew = false } = {}) {
  const title = $("note-title-input").value.trim() || "無題のノート";
  const svgStr = serializeCleanSvg($("editor-svg"), {
    includePaper: false,
    paperStyle: state.paperStyle,
  });

  const payload = {
    title,
    svg: svgStr,
    width: editor.width,
    height: editor.height,
    paper_style: state.paperStyle,
  };

  const isUpdate = Boolean(state.currentNoteId && !forceNew);
  const url = isUpdate ? `/api/notes/${state.currentNoteId}` : "/api/notes";
  const method = isUpdate ? "PUT" : "POST";

  const res = await fetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    showToast("ノートの保存に失敗しました");
    return;
  }
  const saved = await res.json();
  state.currentNoteId = saved.id;
  await refreshNotesList();
  showToast(isUpdate ? "ノートを上書き保存しました" : "ノートを新規保存しました（iPadから開けます）");
}

async function loadNoteFromServer(noteId) {
  const res = await fetch(`/api/notes/${noteId}`);
  if (!res.ok) {
    showToast("ノートの読み込みに失敗しました");
    return;
  }
  const note = await res.json();
  const parsed = parseImportedSvg(note.svg);
  state.currentNoteId = note.id;
  state.heroDismissed = true;
  $("note-title-input").value = note.title;
  setPaperStyle(note.paper_style || "white");
  editor.loadInkContent({
    width: note.width,
    height: note.height,
    inkHtml: parsed.inkHtml,
    engine: parsed.engine,
  });
  $("notes-drawer").classList.add("hidden");
  setView("svg");
  showToast(`「${note.title}」を開きました`);
}

async function deleteNoteFromServer(noteId) {
  const res = await fetch(`/api/notes/${noteId}`, { method: "DELETE" });
  if (res.ok) {
    if (state.currentNoteId === noteId) state.currentNoteId = null;
    await refreshNotesList();
    showToast("ノートを削除しました");
  }
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/* ---------------- 4-Corner Perspective Crop Modal ---------------- */

function renderCropOverlay() {
  const pts = state.cropModalCorners;
  $("crop-polygon").setAttribute(
    "points",
    pts.map(([x, y]) => `${(x * 100).toFixed(2)},${(y * 100).toFixed(2)}`).join(" ")
  );
  document.querySelectorAll("#crop-svg .crop-handle").forEach((h) => {
    const idx = Number(h.dataset.idx);
    const [x, y] = pts[idx] || [0, 0];
    h.setAttribute("cx", (x * 100).toFixed(2));
    h.setAttribute("cy", (y * 100).toFixed(2));
  });
}

async function detectPageCornersIntoModal() {
  if (!state.currentFile) return;
  const fd = new FormData();
  fd.append("file", state.currentFile);
  try {
    const res = await fetch("/api/detect-page", { method: "POST", body: fd });
    if (!res.ok) return;
    const data = await res.json();
    if (Array.isArray(data.corners) && data.corners.length === 4) {
      state.cropModalCorners = data.corners.map((p) => [p[0], p[1]]);
      renderCropOverlay();
    }
  } catch {
    // Keep existing corners
  }
}

function openCropModal() {
  if (!state.currentFile || !state.originalDataUrl) {
    showToast("先に画像を読み込んでください");
    return;
  }
  $("crop-img").src = state.originalDataUrl;
  $("crop-modal").classList.remove("hidden");
  renderCropOverlay();
}

function setupCropModalEvents() {
  let activeIdx = -1;
  const svg = $("crop-svg");

  const updateCorner = (clientX, clientY) => {
    if (activeIdx < 0) return;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
    state.cropModalCorners[activeIdx] = [nx, ny];
    renderCropOverlay();
  };

  svg.addEventListener("pointerdown", (e) => {
    const handle = e.target.closest?.(".crop-handle");
    if (!handle) return;
    e.preventDefault();
    activeIdx = Number(handle.dataset.idx);
    updateCorner(e.clientX, e.clientY);
  });
  window.addEventListener("pointermove", (e) => {
    if (activeIdx >= 0) updateCorner(e.clientX, e.clientY);
  });
  window.addEventListener("pointerup", () => {
    activeIdx = -1;
  });
  window.addEventListener("pointercancel", () => {
    activeIdx = -1;
  });

  $("btn-open-crop").addEventListener("click", openCropModal);
  $("btn-sub-crop").addEventListener("click", openCropModal);
  $("btn-close-crop").addEventListener("click", () => $("crop-modal").classList.add("hidden"));
  document.querySelectorAll("[data-close-crop]").forEach((el) => {
    el.addEventListener("click", () => $("crop-modal").classList.add("hidden"));
  });

  $("btn-crop-auto").addEventListener("click", detectPageCornersIntoModal);
  $("btn-crop-full").addEventListener("click", () => {
    state.cropModalCorners = [[0, 0], [1, 0], [1, 1], [0, 1]];
    renderCropOverlay();
  });
  $("btn-crop-apply").addEventListener("click", () => {
    state.customCorners = state.cropModalCorners.map((p) => [p[0], p[1]]);
    $("crop-modal").classList.add("hidden");
    runConversion();
  });
}

/* ---------------- iPad QR Modal ---------------- */

async function openQrModal() {
  $("qr-modal").classList.remove("hidden");
  try {
    const res = await fetch("/api/server-info");
    if (!res.ok) throw new Error();
    const info = await res.json();
    $("qr-container").innerHTML = info.qr_svg;
    $("lan-url-input").value = info.lan_url;
  } catch {
    $("qr-container").textContent = "サーバー情報の取得に失敗しました。";
  }
}

/* ---------------- Wire All Event Listeners ---------------- */

function bindUI() {
  initTheme();
  setupResponsivePanels();
  setupSplitComparisonDrag();
  setupCropModalEvents();
  updatePenDockIndicator();

  // File input & Dropzone
  $("file-input").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleFileSelected(file);
    e.target.value = "";
  });

  const dropzone = $("dropzone");
  dropzone.addEventListener("click", () => $("file-input").click());
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFileSelected(file);
  });

  // Hero Onboarding Card buttons
  $("btn-hero-upload").addEventListener("click", () => $("file-input").click());
  $("btn-hero-sample").addEventListener("click", loadSampleNote);
  $("btn-hero-blank").addEventListener("click", () => {
    state.heroDismissed = true;
    updateEmptyHeroVisibility();
    editor.setTool("pen");
    updateToolButtons("pen");
    showToast("ペンモードに切り替えました");
  });

  // Quality mode, Engine & Color Mode segmented buttons
  document.querySelectorAll("#quality-mode-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#quality-mode-group .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.qualityMode = btn.dataset.quality;
      scheduleAutoReconvert();
    });
  });

  document.querySelectorAll("#engine-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#engine-group .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.engine = btn.dataset.engine;
      $("stroke-scale-row").classList.toggle("hidden", state.engine !== "centerline");
      scheduleAutoReconvert();
    });
  });

  document.querySelectorAll("#color-mode-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#color-mode-group .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.colorMode = btn.dataset.colorMode;
      $("max-colors-row").classList.toggle("hidden", state.colorMode !== "color");
      $("mono-color-row").classList.toggle("hidden", state.colorMode !== "monochrome");
      scheduleAutoReconvert();
    });
  });

  // Preprocessing sliders
  const bindSlider = (inputId, badgeId, suffix = "") => {
    const el = $(inputId);
    const badge = $(badgeId);
    el.addEventListener("input", () => {
      badge.textContent = `${el.value}${suffix}`;
      scheduleAutoReconvert();
    });
  };
  bindSlider("opt-max-colors", "val-max-colors");
  bindSlider("opt-sensitivity", "val-sensitivity");
  bindSlider("opt-shadow", "val-shadow");
  bindSlider("opt-speckle", "val-speckle");
  bindSlider("opt-smoothing", "val-smoothing");
  bindSlider("opt-thickness", "val-thickness");
  bindSlider("opt-stroke-scale", "val-stroke-scale", "x");

  $("opt-mono-color").addEventListener("change", scheduleAutoReconvert);
  $("opt-remove-lines").addEventListener("change", scheduleAutoReconvert);
  $("opt-auto-crop").addEventListener("change", scheduleAutoReconvert);
  $("opt-auto-deskew").addEventListener("change", scheduleAutoReconvert);
  $("opt-clean-margins").addEventListener("change", scheduleAutoReconvert);
  $("btn-reconvert").addEventListener("click", runConversion);

  // View tabs, Paper style, Zoom
  document.querySelectorAll("#view-tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => setView(btn.dataset.view));
  });
  $("paper-style-select").addEventListener("change", (e) => setPaperStyle(e.target.value));

  $("btn-zoom-in").addEventListener("click", () => editor.setZoom(editor.zoom * 1.2));
  $("btn-zoom-out").addEventListener("click", () => editor.setZoom(editor.zoom * 0.82));
  $("btn-zoom-reset").addEventListener("click", () => editor.setZoom(1.0));
  $("btn-zoom-fit").addEventListener("click", () => editor.fitToScreen());

  // Tool Dock
  document.querySelectorAll(".tool-btn[data-tool]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tool = btn.dataset.tool;
      editor.setTool(tool);
      updateToolButtons(tool);
    });
  });

  $("btn-undo").addEventListener("click", () => editor.undo());
  $("btn-redo").addEventListener("click", () => editor.redo());

  $("btn-pencil-only").addEventListener("click", (e) => {
    const next = e.currentTarget.getAttribute("aria-pressed") !== "true";
    e.currentTarget.setAttribute("aria-pressed", String(next));
    editor.setPencilOnly(next);
    showToast(next ? "Apple Pencil専用モードON（指は移動専用）" : "指での描画を許可");
  });

  $("opt-pressure").addEventListener("change", (e) => {
    editor.setUsePressure(e.target.checked);
  });

  // Right Inspector: Selection, Stroke Width, Color, Opacity, Object Actions
  $("btn-select-all").addEventListener("click", () => {
    editor.selectAll();
    editor.setTool("select");
    updateToolButtons("select");
  });
  $("btn-select-same-color").addEventListener("click", () => {
    editor.selectSameColor();
    editor.setTool("select");
    updateToolButtons("select");
  });
  $("btn-deselect").addEventListener("click", () => editor.deselectAll());

  $("insp-stroke-width").addEventListener("input", (e) => {
    const val = parseFloat(e.target.value);
    $("val-insp-width").textContent = `${val.toFixed(1)}px`;
    editor.setSelectedStrokeWidth(val);
  });
  $("btn-width-minus").addEventListener("click", () => {
    const next = Math.max(0.5, parseFloat($("insp-stroke-width").value) - 0.5);
    $("insp-stroke-width").value = String(next);
    $("val-insp-width").textContent = `${next.toFixed(1)}px`;
    editor.setSelectedStrokeWidth(next);
  });
  $("btn-width-plus").addEventListener("click", () => {
    const next = Math.min(28, parseFloat($("insp-stroke-width").value) + 0.5);
    $("insp-stroke-width").value = String(next);
    $("val-insp-width").textContent = `${next.toFixed(1)}px`;
    editor.setSelectedStrokeWidth(next);
  });

  document.querySelectorAll("#color-swatches .swatch").forEach((sw) => {
    sw.addEventListener("click", () => {
      document.querySelectorAll("#color-swatches .swatch").forEach((s) => s.classList.remove("active"));
      sw.classList.add("active");
      const col = sw.dataset.color;
      $("insp-color-picker").value = col;
      editor.setSelectedColor(col);
      updatePenDockIndicator();
    });
  });
  $("insp-color-picker").addEventListener("input", (e) => {
    editor.setSelectedColor(e.target.value);
    updatePenDockIndicator();
  });

  $("insp-opacity").addEventListener("input", (e) => {
    const pct = Number(e.target.value);
    $("val-insp-opacity").textContent = `${pct}%`;
    editor.setSelectedOpacity(pct / 100);
  });

  $("btn-duplicate").addEventListener("click", () => editor.duplicateSelected());
  $("btn-delete").addEventListener("click", () => editor.deleteSelected());
  $("btn-bring-front").addEventListener("click", () => editor.bringToFront());
  $("btn-send-back").addEventListener("click", () => editor.sendToBack());

  document.querySelectorAll(".nudge-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      editor.nudgeSelected(Number(btn.dataset.dx), Number(btn.dataset.dy));
    });
  });

  // Export SVG / PNG
  $("btn-download-svg").addEventListener("click", () => {
    const includePaper = $("opt-export-paper").checked;
    const svgStr = serializeCleanSvg($("editor-svg"), {
      includePaper,
      paperStyle: state.paperStyle,
    });
    const baseName = ($("note-title-input").value.trim() || "flashnotes").replace(/[\\/:*?"<>|]/g, "_");
    downloadSvg(svgStr, `${baseName}.svg`);
    showToast("SVGファイルを書き出しました");
  });

  $("btn-download-png").addEventListener("click", async () => {
    const includePaper = $("opt-export-paper").checked;
    const svgStr = serializeCleanSvg($("editor-svg"), {
      includePaper,
      paperStyle: state.paperStyle,
    });
    const baseName = ($("note-title-input").value.trim() || "flashnotes").replace(/[\\/:*?"<>|]/g, "_");
    const bg = state.paperStyle === "transparent" && !includePaper ? "transparent" : "#ffffff";
    try {
      await exportPng(svgStr, editor.width, editor.height, {
        scale: 2,
        backgroundColor: bg,
        filename: `${baseName}.png`,
      });
      showToast("PNG画像を書き出しました");
    } catch (err) {
      showToast(err.message);
    }
  });

  // Saved Notes Drawer
  $("btn-save-note").addEventListener("click", () => saveNoteToServer({ forceNew: false }));
  $("btn-save-new-note").addEventListener("click", () => saveNoteToServer({ forceNew: true }));
  $("btn-open-notes").addEventListener("click", () => {
    refreshNotesList();
    $("notes-drawer").classList.remove("hidden");
  });
  $("btn-close-notes").addEventListener("click", () => $("notes-drawer").classList.add("hidden"));
  document.querySelectorAll("[data-close-drawer]").forEach((el) => {
    el.addEventListener("click", () => $("notes-drawer").classList.add("hidden"));
  });

  // QR Modal
  $("btn-ipad-qr").addEventListener("click", openQrModal);
  $("btn-close-qr").addEventListener("click", () => $("qr-modal").classList.add("hidden"));
  document.querySelectorAll("[data-close-modal]").forEach((el) => {
    el.addEventListener("click", () => $("qr-modal").classList.add("hidden"));
  });
  $("btn-copy-url").addEventListener("click", async () => {
    const val = $("lan-url-input").value;
    if (!val) return;
    await navigator.clipboard.writeText(val).catch(() => {});
    showToast("URLをコピーしました");
  });

  refreshNotesList();
  updateEmptyHeroVisibility();
}

bindUI();
