import { STORAGE_KEYS } from "./config.js";
import {
  GoogleDriveStore,
  deleteOfflineNotebook,
  listOfflineNotebooks,
  loadActiveDraftBuffer,
  loadOfflineFolders,
  loadOfflineNotebook,
  saveActiveDraftBuffer,
  saveOfflineFolders,
  saveOfflineNotebook,
} from "./drive_store.js";
import { VectorEditor } from "./editor.js";
import { exportMultiPageA4Pdf } from "./pdf_export.js";
import { ScannerClient } from "./scanner_client.js";
import {
  downloadSvg,
  exportPng,
  generateSampleNoteBlob,
  parseImportedSvg,
  printMultiPageNotebook,
  renderPageThumbnailUrl,
  serializeCleanSvg,
  serializePageToSvg,
} from "./svg_io.js";

function createBlankPage(width = 1200, height = 900, paperStyle = "white") {
  return {
    id: `pg-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`,
    title: "無題のページ",
    width,
    height,
    inkHtml: "",
    engine: "drawn",
    paperStyle,
    history: [""],
    historyIdx: 0,
    colors: [],
    usedCorners: [[0, 0], [1, 0], [1, 1], [0, 1]],
    customCorners: null,
    originalDataUrl: null,
    croppedOriginalDataUrl: null,
    cleanedDataUrl: null,
    sourceFile: null,
    sourceFilename: "",
    statsText: "",
  };
}

const state = {
  pages: [createBlankPage()],
  currentPageIndex: 0,
  currentDriveFileId: null,
  currentLocalId: null,
  currentFolderId: "UNFILED",
  activeFilterFolderId: "ALL",
  folders: [],
  notebooks: [],
  offlineNotebooks: [],
  activeView: "svg",
  qualityMode: "high",
  engine: "vtracer",
  colorMode: "color",
  cropModalCorners: [[0, 0], [1, 0], [1, 1], [0, 1]],
  convertController: null,
  reconvertTimer: null,
  draftTimer: null,
  cloudAutoSaveTimer: null,
  heroDismissed: false,
  pendingInsertIndex: 1,
  currentPageDirty: false,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function showToast(msg, durationMs = 2800) {
  const toast = $("toast");
  toast.textContent = msg;
  toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => toast.classList.add("hidden"), durationMs);
}

const scanner = new ScannerClient();
const drive = new GoogleDriveStore({
  onAuthChange: () => updateDriveUiStatus(),
});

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
    state.currentPageDirty = true;
    updateEmptyHeroVisibility();
    scheduleDraftAndCloudSync();
  },
});

/* ---------------- Multi-Page State Helpers ---------------- */

function getCurrentPage() {
  if (!state.pages.length) {
    state.pages = [createBlankPage()];
    state.currentPageIndex = 0;
  }
  state.currentPageIndex = Math.max(0, Math.min(state.currentPageIndex, state.pages.length - 1));
  return state.pages[state.currentPageIndex];
}

function syncCurrentPageFromEditor({ force = false } = {}) {
  if (editor.flushPendingInk()) {
    state.currentPageDirty = true;
  }
  if (!force && !state.currentPageDirty) return;
  const page = state.pages[state.currentPageIndex];
  if (!page) return;
  const snap = editor.getPageSnapshot();
  page.width = snap.width;
  page.height = snap.height;
  page.inkHtml = snap.inkHtml;
  page.engine = snap.engine;
  page.history = snap.history;
  page.historyIdx = snap.historyIdx;
  state.currentPageDirty = false;
}

async function rotateDataUrl90(dataUrl, direction = "cw") {
  if (!dataUrl) return null;
  try {
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = reject;
      el.src = dataUrl;
    });
    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    if (!w || !h) return dataUrl;
    const canvas = document.createElement("canvas");
    canvas.width = h;
    canvas.height = w;
    const ctx = canvas.getContext("2d");
    ctx.save();
    if (direction === "ccw") {
      ctx.translate(0, w);
      ctx.rotate(-Math.PI / 2);
    } else {
      ctx.translate(h, 0);
      ctx.rotate(Math.PI / 2);
    }
    ctx.drawImage(img, 0, 0);
    ctx.restore();
    return canvas.toDataURL("image/png");
  } catch {
    return dataUrl;
  }
}

async function rotateCurrentPage(direction = "cw") {
  editor.rotatePage(direction);
  syncCurrentPageFromEditor({ force: true });
  const page = getCurrentPage();
  // Rotate comparison preview images in background so Split/Cleaned tabs stay aligned
  const [origRot, cropRot, cleanRot] = await Promise.all([
    page.originalDataUrl ? rotateDataUrl90(page.originalDataUrl, direction) : null,
    page.croppedOriginalDataUrl ? rotateDataUrl90(page.croppedOriginalDataUrl, direction) : null,
    page.cleanedDataUrl ? rotateDataUrl90(page.cleanedDataUrl, direction) : null,
  ]);
  if (origRot) page.originalDataUrl = origRot;
  if (cropRot) page.croppedOriginalDataUrl = cropRot;
  if (cleanRot) page.cleanedDataUrl = cleanRot;
  if (state.activeView !== "svg") {
    setView(state.activeView);
  }
  updateCurrentPagePanelUi();
  if (!$("pages-drawer").classList.contains("hidden")) {
    renderPagesDrawer();
  }
  showToast(direction === "ccw" ? "ページを左に90°回転しました" : "ページを右に90°回転しました");
}

function updatePageNavUi() {
  const total = state.pages.length;
  const cur = state.currentPageIndex + 1;
  $("page-indicator-text").textContent = `${cur} / ${total}`;
  $("btn-prev-page").disabled = state.currentPageIndex <= 0;
  $("btn-next-page").disabled = state.currentPageIndex >= total - 1;
  $("pages-drawer-count").textContent = String(total);
}

function updateCurrentPagePanelUi() {
  const page = getCurrentPage();
  const hasFile = Boolean(page.sourceFile);
  $("source-preview-card").classList.toggle("hidden", !hasFile && !page.originalDataUrl);
  if (page.originalDataUrl) {
    $("source-thumb").src = page.originalDataUrl;
  }
  $("source-filename").textContent = page.sourceFilename || page.title || `P.${state.currentPageIndex + 1}`;
  $("convert-stats").textContent = page.statsText || `${editor.getPathCount()} paths`;
  $("btn-reconvert").disabled = !hasFile;
  $("btn-sub-crop").classList.toggle("hidden", !hasFile);
  renderDetectedColors(page.colors || []);
  setPaperStyle(page.paperStyle || "white", { skipSync: true });
}

function switchToPage(targetIdx, { saveCurrent = true } = {}) {
  if (saveCurrent) {
    syncCurrentPageFromEditor();
  }
  const idx = Math.max(0, Math.min(targetIdx, state.pages.length - 1));
  state.currentPageIndex = idx;
  const page = state.pages[idx];
  editor.loadPageSnapshot(page, { resetZoom: true });
  state.currentPageDirty = false;
  setPaperStyle(page.paperStyle || "white", { skipSync: true });
  if (state.activeView !== "svg") {
    setView("svg");
  }
  updatePageNavUi();
  updateCurrentPagePanelUi();
  updateEmptyHeroVisibility();
  if (!$("pages-drawer").classList.contains("hidden")) {
    renderPagesDrawer();
  }
}

function updateEmptyHeroVisibility() {
  const hasMulti = state.pages.length > 1;
  const cur = getCurrentPage();
  const hide =
    state.heroDismissed ||
    hasMulti ||
    editor.hasContent() ||
    Boolean(cur.sourceFile) ||
    Boolean(state.currentDriveFileId);
  $("empty-hero").classList.toggle("hidden", hide);
}

function updatePenDockIndicator() {
  const dot = $("dock-pen-dot");
  if (dot) dot.style.background = editor.penStyle.color;
}

/* ---------------- Theme & Responsive Drawers ---------------- */

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem(STORAGE_KEYS.theme, theme);
  const isDark = theme === "dark";
  $("ico-sun").classList.toggle("hidden", !isDark);
  $("ico-moon").classList.toggle("hidden", isDark);
  const metaTheme = document.querySelector('meta[name="theme-color"]');
  if (metaTheme) {
    metaTheme.setAttribute("content", isDark ? "#0b0e14" : "#ffffff");
  }
}

function initTheme() {
  const isStandalone =
    window.navigator.standalone === true ||
    window.matchMedia?.("(display-mode: standalone)")?.matches === true;
  document.documentElement.classList.toggle("is-standalone", isStandalone);
  const saved = localStorage.getItem(STORAGE_KEYS.theme) || "dark";
  applyTheme(saved === "light" ? "light" : "dark");
  $("btn-theme-toggle").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(cur === "dark" ? "light" : "dark");
  });
}

function syncPanelBackdrop() {
  const isCompact = window.innerWidth <= 1180;
  const leftOpen = !$("left-panel").classList.contains("collapsed");
  const rightOpen = !$("right-panel").classList.contains("collapsed");
  $("panel-backdrop").classList.toggle("hidden", !(isCompact && (leftOpen || rightOpen)));
}

function setupResponsivePanels() {
  let wasCompact = window.innerWidth <= 1180;
  if (wasCompact) {
    $("left-panel").classList.add("collapsed");
    $("right-panel").classList.add("collapsed");
  }
  $("btn-toggle-left").addEventListener("click", () => {
    const willOpen = $("left-panel").classList.contains("collapsed");
    $("left-panel").classList.toggle("collapsed");
    if (willOpen && window.innerWidth <= 1180) {
      $("right-panel").classList.add("collapsed");
    }
    syncPanelBackdrop();
  });
  $("btn-close-left").addEventListener("click", () => {
    $("left-panel").classList.add("collapsed");
    syncPanelBackdrop();
  });
  $("btn-toggle-right").addEventListener("click", () => {
    const willOpen = $("right-panel").classList.contains("collapsed");
    $("right-panel").classList.toggle("collapsed");
    if (willOpen && window.innerWidth <= 1180) {
      $("left-panel").classList.add("collapsed");
    }
    syncPanelBackdrop();
  });
  $("btn-close-right").addEventListener("click", () => {
    $("right-panel").classList.add("collapsed");
    syncPanelBackdrop();
  });
  $("panel-backdrop").addEventListener("click", () => {
    $("left-panel").classList.add("collapsed");
    $("right-panel").classList.add("collapsed");
    syncPanelBackdrop();
  });
  window.addEventListener("resize", () => {
    const isCompact = window.innerWidth <= 1180;
    if (isCompact && !wasCompact) {
      $("left-panel").classList.add("collapsed");
      $("right-panel").classList.add("collapsed");
    }
    wasCompact = isCompact;
    syncPanelBackdrop();
    editor.fitToScreen();
  });
}

/* ---------------- View Switching, Split Comparison & Paper ---------------- */

function setView(view) {
  editor.flushPendingInk();
  state.activeView = view;
  document.querySelectorAll("#view-tabs .tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });

  const splitView = $("split-compare-view");
  const compareView = $("image-compare-view");
  const page = getCurrentPage();

  if (view === "svg") {
    splitView.classList.add("hidden");
    compareView.classList.add("hidden");
    return;
  }

  if (view === "split") {
    const beforeSrc = page.croppedOriginalDataUrl || page.originalDataUrl;
    if (!beforeSrc || !page.cleanedDataUrl) {
      showToast("このページには比較用の元スキャン画像がありません");
      setView("svg");
      return;
    }
    $("split-img-before").src = beforeSrc;
    $("split-img-after").src = page.cleanedDataUrl;
    compareView.classList.add("hidden");
    splitView.classList.remove("hidden");
    return;
  }

  if (!page.cleanedDataUrl) {
    showToast("このページには補正済みプレビュー画像がありません");
    setView("svg");
    return;
  }
  $("compare-img").src = page.cleanedDataUrl;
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
  window.addEventListener("pointerup", () => { dragging = false; });
  window.addEventListener("pointercancel", () => { dragging = false; });
}

function setPaperStyle(style, { skipSync = false } = {}) {
  const page = getCurrentPage();
  page.paperStyle = style || "white";
  $("paper-sheet").className = `paper-sheet paper-${page.paperStyle}`;
  $("paper-style-select").value = page.paperStyle;
  if (!skipSync) {
    scheduleDraftAndCloudSync();
  }
}

/* ---------------- Image / SVG Conversion (Single & Multi-Page Batch) ---------------- */

function readScanOptions(customCorners = null) {
  return {
    qualityMode: state.qualityMode,
    engine: state.engine,
    colorMode: state.colorMode,
    monoColor: $("opt-mono-color").value,
    maxColors: Number($("opt-max-colors").value),
    sensitivity: Number($("opt-sensitivity").value),
    shadowStrength: Number($("opt-shadow").value),
    removeLines: $("opt-remove-lines").checked,
    autoCrop: $("opt-auto-crop").checked,
    autoDeskew: $("opt-auto-deskew").checked,
    cleanMargins: $("opt-clean-margins").checked,
    minSpeckle: Number($("opt-speckle").value),
    thicknessAdjust: Number($("opt-thickness").value),
    smoothing: Number($("opt-smoothing").value),
    strokeScale: Number($("opt-stroke-scale").value),
    corners: customCorners,
  };
}

async function fileToDataUrl(file) {
  return await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("ファイル読み込みエラー"));
    reader.readAsDataURL(file);
  });
}

async function processFileIntoPageObject(file, paperStyle = "white") {
  const baseTitle = file.name.replace(/\.[^.]+$/, "") || "無題";
  if (file.name.toLowerCase().endsWith(".svg") || file.type === "image/svg+xml") {
    const text = await file.text();
    const parsed = parseImportedSvg(text);
    const page = createBlankPage(parsed.width, parsed.height, paperStyle);
    page.title = baseTitle;
    page.inkHtml = parsed.inkHtml;
    page.engine = parsed.engine;
    page.history = [parsed.inkHtml];
    page.historyIdx = 0;
    page.sourceFilename = file.name;
    return page;
  }

  const origDataUrl = await fileToDataUrl(file);
  const data = await scanner.convertImage(file, readScanOptions(null));
  const parsed = parseImportedSvg(data.svg);
  const page = createBlankPage(data.width, data.height, paperStyle);
  page.title = baseTitle;
  page.inkHtml = parsed.inkHtml;
  page.engine = data.engine;
  page.history = [parsed.inkHtml];
  page.historyIdx = 0;
  page.colors = data.colors || [];
  page.usedCorners = data.used_corners || [[0, 0], [1, 0], [1, 1], [0, 1]];
  page.sourceFile = file;
  page.sourceFilename = file.name;
  page.originalDataUrl = origDataUrl;
  page.croppedOriginalDataUrl = data.preview_original_data_url || origDataUrl;
  page.cleanedDataUrl = data.preview_cleaned_data_url || null;
  page.statsText = `${data.path_count} paths · ${data.processing_ms}ms`;
  return page;
}

async function handleIncomingFiles(fileList, { insertAt = null, replaceNotebook = null } = {}) {
  const files = Array.from(fileList || []).filter((f) => f && f.size > 0);
  if (!files.length) return;

  const isBlankSingleEmpty =
    state.pages.length === 1 && !editor.hasContent() && !state.pages[0].sourceFile && !state.currentDriveFileId;
  const shouldReplace = replaceNotebook === true || (replaceNotebook === null && isBlankSingleEmpty);

  state.heroDismissed = true;
  updateEmptyHeroVisibility();

  if (shouldReplace) {
    state.currentDriveFileId = null;
    $("note-title-input").value = files[0].name.replace(/\.[^.]+$/, "") || "無題のノート";
  }

  $("loading-overlay").classList.remove("hidden");
  const newPages = [];
  const paper = getCurrentPage().paperStyle || "white";

  try {
    for (let i = 0; i < files.length; i++) {
      $("loading-text").textContent =
        files.length > 1
          ? `画像をスキャン変換中 (${i + 1} / ${files.length} 枚目)...`
          : "影・罫線を除去して高精度ベクトル変換中...";
      const pageObj = await processFileIntoPageObject(files[i], paper);
      newPages.push(pageObj);
    }

    if (shouldReplace) {
      state.pages = newPages;
      state.currentPageIndex = 0;
    } else {
      syncCurrentPageFromEditor();
      const idx =
        insertAt === null
          ? state.currentPageIndex + 1
          : Math.max(0, Math.min(insertAt, state.pages.length));
      state.pages.splice(idx, 0, ...newPages);
      state.currentPageIndex = idx;
    }

    switchToPage(state.currentPageIndex, { saveCurrent: false });
    scheduleDraftAndCloudSync();
    showToast(
      newPages.length > 1
        ? `${newPages.length} ページの変換と追加が完了しました`
        : "変換が完了しました"
    );
  } catch (err) {
    if (err?.name !== "AbortError") {
      showToast(err?.message || "画像の変換に失敗しました", 3500);
    }
  } finally {
    $("loading-overlay").classList.add("hidden");
    $("loading-text").textContent = "影・罫線を除去して高精度ベクトル変換中...";
  }
}

async function reconvertCurrentPage() {
  const page = getCurrentPage();
  if (!page.sourceFile) return;

  if (state.convertController) state.convertController.abort();
  state.convertController = new AbortController();

  $("loading-overlay").classList.remove("hidden");
  $("loading-text").textContent = "設定を反映してこのページを再変換中...";
  try {
    const data = await scanner.convertImage(
      page.sourceFile,
      readScanOptions(page.customCorners),
      state.convertController.signal
    );
    const parsed = parseImportedSvg(data.svg);
    page.width = data.width;
    page.height = data.height;
    page.inkHtml = parsed.inkHtml;
    page.engine = data.engine;
    page.colors = data.colors || [];
    page.usedCorners = data.used_corners || page.usedCorners;
    page.croppedOriginalDataUrl = data.preview_original_data_url || page.originalDataUrl;
    page.cleanedDataUrl = data.preview_cleaned_data_url || null;
    page.statsText = `${data.path_count} paths · ${data.processing_ms}ms`;

    editor.loadInkContent({
      width: data.width,
      height: data.height,
      inkHtml: parsed.inkHtml,
      engine: data.engine,
    });
    syncCurrentPageFromEditor();
    updateCurrentPagePanelUi();
    if (state.activeView === "split" || state.activeView === "cleaned") {
      setView(state.activeView);
    }
    scheduleDraftAndCloudSync();
    showToast(`再変換完了 (${data.path_count} パス / ${data.processing_ms}ms)`);
  } catch (err) {
    if (err?.name !== "AbortError") {
      showToast(err?.message || "再変換に失敗しました", 3500);
    }
  } finally {
    $("loading-overlay").classList.add("hidden");
    $("loading-text").textContent = "影・罫線を除去して高精度ベクトル変換中...";
  }
}

function scheduleAutoReconvert() {
  const page = getCurrentPage();
  if (!page.sourceFile || !$("opt-auto-reconvert").checked) return;
  clearTimeout(state.reconvertTimer);
  state.reconvertTimer = setTimeout(() => reconvertCurrentPage(), 340);
}

async function loadSampleNote() {
  $("loading-overlay").classList.remove("hidden");
  $("loading-text").textContent = "サンプルノートを読み込み中...";
  try {
    let blob;
    try {
      const res = await fetch("./api/sample-note");
      if (res.ok) blob = await res.blob();
    } catch {
      // Pure static hosting (GitHub Pages) fallback below
    }
    if (!blob) {
      blob = await generateSampleNoteBlob();
    }
    const file = new File([blob], "sample_note.png", { type: "image/png" });
    await handleIncomingFiles([file], { replaceNotebook: editor.hasContent() ? false : true });
  } catch (err) {
    $("loading-overlay").classList.add("hidden");
    showToast(err?.message || "サンプル読み込みに失敗しました");
  }
}

function renderDetectedColors(colors) {
  const section = $("detected-colors-section");
  const list = $("detected-colors-list");
  list.innerHTML = "";
  if (!colors || !colors.length) {
    section.classList.add("hidden");
    return;
  }
  section.classList.remove("hidden");
  for (const hex of colors) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "detected-chip";
    chip.innerHTML = `<span class="detected-dot" style="background:${escapeHtml(hex)}"></span><span>${escapeHtml(hex)}</span>`;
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
  const quickBar = $("eraser-quick-bar");
  if (quickBar) {
    quickBar.classList.toggle("hidden", activeTool !== "eraser");
  }
}

function applyEraserSize(rawSize, { persist = true } = {}) {
  const val = editor.setEraserSize(rawSize);
  const label = `${val}px`;
  if ($("dock-eraser-size")) $("dock-eraser-size").value = String(val);
  if ($("insp-eraser-size")) $("insp-eraser-size").value = String(val);
  if ($("val-dock-eraser")) $("val-dock-eraser").textContent = label;
  if ($("val-insp-eraser")) $("val-insp-eraser").textContent = label;
  document.querySelectorAll("#eraser-presets .eraser-preset-btn").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.size) === val);
  });
  if (persist) {
    try { localStorage.setItem(STORAGE_KEYS.eraserSize, String(val)); } catch {}
  }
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
  document.querySelectorAll(".nudge-btn").forEach((b) => { b.disabled = !hasSelection; });

  const hasVtracer = selected.some((el) => el.getAttribute("data-engine") === "vtracer");
  $("vtracer-width-hint").classList.toggle("hidden", !hasVtracer);

  if (hasSelection) {
    const first = selected[0];
    const sw = editor.getElementStrokeWidth(first);
    const col = editor.getElementColor(first);
    const op = parseFloat(first.getAttribute("opacity") || "1");
    $("insp-stroke-width").value = String(sw);
    $("val-insp-width").textContent = `${sw.toFixed(1)}px`;
    if (/^#[0-9a-f]{6}$/i.test(col)) $("insp-color-picker").value = col;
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

/* ---------------- Page Insertion & Multi-Page Drawer ---------------- */

function getModalChosenInsertIndex() {
  const checked = document.querySelector('input[name="insert-pos"]:checked')?.value || "after";
  const total = state.pages.length;
  if (checked === "start") return 0;
  if (checked === "before") return state.currentPageIndex;
  if (checked === "after") return state.currentPageIndex + 1;
  if (checked === "end") return total;
  const num = parseInt($("insert-custom-index").value || "1", 10);
  if (Number.isNaN(num)) return total;
  return Math.max(0, Math.min(num - 1, total));
}

function openInsertPageModal({ presetIndex = null } = {}) {
  const total = state.pages.length;
  const cur1 = state.currentPageIndex + 1;
  $("insert-total-pages").textContent = String(total);
  $("insert-cur-before").textContent = String(cur1);
  $("insert-cur-after").textContent = String(cur1);
  $("insert-custom-index").max = String(total + 1);

  if (presetIndex !== null) {
    state.pendingInsertIndex = Math.max(0, Math.min(presetIndex, total));
    $("insert-custom-index").value = String(state.pendingInsertIndex + 1);
    const customRadio = document.querySelector('input[name="insert-pos"][value="custom"]');
    if (customRadio) customRadio.checked = true;
  } else {
    $("insert-custom-index").value = String(cur1 + 1);
    const afterRadio = document.querySelector('input[name="insert-pos"][value="after"]');
    if (afterRadio) afterRadio.checked = true;
  }

  const hasContent = editor.hasContent() || state.pages.length > 1 || Boolean(getCurrentPage().sourceFile);
  $("btn-replace-current-note").classList.toggle("hidden", !hasContent);
  $("insert-page-modal").classList.remove("hidden");
}

function insertBlankPageAt(idx) {
  syncCurrentPageFromEditor();
  const safeIdx = Math.max(0, Math.min(idx, state.pages.length));
  const ref = getCurrentPage();
  const blank = createBlankPage(ref.width || 1200, ref.height || 900, ref.paperStyle || "white");
  blank.title = `ページ ${safeIdx + 1}`;
  state.pages.splice(safeIdx, 0, blank);
  state.heroDismissed = true;
  switchToPage(safeIdx, { saveCurrent: false });
  scheduleDraftAndCloudSync();
  showToast(`${safeIdx + 1} ページ目に白紙ページを挿入しました`);
}

function renderPagesDrawer() {
  syncCurrentPageFromEditor();
  updatePageNavUi();
  const list = $("pages-list");
  list.innerHTML = "";

  const makeSlot = (insertIdx, label) => {
    const slot = document.createElement("div");
    slot.className = "page-insert-slot";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "page-insert-slot-btn";
    btn.textContent = label;
    btn.addEventListener("click", () => {
      openInsertPageModal({ presetIndex: insertIdx });
    });
    slot.appendChild(btn);
    return slot;
  };

  list.appendChild(makeSlot(0, "＋ 先頭（P.1の前）に画像 / ページを挿入"));

  state.pages.forEach((page, idx) => {
    const card = document.createElement("div");
    card.className = `page-card ${idx === state.currentPageIndex ? "active" : ""}`;
    const thumbUrl = renderPageThumbnailUrl(page);
    const parserDiv = document.createElement("div");
    parserDiv.innerHTML = page.inkHtml || "";
    const pCount = parserDiv.querySelectorAll("path, polyline, polygon, line, circle, ellipse, rect").length;

    card.innerHTML = `
      <img class="page-thumb" src="${thumbUrl}" alt="P.${idx + 1}" />
      <div class="page-card-info">
        <div class="page-card-title">P.${idx + 1} · ${escapeHtml(page.title || "ページ")}</div>
        <div class="note-card-meta">${page.width}×${page.height} · ${pCount} paths</div>
        <div class="page-card-actions">
          <button type="button" class="btn-mini p-open">開く</button>
          <button type="button" class="btn-mini p-rot" title="右に90°回転">↻</button>
          <button type="button" class="btn-mini p-up" ${idx === 0 ? "disabled" : ""}>▲</button>
          <button type="button" class="btn-mini p-down" ${idx === state.pages.length - 1 ? "disabled" : ""}>▼</button>
          <button type="button" class="btn-mini p-dup">複製</button>
          <button type="button" class="btn-mini btn-danger p-del" ${state.pages.length <= 1 ? "disabled" : ""}>削除</button>
        </div>
      </div>
    `;

    card.querySelector(".page-thumb").addEventListener("click", () => {
      switchToPage(idx);
      $("pages-drawer").classList.add("hidden");
    });
    card.querySelector(".p-open").addEventListener("click", () => {
      switchToPage(idx);
      $("pages-drawer").classList.add("hidden");
    });
    card.querySelector(".p-rot").addEventListener("click", async () => {
      if (idx !== state.currentPageIndex) {
        switchToPage(idx);
      }
      await rotateCurrentPage("cw");
    });
    card.querySelector(".p-up").addEventListener("click", () => {
      if (idx <= 0) return;
      const [moved] = state.pages.splice(idx, 1);
      state.pages.splice(idx - 1, 0, moved);
      if (state.currentPageIndex === idx) state.currentPageIndex = idx - 1;
      else if (state.currentPageIndex === idx - 1) state.currentPageIndex = idx;
      renderPagesDrawer();
      scheduleDraftAndCloudSync();
    });
    card.querySelector(".p-down").addEventListener("click", () => {
      if (idx >= state.pages.length - 1) return;
      const [moved] = state.pages.splice(idx, 1);
      state.pages.splice(idx + 1, 0, moved);
      if (state.currentPageIndex === idx) state.currentPageIndex = idx + 1;
      else if (state.currentPageIndex === idx + 1) state.currentPageIndex = idx;
      renderPagesDrawer();
      scheduleDraftAndCloudSync();
    });
    card.querySelector(".p-dup").addEventListener("click", () => {
      const clone = {
        ...page,
        id: `pg-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
        title: `${page.title || "ページ"} (コピー)`,
        history: [...(page.history || [page.inkHtml || ""])],
      };
      state.pages.splice(idx + 1, 0, clone);
      switchToPage(idx + 1, { saveCurrent: false });
      renderPagesDrawer();
      scheduleDraftAndCloudSync();
    });
    card.querySelector(".p-del").addEventListener("click", () => {
      if (state.pages.length <= 1) return;
      state.pages.splice(idx, 1);
      const nextIdx = Math.min(state.currentPageIndex, state.pages.length - 1);
      switchToPage(nextIdx, { saveCurrent: false });
      renderPagesDrawer();
      scheduleDraftAndCloudSync();
    });

    list.appendChild(card);
    list.appendChild(makeSlot(idx + 1, `＋ P.${idx + 1} の後ろに画像 / ページを挿入`));
  });
}

/* ---------------- Google Drive Sync & Folder Management ---------------- */

function getFolderNameById(folderId) {
  if (!folderId || folderId === "UNFILED" || folderId === drive.rootFolderId) return "未分類";
  const found = state.folders.find((f) => f.id === folderId);
  return found ? found.name : "未分類";
}

function updateActiveFolderUi() {
  const folderName = getFolderNameById(state.currentFolderId);
  $("active-folder-pill").textContent = `📁 ${folderName}`;

  const sel = $("note-folder-select");
  const curVal = state.currentFolderId || "UNFILED";
  sel.innerHTML = `<option value="UNFILED">FlashNotes (ルート / 未分類)</option>`;
  for (const f of state.folders) {
    const opt = document.createElement("option");
    opt.value = f.id;
    opt.textContent = `📁 ${f.name}`;
    sel.appendChild(opt);
  }
  sel.value = curVal === drive.rootFolderId ? "UNFILED" : curVal;
  if (!sel.value) sel.value = "UNFILED";
}

function isOnline() {
  return typeof navigator === "undefined" ? true : navigator.onLine !== false;
}

function ensureCurrentLocalId({ forceNew = false } = {}) {
  if (!forceNew && state.currentLocalId) return state.currentLocalId;
  if (!forceNew && state.currentDriveFileId) {
    state.currentLocalId = `drive:${state.currentDriveFileId}`;
    return state.currentLocalId;
  }
  state.currentLocalId = `local:${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
  return state.currentLocalId;
}

async function refreshOfflineLibrary() {
  const [offlineNotebooks, offlineFolders] = await Promise.all([
    listOfflineNotebooks(),
    loadOfflineFolders(),
  ]);
  state.offlineNotebooks = offlineNotebooks;
  if (!state.folders.length && offlineFolders.length) {
    state.folders = offlineFolders;
    updateActiveFolderUi();
  }
  updateNotesCountBadge();
}

function getMergedNotebooksList() {
  const online = isOnline() && drive.isConnected();
  const byKey = new Map();

  // First add Drive notebooks (if online & connected)
  if (online) {
    for (const nb of state.notebooks) {
      byKey.set(`drive:${nb.id}`, {
        id: nb.id,
        driveFileId: nb.id,
        localId: `drive:${nb.id}`,
        title: nb.title,
        folderId: nb.folderId,
        pageCount: nb.pageCount || 1,
        updatedAt: nb.updatedAt,
        cachedOffline: false,
        dirtySync: false,
        source: "drive",
      });
    }
  }

  // Merge offline notebooks (overlaying cache/dirty status or adding local-only notebooks)
  for (const off of state.offlineNotebooks) {
    const driveKey = off.driveFileId ? `drive:${off.driveFileId}` : null;
    if (driveKey && byKey.has(driveKey)) {
      const existing = byKey.get(driveKey);
      existing.cachedOffline = true;
      existing.localId = off.localId;
      existing.dirtySync = Boolean(off.dirtySync);
      if (off.dirtySync && off.updatedAt > (existing.updatedAt || "")) {
        existing.title = off.title;
        existing.pageCount = off.pageCount;
        existing.updatedAt = off.updatedAt;
      }
    } else {
      byKey.set(off.localId, {
        id: off.driveFileId || off.localId,
        driveFileId: off.driveFileId || null,
        localId: off.localId,
        title: off.title,
        folderId: off.folderId || "UNFILED",
        pageCount: off.pageCount || 1,
        updatedAt: off.updatedAt,
        cachedOffline: true,
        dirtySync: Boolean(off.dirtySync),
        source: off.driveFileId ? "cached_drive" : "local",
      });
    }
  }

  return Array.from(byKey.values()).sort((a, b) =>
    String(b.updatedAt || "").localeCompare(String(a.updatedAt || ""))
  );
}

function updateNotesCountBadge() {
  const merged = getMergedNotebooksList();
  $("notes-count-badge").textContent = String(merged.length);
}

async function persistCurrentNotebookOffline({ dirtySync = true, forceNew = false } = {}) {
  const notebookData = serializeNotebookJson();
  const localId = ensureCurrentLocalId({ forceNew });
  const saved = await saveOfflineNotebook({
    localId,
    driveFileId: forceNew ? null : state.currentDriveFileId,
    title: notebookData.title,
    folderId: state.currentFolderId,
    notebookData,
    dirtySync,
  });
  await refreshOfflineLibrary();
  return saved;
}

async function syncPendingOfflineNotebooks({ silent = false } = {}) {
  if (!isOnline() || !drive.isConnected()) return 0;
  const offlineList = await listOfflineNotebooks();
  const dirtyItems = offlineList.filter((item) => item.dirtySync);
  if (!dirtyItems.length) return 0;

  let syncedCount = 0;
  updateDriveUiStatus(true);
  try {
    for (const item of dirtyItems) {
      const full = await loadOfflineNotebook(item.localId);
      if (!full?.data) continue;
      try {
        const saved = await drive.saveNotebook({
          fileId: full.driveFileId || null,
          title: full.title,
          folderId: full.folderId,
          notebookData: full.data,
        });
        const nextLocalId = `drive:${saved.id}`;
        await saveOfflineNotebook({
          localId: nextLocalId,
          driveFileId: saved.id,
          title: saved.title,
          folderId: saved.folderId,
          notebookData: full.data,
          updatedAt: saved.updatedAt,
          dirtySync: false,
        });
        if (item.localId !== nextLocalId) {
          await deleteOfflineNotebook(item.localId);
        }
        if (state.currentLocalId === item.localId) {
          state.currentDriveFileId = saved.id;
          state.currentLocalId = nextLocalId;
        }
        syncedCount += 1;
      } catch {
        // Keep dirtySync=true to retry later
      }
    }
    if (syncedCount > 0) {
      await refreshOfflineLibrary();
      await refreshDriveFoldersAndNotebooks();
      if (!silent) {
        showToast(`オフライン保存のノート ${syncedCount} 件を Google Drive に同期しました`);
      }
    }
  } finally {
    updateDriveUiStatus(false);
  }
  return syncedCount;
}

function updateDriveUiStatus(syncing = false) {
  const st = drive.getStatus();
  const online = isOnline();
  const dot = $("drive-status-dot");
  const txt = $("drive-status-text");
  dot.classList.toggle("syncing", syncing);
  dot.classList.toggle("connected", !syncing && online && st.connected);
  dot.classList.toggle("offline", !syncing && !online);

  const dirtyCount = state.offlineNotebooks.filter((n) => n.dirtySync).length;

  if (syncing) {
    txt.textContent = "同期中...";
  } else if (!online) {
    txt.textContent = dirtyCount > 0 ? `オフライン (未同期 ${dirtyCount})` : "オフライン (端末保存)";
    $("drawer-auth-label").textContent =
      "現在オフラインです。ノートの閲覧・編集・保存は端末内で行え、オンライン復帰時に同期できます。";
    $("btn-drawer-connect").textContent = "オフライン中";
    $("drive-modal-status").textContent = "オフラインモード（端末内ストレージに保存中）";
    $("btn-modal-login").classList.toggle("hidden", st.connected);
    $("btn-modal-logout").classList.toggle("hidden", !st.connected);
  } else if (st.connected) {
    txt.textContent =
      dirtyCount > 0
        ? `未同期 ${dirtyCount} 件`
        : state.currentDriveFileId
        ? "Drive保存済"
        : "Drive接続中";
    $("drawer-auth-label").textContent = `接続中: ${st.userEmail || "Google Drive"} (FlashNotes フォルダ)`;
    $("btn-drawer-connect").textContent = "再接続";
    $("drive-modal-status").textContent = `接続済み (${st.userEmail || "Google Drive"})`;
    $("btn-modal-login").classList.add("hidden");
    $("btn-modal-logout").classList.remove("hidden");
  } else if (st.configured) {
    txt.textContent = state.offlineNotebooks.length ? "端末保存 (Drive未接続)" : "Drive未ログイン";
    $("drawer-auth-label").textContent =
      "Google Drive にログインするとクラウド同期・フォルダ整理ができます（未ログインでも端末保存可能）";
    $("btn-drawer-connect").textContent = "Drive ログイン";
    $("drive-modal-status").textContent = "クライアントID設定済み（未ログイン）";
    $("btn-modal-login").classList.remove("hidden");
    $("btn-modal-logout").classList.add("hidden");
  } else {
    txt.textContent = "端末保存モード";
    $("drawer-auth-label").textContent = "「⚙ 設定」から Google Drive 連携ができます（端末保存はそのまま利用可能）";
    $("btn-drawer-connect").textContent = "Drive 接続設定";
    $("drive-modal-status").textContent = "クライアントIDが未設定です";
    $("btn-modal-login").classList.remove("hidden");
    $("btn-modal-logout").classList.add("hidden");
  }
}

function serializeNotebookJson() {
  syncCurrentPageFromEditor();
  const title = $("note-title-input").value.trim() || "無題のノート";
  return {
    version: 2,
    title,
    folderId: state.currentFolderId,
    pages: state.pages.map((p) => ({
      id: p.id,
      title: p.title,
      width: p.width,
      height: p.height,
      paperStyle: p.paperStyle || "white",
      engine: p.engine || "drawn",
      inkHtml: p.inkHtml || "",
      colors: p.colors || [],
    })),
  };
}

function scheduleDraftAndCloudSync() {
  clearTimeout(state.draftTimer);
  const runIdleSave = () => {
    if (editor.isInteracting()) {
      clearTimeout(state.draftTimer);
      state.draftTimer = setTimeout(scheduleDraftAttempt, 1200);
      return;
    }
    const task = async () => {
      if (editor.isInteracting()) {
        clearTimeout(state.draftTimer);
        state.draftTimer = setTimeout(scheduleDraftAttempt, 1200);
        return;
      }
      const nb = serializeNotebookJson();
      const hasAnyContent =
        nb.pages.length > 1 ||
        nb.pages.some((p) => (p.inkHtml || "").trim().length > 0) ||
        Boolean(state.currentDriveFileId) ||
        Boolean(state.currentLocalId);
      if (hasAnyContent) {
        const localId = ensureCurrentLocalId();
        await saveOfflineNotebook({
          localId,
          driveFileId: state.currentDriveFileId,
          title: nb.title,
          folderId: state.currentFolderId,
          notebookData: nb,
          dirtySync: true,
        });
        await refreshOfflineLibrary();
        updateDriveUiStatus();
      }
      await saveActiveDraftBuffer({
        notebook: nb,
        currentPageIndex: state.currentPageIndex,
        currentDriveFileId: state.currentDriveFileId,
        currentLocalId: state.currentLocalId,
      });
    };
    if (typeof window.requestIdleCallback === "function") {
      window.requestIdleCallback(task, { timeout: 1500 });
    } else {
      task();
    }
  };
  const scheduleDraftAttempt = runIdleSave;
  state.draftTimer = setTimeout(runIdleSave, 1600);

  if (isOnline() && drive.isConnected() && state.currentDriveFileId) {
    clearTimeout(state.cloudAutoSaveTimer);
    state.cloudAutoSaveTimer = setTimeout(() => {
      if (editor.isInteracting()) {
        scheduleDraftAndCloudSync();
        return;
      }
      saveCurrentNotebookToDrive({ silent: true, forceNew: false }).catch(() => {});
    }, 2800);
  }
}

async function ensureDriveConnectedInteractive() {
  if (!isOnline()) {
    showToast("現在オフラインです。ノートは端末内に保存・閲覧できます", 3000);
    return false;
  }
  if (!drive.isConfigured()) {
    openDriveSettingsModal();
    showToast("先に Google OAuth クライアントID を設定してください");
    return false;
  }
  if (!drive.isConnected()) {
    try {
      await drive.connect({ interactive: true });
      await syncPendingOfflineNotebooks({ silent: false });
      await refreshDriveFoldersAndNotebooks();
      return true;
    } catch (err) {
      if (err?.code === "NEED_CLIENT_ID") {
        openDriveSettingsModal();
      } else {
        showToast(err?.message || "Google Drive ログインに失敗しました", 3500);
      }
      return false;
    }
  }
  return true;
}

async function refreshDriveFoldersAndNotebooks() {
  await refreshOfflineLibrary();
  if (!isOnline() || !drive.isConnected()) {
    updateDriveUiStatus(false);
    renderFoldersAndNotebooksUi();
    return;
  }
  updateDriveUiStatus(true);
  try {
    const [folders, notebooks] = await Promise.all([
      drive.listFolders(),
      drive.listNotebooks("ALL"),
    ]);
    state.folders = folders;
    state.notebooks = notebooks;
    await saveOfflineFolders(folders);
    updateNotesCountBadge();
    updateActiveFolderUi();
    renderFoldersAndNotebooksUi();
  } catch (err) {
    if (isOnline()) {
      showToast(err?.message || "Google Drive の一覧取得に失敗しました", 3500);
    }
    renderFoldersAndNotebooksUi();
  } finally {
    updateDriveUiStatus(false);
  }
}

function renderFoldersAndNotebooksUi() {
  const chipsEl = $("folder-chips");
  chipsEl.innerHTML = "";

  const makeChip = (id, label) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `folder-chip ${state.activeFilterFolderId === id ? "active" : ""}`;
    b.textContent = label;
    b.addEventListener("click", () => {
      state.activeFilterFolderId = id;
      renderFoldersAndNotebooksUi();
    });
    return b;
  };

  chipsEl.appendChild(makeChip("ALL", "📚 すべて"));
  chipsEl.appendChild(makeChip("UNFILED", "📄 未分類"));
  for (const f of state.folders) {
    chipsEl.appendChild(makeChip(f.id, `📁 ${f.name}`));
  }

  const isCustomFolder =
    state.activeFilterFolderId !== "ALL" && state.activeFilterFolderId !== "UNFILED";
  const canEditDriveFolders = isOnline() && drive.isConnected();
  $("btn-rename-folder").disabled = !isCustomFolder || !canEditDriveFolders;
  $("btn-delete-folder").disabled = !isCustomFolder || !canEditDriveFolders;

  const list = $("notes-list");
  list.innerHTML = "";

  const merged = getMergedNotebooksList();
  updateNotesCountBadge();

  if (!merged.length) {
    if (!isOnline()) {
      list.innerHTML =
        '<p class="hint-text">端末に保存されたノートはまだありません。現在のノートを「保存」するとオフラインでもいつでも開けます。</p>';
    } else if (!drive.isConnected()) {
      list.innerHTML =
        '<p class="hint-text">「保存」すると端末にオフライン保存されます。「Drive ログイン」すると Google Drive のフォルダやクラウドノートも同期できます。</p>';
    } else {
      list.innerHTML = '<p class="hint-text">保存されたノートはまだありません。</p>';
    }
    return;
  }

  const filtered = merged.filter((n) => {
    if (state.activeFilterFolderId === "ALL") return true;
    if (state.activeFilterFolderId === "UNFILED") {
      return !n.folderId || n.folderId === "UNFILED" || n.folderId === drive.rootFolderId;
    }
    return n.folderId === state.activeFilterFolderId;
  });

  if (!filtered.length) {
    list.innerHTML = '<p class="hint-text">このフォルダに保存されたノートはありません。</p>';
    return;
  }

  for (const nb of filtered) {
    const card = document.createElement("div");
    card.className = "note-card";
    const dateStr = nb.updatedAt
      ? new Date(nb.updatedAt).toLocaleString("ja-JP", {
          month: "numeric",
          day: "numeric",
          hour: "2-digit",
          minute: "2-digit",
        })
      : "";
    const folderLabel = getFolderNameById(nb.folderId);

    const statusBadge = nb.dirtySync
      ? '<span class="badge badge-warn">未同期</span>'
      : nb.cachedOffline
      ? '<span class="badge badge-offline">オフライン可</span>'
      : "";

    const folderOptions = [
      `<option value="UNFILED" ${
        !nb.folderId || nb.folderId === "UNFILED" || nb.folderId === drive.rootFolderId ? "selected" : ""
      }>未分類</option>`,
      ...state.folders.map(
        (f) => `<option value="${escapeHtml(f.id)}" ${nb.folderId === f.id ? "selected" : ""}>📁 ${escapeHtml(f.name)}</option>`
      ),
    ].join("");

    card.innerHTML = `
      <div class="note-card-top">
        <span class="note-card-title">${escapeHtml(nb.title)}</span>
        <div class="note-card-badges">${statusBadge}<span class="badge">${nb.pageCount || 1} P</span></div>
      </div>
      <div class="note-card-meta">📁 ${escapeHtml(folderLabel)} · 更新 ${dateStr}</div>
      <div class="note-card-actions">
        <button type="button" class="btn btn-primary btn-mini open-nb-btn">開く</button>
        <select class="compact-select move-folder-sel" aria-label="フォルダを移動">${folderOptions}</select>
        <button type="button" class="btn btn-danger btn-mini del-nb-btn">削除</button>
      </div>
    `;

    card.querySelector(".open-nb-btn").addEventListener("click", () => {
      if (nb.driveFileId && isOnline() && drive.isConnected() && !nb.dirtySync) {
        loadNotebookFromDrive(nb.driveFileId);
      } else if (nb.cachedOffline) {
        loadNotebookFromOffline(nb.localId);
      } else if (nb.driveFileId) {
        loadNotebookFromDrive(nb.driveFileId);
      }
    });
    card.querySelector(".move-folder-sel").addEventListener("change", async (e) => {
      const destId = e.target.value;
      updateDriveUiStatus(true);
      try {
        if (nb.driveFileId && isOnline() && drive.isConnected()) {
          await drive.moveNotebook(nb.driveFileId, destId);
        }
        if (nb.cachedOffline) {
          const full = await loadOfflineNotebook(nb.localId);
          if (full?.data) {
            await saveOfflineNotebook({
              localId: full.localId,
              driveFileId: full.driveFileId,
              title: full.title,
              folderId: destId,
              notebookData: full.data,
              updatedAt: new Date().toISOString(),
              dirtySync: !(nb.driveFileId && isOnline() && drive.isConnected()),
            });
          }
        }
        if (
          (nb.driveFileId && state.currentDriveFileId === nb.driveFileId) ||
          (nb.localId && state.currentLocalId === nb.localId)
        ) {
          state.currentFolderId = destId;
          updateActiveFolderUi();
        }
        await refreshDriveFoldersAndNotebooks();
        showToast("フォルダを移動しました");
      } catch (err) {
        showToast(err?.message || "移動に失敗しました");
      } finally {
        updateDriveUiStatus(false);
      }
    });
    card.querySelector(".del-nb-btn").addEventListener("click", async () => {
      updateDriveUiStatus(true);
      try {
        if (nb.driveFileId && isOnline() && drive.isConnected()) {
          await drive.deleteNotebook(nb.driveFileId);
        }
        if (nb.localId) {
          await deleteOfflineNotebook(nb.localId);
        }
        if (nb.driveFileId && state.currentDriveFileId === nb.driveFileId) state.currentDriveFileId = null;
        if (nb.localId && state.currentLocalId === nb.localId) state.currentLocalId = null;
        await refreshDriveFoldersAndNotebooks();
        showToast(
          nb.driveFileId && isOnline() && drive.isConnected()
            ? "Google Drive のゴミ箱と端末キャッシュから削除しました"
            : "端末に保存されたノートを削除しました"
        );
      } catch (err) {
        showToast(err?.message || "削除に失敗しました");
      } finally {
        updateDriveUiStatus(false);
      }
    });

    list.appendChild(card);
  }
}

function applyLoadedNotebookToState({ data, driveFileId = null, localId = null, folderId = "UNFILED" }) {
  const pagesRaw =
    Array.isArray(data.pages) && data.pages.length
      ? data.pages
      : [
          {
            width: data.width || 1200,
            height: data.height || 900,
            paperStyle: data.paperStyle || "white",
            engine: data.engine || "drawn",
            inkHtml: data.inkHtml || "",
          },
        ];

  state.pages = pagesRaw.map((p, idx) => ({
    ...createBlankPage(p.width || 1200, p.height || 900, p.paperStyle || "white"),
    id: p.id || `pg-${idx + 1}`,
    title: p.title || `ページ ${idx + 1}`,
    engine: p.engine || "drawn",
    inkHtml: p.inkHtml || "",
    history: [p.inkHtml || ""],
    historyIdx: 0,
    colors: p.colors || [],
  }));
  state.currentDriveFileId = driveFileId || null;
  state.currentLocalId = localId || (driveFileId ? `drive:${driveFileId}` : null);
  state.currentFolderId = folderId || "UNFILED";
  state.heroDismissed = true;
  $("note-title-input").value = data.title || "無題のノート";
  updateActiveFolderUi();
  switchToPage(0, { saveCurrent: false });
  $("notes-drawer").classList.add("hidden");
  saveActiveDraftBuffer({
    notebook: serializeNotebookJson(),
    currentPageIndex: 0,
    currentDriveFileId: state.currentDriveFileId,
    currentLocalId: state.currentLocalId,
  });
}

async function saveCurrentNotebookToDrive({ forceNew = false, silent = false } = {}) {
  const notebookData = serializeNotebookJson();
  // Always persist to local IndexedDB first so offline edits are never lost
  const prevLocalId = forceNew ? null : state.currentLocalId;
  const localRecord = await persistCurrentNotebookOffline({ dirtySync: true, forceNew });

  if (!isOnline()) {
    updateDriveUiStatus(false);
    renderFoldersAndNotebooksUi();
    if (!silent) {
      showToast(`オフラインで端末に保存しました (${notebookData.pages.length} ページ)`);
    }
    return;
  }

  if (!silent && !drive.isConnected()) {
    const ok = await ensureDriveConnectedInteractive();
    if (!ok) {
      updateDriveUiStatus(false);
      renderFoldersAndNotebooksUi();
      showToast(`端末に保存しました (${notebookData.pages.length} ページ・Drive未ログイン)`);
      return;
    }
  } else if (!drive.isConnected()) {
    return;
  }

  updateDriveUiStatus(true);
  try {
    const saved = await drive.saveNotebook({
      fileId: forceNew ? null : state.currentDriveFileId,
      title: notebookData.title,
      folderId: state.currentFolderId,
      notebookData,
    });
    const nextLocalId = `drive:${saved.id}`;
    state.currentDriveFileId = saved.id;
    state.currentLocalId = nextLocalId;
    await saveOfflineNotebook({
      localId: nextLocalId,
      driveFileId: saved.id,
      title: saved.title,
      folderId: saved.folderId,
      notebookData,
      updatedAt: saved.updatedAt,
      dirtySync: false,
    });
    if (localRecord?.localId && localRecord.localId !== nextLocalId) {
      await deleteOfflineNotebook(localRecord.localId);
    } else if (prevLocalId && prevLocalId !== nextLocalId && prevLocalId.startsWith("local:")) {
      await deleteOfflineNotebook(prevLocalId);
    }
    await refreshDriveFoldersAndNotebooks();
    if (!silent) {
      showToast(`Google Drive と端末に保存しました (${saved.pageCount} ページ)`);
    }
  } catch (err) {
    if (!silent) {
      showToast("端末に保存しました（Google Drive 同期は後ほど再試行されます）", 3500);
    }
  } finally {
    updateDriveUiStatus(false);
  }
}

async function loadNotebookFromOffline(localId) {
  const cached = await loadOfflineNotebook(localId);
  if (!cached?.data) {
    showToast("端末内に保存データが見つかりませんでした");
    return;
  }
  applyLoadedNotebookToState({
    data: cached.data,
    driveFileId: cached.driveFileId || null,
    localId: cached.localId,
    folderId: cached.folderId || "UNFILED",
  });
  updateDriveUiStatus(false);
  showToast(`「${cached.title || "ノート"}」(${state.pages.length} ページ) を端末から開きました`);
}

async function loadNotebookFromDrive(fileId) {
  if (!isOnline() || !drive.isConnected()) {
    const cached = await loadOfflineNotebook(`drive:${fileId}`);
    if (cached?.data) {
      await loadNotebookFromOffline(`drive:${fileId}`);
      return;
    }
    if (!isOnline()) {
      showToast("このノートは未キャッシュのため、オンライン時に一度開くとオフライン対応になります", 3800);
      return;
    }
    if (!(await ensureDriveConnectedInteractive())) return;
  }
  updateDriveUiStatus(true);
  try {
    const loaded = await drive.loadNotebook(fileId);
    const data = loaded.data || {};
    const localId = `drive:${loaded.fileId}`;
    await saveOfflineNotebook({
      localId,
      driveFileId: loaded.fileId,
      title: data.title || "無題のノート",
      folderId: loaded.folderId || "UNFILED",
      notebookData: data,
      updatedAt: loaded.updatedAt || new Date().toISOString(),
      dirtySync: false,
    });
    await refreshOfflineLibrary();
    applyLoadedNotebookToState({
      data,
      driveFileId: loaded.fileId,
      localId,
      folderId: loaded.folderId || "UNFILED",
    });
    showToast(`「${data.title || "ノート"}」(${state.pages.length} ページ) を開きました`);
  } catch (err) {
    const cached = await loadOfflineNotebook(`drive:${fileId}`);
    if (cached?.data) {
      await loadNotebookFromOffline(`drive:${fileId}`);
      return;
    }
    showToast(err?.message || "Google Drive からの読み込みに失敗しました", 3500);
  } finally {
    updateDriveUiStatus(false);
  }
}

function openDriveSettingsModal() {
  $("gdrive-client-id-input").value = drive.getClientId() || "";
  $("drive-origin-input").value = window.location.origin;
  $("drive-share-url-input").value = drive.getShareableConfigUrl();
  updateDriveUiStatus();
  $("drive-settings-modal").classList.remove("hidden");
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

function openCropModal() {
  const page = getCurrentPage();
  if (!page.sourceFile || !page.originalDataUrl) {
    showToast("元画像のあるページでのみ調整できます");
    return;
  }
  state.cropModalCorners = (page.usedCorners || [[0, 0], [1, 0], [1, 1], [0, 1]]).map((p) => [p[0], p[1]]);
  $("crop-img").src = page.originalDataUrl;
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
  window.addEventListener("pointermove", (e) => { if (activeIdx >= 0) updateCorner(e.clientX, e.clientY); });
  window.addEventListener("pointerup", () => { activeIdx = -1; });
  window.addEventListener("pointercancel", () => { activeIdx = -1; });

  $("btn-open-crop").addEventListener("click", openCropModal);
  $("btn-sub-crop").addEventListener("click", openCropModal);
  $("btn-close-crop").addEventListener("click", () => $("crop-modal").classList.add("hidden"));
  document.querySelectorAll("[data-close-crop]").forEach((el) => {
    el.addEventListener("click", () => $("crop-modal").classList.add("hidden"));
  });

  $("btn-crop-auto").addEventListener("click", async () => {
    const page = getCurrentPage();
    if (!page.sourceFile) return;
    try {
      const res = await scanner.detectPageCorners(page.sourceFile);
      if (Array.isArray(res.corners) && res.corners.length === 4) {
        state.cropModalCorners = res.corners.map((p) => [p[0], p[1]]);
        renderCropOverlay();
      }
    } catch {
      // Keep current corners
    }
  });
  $("btn-crop-full").addEventListener("click", () => {
    state.cropModalCorners = [[0, 0], [1, 0], [1, 1], [0, 1]];
    renderCropOverlay();
  });
  $("btn-crop-apply").addEventListener("click", () => {
    const page = getCurrentPage();
    page.customCorners = state.cropModalCorners.map((p) => [p[0], p[1]]);
    $("crop-modal").classList.add("hidden");
    reconvertCurrentPage();
  });
}

/* ---------------- Bind UI Events & Restore Draft ---------------- */

async function initApp() {
  initTheme();
  setupResponsivePanels();
  setupSplitComparisonDrag();
  setupCropModalEvents();
  updatePenDockIndicator();
  updatePageNavUi();
  updateActiveFolderUi();
  updateDriveUiStatus();

  // Export dropdown menu toggle
  $("btn-export-menu").addEventListener("click", (e) => {
    e.stopPropagation();
    const menu = $("export-menu");
    const open = menu.classList.contains("hidden");
    menu.classList.toggle("hidden", !open);
    $("btn-export-menu").setAttribute("aria-expanded", String(open));
  });
  window.addEventListener("click", (e) => {
    if (!e.target.closest?.("#export-menu-wrap")) {
      $("export-menu").classList.add("hidden");
      $("btn-export-menu").setAttribute("aria-expanded", "false");
    }
  });

  // Upload & Dropzone (multi-file!)
  const triggerSmartUpload = () => {
    const hasExisting =
      editor.hasContent() || state.pages.length > 1 || Boolean(getCurrentPage().sourceFile);
    if (hasExisting) {
      openInsertPageModal();
    } else {
      $("file-input").click();
    }
  };
  $("btn-add-images").addEventListener("click", triggerSmartUpload);
  $("file-input").addEventListener("change", (e) => {
    if (e.target.files?.length) {
      handleIncomingFiles(e.target.files);
    }
    e.target.value = "";
  });

  const dropzone = $("dropzone");
  dropzone.addEventListener("click", triggerSmartUpload);
  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("drag-over"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    if (e.dataTransfer?.files?.length) {
      handleIncomingFiles(e.dataTransfer.files);
    }
  });

  // Hero card actions
  $("btn-hero-upload").addEventListener("click", () => $("file-input").click());
  $("btn-hero-sample").addEventListener("click", loadSampleNote);
  $("btn-hero-drive").addEventListener("click", async () => {
    $("notes-drawer").classList.remove("hidden");
    if (drive.isConfigured() && !drive.isConnected()) {
      await ensureDriveConnectedInteractive();
    } else {
      await refreshDriveFoldersAndNotebooks();
    }
  });
  $("btn-hero-blank").addEventListener("click", () => {
    state.heroDismissed = true;
    updateEmptyHeroVisibility();
    editor.setTool("pen");
    updateToolButtons("pen");
    showToast("ペンモードに切り替えました");
  });

  // Page navigation & Insert Modal
  $("btn-prev-page").addEventListener("click", () => {
    if (state.currentPageIndex > 0) switchToPage(state.currentPageIndex - 1);
  });
  $("btn-next-page").addEventListener("click", () => {
    if (state.currentPageIndex < state.pages.length - 1) switchToPage(state.currentPageIndex + 1);
  });
  $("btn-open-pages").addEventListener("click", () => {
    renderPagesDrawer();
    $("pages-drawer").classList.remove("hidden");
  });
  $("btn-close-pages").addEventListener("click", () => $("pages-drawer").classList.add("hidden"));
  document.querySelectorAll("[data-close-pages]").forEach((el) => {
    el.addEventListener("click", () => $("pages-drawer").classList.add("hidden"));
  });

  $("btn-open-insert").addEventListener("click", () => openInsertPageModal());
  $("btn-open-insert-from-panel").addEventListener("click", () => openInsertPageModal());
  $("btn-pages-insert-dialog").addEventListener("click", () => openInsertPageModal());
  $("btn-close-insert").addEventListener("click", () => $("insert-page-modal").classList.add("hidden"));
  document.querySelectorAll("[data-close-insert]").forEach((el) => {
    el.addEventListener("click", () => $("insert-page-modal").classList.add("hidden"));
  });

  $("btn-insert-choose-images").addEventListener("click", () => {
    state.pendingInsertIndex = getModalChosenInsertIndex();
    $("insert-page-modal").classList.add("hidden");
    $("insert-file-input").click();
  });
  $("insert-file-input").addEventListener("change", (e) => {
    if (e.target.files?.length) {
      handleIncomingFiles(e.target.files, {
        insertAt: state.pendingInsertIndex,
        replaceNotebook: false,
      });
    }
    e.target.value = "";
  });
  $("btn-insert-blank-page").addEventListener("click", () => {
    const idx = getModalChosenInsertIndex();
    $("insert-page-modal").classList.add("hidden");
    insertBlankPageAt(idx);
  });
  $("btn-replace-current-note").addEventListener("click", () => {
    $("insert-page-modal").classList.add("hidden");
    const input = document.createElement("input");
    input.type = "file";
    input.accept = "image/*,.svg";
    input.multiple = true;
    input.onchange = () => {
      if (input.files?.length) {
        handleIncomingFiles(input.files, { replaceNotebook: true });
      }
    };
    input.click();
  });

  // Scan option controls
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
  $("btn-reconvert").addEventListener("click", reconvertCurrentPage);

  // View tabs, paper, zoom
  document.querySelectorAll("#view-tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => setView(btn.dataset.view));
  });
  $("paper-style-select").addEventListener("change", (e) => setPaperStyle(e.target.value));
  $("btn-rotate-page-ccw").addEventListener("click", () => rotateCurrentPage("ccw"));
  $("btn-rotate-page-cw").addEventListener("click", () => rotateCurrentPage("cw"));
  $("btn-zoom-in").addEventListener("click", () => editor.setZoom(editor.zoom * 1.2));
  $("btn-zoom-out").addEventListener("click", () => editor.setZoom(editor.zoom * 0.82));
  $("btn-zoom-reset").addEventListener("click", () => editor.setZoom(1.0));
  $("btn-zoom-fit").addEventListener("click", () => editor.fitToScreen());

  // Eraser Size (saved preference + synced sliders/presets/steppers)
  const savedEraser = parseInt(localStorage.getItem(STORAGE_KEYS.eraserSize) || "20", 10);
  applyEraserSize(Number.isNaN(savedEraser) ? 20 : savedEraser, { persist: false });
  $("dock-eraser-size").addEventListener("input", (e) => applyEraserSize(e.target.value));
  $("insp-eraser-size").addEventListener("input", (e) => applyEraserSize(e.target.value));
  $("btn-eraser-minus").addEventListener("click", () => applyEraserSize(editor.eraserSize - 4));
  $("btn-eraser-plus").addEventListener("click", () => applyEraserSize(editor.eraserSize + 4));
  document.querySelectorAll("#eraser-presets .eraser-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyEraserSize(btn.dataset.size));
  });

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
  $("opt-pressure").addEventListener("change", (e) => editor.setUsePressure(e.target.checked));

  // Right Inspector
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

  // Export Actions
  const closeExportMenu = () => {
    $("export-menu").classList.add("hidden");
    $("btn-export-menu").setAttribute("aria-expanded", "false");
  };
  $("btn-download-pdf").addEventListener("click", async () => {
    closeExportMenu();
    syncCurrentPageFromEditor();
    const title = $("note-title-input").value.trim() || "FlashNotes";
    $("loading-overlay").classList.remove("hidden");
    $("loading-text").textContent = "A4ぴったりPDFを作成中...";
    try {
      const res = await exportMultiPageA4Pdf(title, state.pages, {
        includePaper: true,
        onProgress: (cur, tot) => {
          $("loading-text").textContent = `A4ぴったりPDFを作成中 (${cur} / ${tot} ページ)...`;
        },
      });
      showToast(`全${res.pageCount}ページを1枚=A4 1ページでPDF保存しました`);
    } catch (err) {
      showToast(err?.message || "PDF書き出しエラー", 3500);
    } finally {
      $("loading-overlay").classList.add("hidden");
      $("loading-text").textContent = "影・罫線を除去して高精度ベクトル変換中...";
    }
  });
  $("btn-download-svg").addEventListener("click", () => {
    closeExportMenu();
    syncCurrentPageFromEditor();
    const includePaper = $("opt-export-paper").checked;
    const svgStr = serializeCleanSvg($("editor-svg"), {
      includePaper,
      paperStyle: getCurrentPage().paperStyle,
    });
    const base = ($("note-title-input").value.trim() || "flashnotes").replace(/[\\/:*?"<>|]/g, "_");
    const suffix = state.pages.length > 1 ? `_p${state.currentPageIndex + 1}` : "";
    downloadSvg(svgStr, `${base}${suffix}.svg`);
    showToast("SVGファイルを書き出しました");
  });
  $("btn-download-all-svg").addEventListener("click", () => {
    closeExportMenu();
    syncCurrentPageFromEditor();
    const includePaper = $("opt-export-paper").checked;
    const base = ($("note-title-input").value.trim() || "flashnotes").replace(/[\\/:*?"<>|]/g, "_");
    state.pages.forEach((p, idx) => {
      const svgStr = serializePageToSvg(p, { includePaper, paperStyle: p.paperStyle || "white" });
      downloadSvg(svgStr, `${base}_p${idx + 1}.svg`);
    });
    showToast(`${state.pages.length} ページ分のSVGを書き出しました`);
  });
  $("btn-download-png").addEventListener("click", async () => {
    closeExportMenu();
    syncCurrentPageFromEditor();
    const page = getCurrentPage();
    const includePaper = $("opt-export-paper").checked;
    const svgStr = serializeCleanSvg($("editor-svg"), { includePaper, paperStyle: page.paperStyle });
    const base = ($("note-title-input").value.trim() || "flashnotes").replace(/[\\/:*?"<>|]/g, "_");
    const bg = page.paperStyle === "transparent" && !includePaper ? "transparent" : "#ffffff";
    try {
      await exportPng(svgStr, editor.width, editor.height, {
        scale: 2,
        backgroundColor: bg,
        filename: `${base}_p${state.currentPageIndex + 1}.png`,
      });
      showToast("PNG画像を書き出しました");
    } catch (err) {
      showToast(err?.message || "PNG書き出しエラー");
    }
  });
  $("btn-print-pdf").addEventListener("click", () => {
    closeExportMenu();
    syncCurrentPageFromEditor();
    try {
      printMultiPageNotebook($("note-title-input").value.trim() || "FlashNotes", state.pages, {
        includePaper: true,
      });
    } catch (err) {
      showToast(err?.message || "印刷を開けませんでした");
    }
  });
  $("btn-export-svg-drive").addEventListener("click", async () => {
    closeExportMenu();
    if (!(await ensureDriveConnectedInteractive())) return;
    syncCurrentPageFromEditor();
    const page = getCurrentPage();
    const svgStr = serializeCleanSvg($("editor-svg"), {
      includePaper: $("opt-export-paper").checked,
      paperStyle: page.paperStyle,
    });
    const base = ($("note-title-input").value.trim() || "flashnotes").replace(/[\\/:*?"<>|]/g, "_");
    const fname = state.pages.length > 1 ? `${base}_p${state.currentPageIndex + 1}.svg` : `${base}.svg`;
    updateDriveUiStatus(true);
    try {
      await drive.exportSvgToDrive(fname, svgStr, state.currentFolderId);
      showToast(`Google Drive に「${fname}」を書き出しました`);
    } catch (err) {
      showToast(err?.message || "Drive 書き出しに失敗しました", 3500);
    } finally {
      updateDriveUiStatus(false);
    }
  });
  $("btn-open-drive-settings").addEventListener("click", () => {
    closeExportMenu();
    openDriveSettingsModal();
  });

  // Google Drive Explorer Drawer & Folder CRUD
  $("note-title-input").addEventListener("input", scheduleDraftAndCloudSync);
  $("note-folder-select").addEventListener("change", async (e) => {
    state.currentFolderId = e.target.value;
    updateActiveFolderUi();
    if (drive.isConnected() && state.currentDriveFileId) {
      await drive.moveNotebook(state.currentDriveFileId, state.currentFolderId).catch(() => {});
      await refreshDriveFoldersAndNotebooks();
      showToast("フォルダを変更しました");
    } else {
      scheduleDraftAndCloudSync();
    }
  });
  $("btn-manage-folders-inline").addEventListener("click", async () => {
    $("notes-drawer").classList.remove("hidden");
    if (drive.isConfigured() && !drive.isConnected()) {
      await ensureDriveConnectedInteractive();
    } else {
      await refreshDriveFoldersAndNotebooks();
    }
  });

  $("btn-drive-status").addEventListener("click", async () => {
    if (!isOnline()) {
      await refreshOfflineLibrary();
      renderFoldersAndNotebooksUi();
      $("notes-drawer").classList.remove("hidden");
    } else if (!drive.isConfigured()) {
      openDriveSettingsModal();
    } else if (!drive.isConnected()) {
      await ensureDriveConnectedInteractive();
    } else {
      $("notes-drawer").classList.remove("hidden");
      await refreshDriveFoldersAndNotebooks();
    }
  });

  $("btn-save-note").addEventListener("click", () => saveCurrentNotebookToDrive({ forceNew: false }));
  $("btn-save-new-note").addEventListener("click", () => saveCurrentNotebookToDrive({ forceNew: true }));
  $("btn-new-blank-notebook").addEventListener("click", () => {
    state.currentDriveFileId = null;
    state.currentLocalId = null;
    state.pages = [createBlankPage(1200, 900, "white")];
    state.currentPageIndex = 0;
    state.heroDismissed = true;
    $("note-title-input").value = "新しいノート";
    switchToPage(0, { saveCurrent: false });
    $("notes-drawer").classList.add("hidden");
    showToast("新しい白紙ノートを開始しました");
  });
  $("btn-open-notes").addEventListener("click", async () => {
    await refreshOfflineLibrary();
    renderFoldersAndNotebooksUi();
    $("notes-drawer").classList.remove("hidden");
    if (isOnline() && drive.isConnected()) refreshDriveFoldersAndNotebooks();
  });
  $("btn-close-notes").addEventListener("click", () => $("notes-drawer").classList.add("hidden"));
  document.querySelectorAll("[data-close-drawer]").forEach((el) => {
    el.addEventListener("click", () => $("notes-drawer").classList.add("hidden"));
  });

  $("btn-drawer-connect").addEventListener("click", ensureDriveConnectedInteractive);
  $("btn-drawer-settings").addEventListener("click", openDriveSettingsModal);
  $("btn-refresh-drive").addEventListener("click", refreshDriveFoldersAndNotebooks);

  $("btn-create-folder").addEventListener("click", async () => {
    if (!(await ensureDriveConnectedInteractive())) return;
    const name = $("new-folder-name").value.trim();
    if (!name) {
      showToast("フォルダ名を入力してください");
      return;
    }
    try {
      const created = await drive.createFolder(name);
      $("new-folder-name").value = "";
      state.activeFilterFolderId = created.id;
      await refreshDriveFoldersAndNotebooks();
      showToast(`フォルダ「${created.name}」を作成しました`);
    } catch (err) {
      showToast(err?.message || "フォルダ作成に失敗しました");
    }
  });
  $("btn-rename-folder").addEventListener("click", async () => {
    if (!(await ensureDriveConnectedInteractive())) return;
    const fId = state.activeFilterFolderId;
    if (fId === "ALL" || fId === "UNFILED") return;
    const curName = getFolderNameById(fId);
    const next = window.prompt("新しいフォルダ名を入力", curName);
    if (!next || !next.trim()) return;
    try {
      await drive.renameFolder(fId, next.trim());
      await refreshDriveFoldersAndNotebooks();
      showToast("フォルダ名を変更しました");
    } catch (err) {
      showToast(err?.message || "名前変更に失敗しました");
    }
  });
  $("btn-delete-folder").addEventListener("click", async () => {
    if (!(await ensureDriveConnectedInteractive())) return;
    const fId = state.activeFilterFolderId;
    if (fId === "ALL" || fId === "UNFILED") return;
    const curName = getFolderNameById(fId);
    if (!window.confirm(`フォルダ「${curName}」を削除してゴミ箱へ移動しますか？`)) return;
    try {
      await drive.deleteFolder(fId);
      if (state.currentFolderId === fId) state.currentFolderId = "UNFILED";
      state.activeFilterFolderId = "ALL";
      await refreshDriveFoldersAndNotebooks();
      showToast("フォルダを削除しました");
    } catch (err) {
      showToast(err?.message || "フォルダ削除に失敗しました");
    }
  });

  // Drive Settings Modal
  $("btn-close-drive-modal").addEventListener("click", () => $("drive-settings-modal").classList.add("hidden"));
  document.querySelectorAll("[data-close-drive-modal]").forEach((el) => {
    el.addEventListener("click", () => $("drive-settings-modal").classList.add("hidden"));
  });
  $("btn-save-client-id").addEventListener("click", async () => {
    const val = $("gdrive-client-id-input").value.trim();
    if (!val || !val.includes(".apps.googleusercontent.com")) {
      showToast("正しい Google OAuth クライアントID (.apps.googleusercontent.com) を入力してください");
      return;
    }
    drive.setClientId(val);
    $("drive-share-url-input").value = drive.getShareableConfigUrl();
    const ok = await ensureDriveConnectedInteractive();
    if (ok) {
      $("drive-settings-modal").classList.add("hidden");
      showToast("Google Drive に接続しました");
    }
  });
  $("btn-modal-login").addEventListener("click", async () => {
    const ok = await ensureDriveConnectedInteractive();
    if (ok) $("drive-settings-modal").classList.add("hidden");
  });
  $("btn-modal-logout").addEventListener("click", () => {
    drive.signOut();
    showToast("Google Drive からログアウトしました");
  });
  $("btn-copy-origin").addEventListener("click", async () => {
    await navigator.clipboard.writeText($("drive-origin-input").value).catch(() => {});
    showToast("オリジンURLをコピーしました");
  });
  $("btn-copy-share-url").addEventListener("click", async () => {
    await navigator.clipboard.writeText($("drive-share-url-input").value).catch(() => {});
    showToast("共有URLをコピーしました");
  });

  // Register Service Worker for full iPad/Mobile/Desktop offline PWA support
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }

  // Load cached offline notebooks & folders immediately (works 100% offline)
  await refreshOfflineLibrary();
  updateDriveUiStatus();

  // Restore draft buffer if user was editing before OAuth redirect / reload
  const draft = await loadActiveDraftBuffer();
  if (draft?.notebook?.pages?.length) {
    const nb = draft.notebook;
    const anyInk = nb.pages.some((p) => (p.inkHtml || "").trim().length > 0);
    if (anyInk || nb.pages.length > 1) {
      state.pages = nb.pages.map((p, idx) => ({
        ...createBlankPage(p.width || 1200, p.height || 900, p.paperStyle || "white"),
        id: p.id || `pg-${idx + 1}`,
        title: p.title || `ページ ${idx + 1}`,
        engine: p.engine || "drawn",
        inkHtml: p.inkHtml || "",
        history: [p.inkHtml || ""],
        historyIdx: 0,
        colors: p.colors || [],
      }));
      state.currentDriveFileId = draft.currentDriveFileId || null;
      state.currentLocalId = draft.currentLocalId || (draft.currentDriveFileId ? `drive:${draft.currentDriveFileId}` : null);
      state.currentFolderId = nb.folderId || "UNFILED";
      state.heroDismissed = true;
      $("note-title-input").value = nb.title || "無題のノート";
      updateActiveFolderUi();
      switchToPage(draft.currentPageIndex || 0, { saveCurrent: false });
    }
  }

  updateEmptyHeroVisibility();

  // Online/offline transition handlers + automatic sync on reconnect
  window.addEventListener("offline", () => {
    updateDriveUiStatus(false);
    renderFoldersAndNotebooksUi();
    showToast("オフラインモードに切り替えました（編集・保存は端末内に自動保存されます）", 3200);
  });
  window.addEventListener("online", async () => {
    updateDriveUiStatus(false);
    if (drive.isConfigured() && !drive.isConnected()) {
      await drive.trySilentConnect().catch(() => {});
    }
    if (drive.isConnected()) {
      await syncPendingOfflineNotebooks({ silent: false });
      await refreshDriveFoldersAndNotebooks();
    } else {
      renderFoldersAndNotebooksUi();
    }
  });

  // Attempt silent auto-login (restores valid cached token or refreshes via GIS without consent prompt)
  if (isOnline() && drive.isConfigured()) {
    drive
      .trySilentConnect()
      .then(async (ok) => {
        if (ok) {
          updateDriveUiStatus();
          await syncPendingOfflineNotebooks({ silent: false });
          return refreshDriveFoldersAndNotebooks();
        }
      })
      .catch(() => {});
  }

  // Silently refresh token when returning to the tab after sleep/background
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && isOnline() && drive.isConfigured() && !drive.isConnected()) {
      drive
        .trySilentConnect()
        .then(async (ok) => {
          if (ok) {
            updateDriveUiStatus();
            await syncPendingOfflineNotebooks({ silent: true });
          }
        })
        .catch(() => {});
    }
  });
}

initApp();
