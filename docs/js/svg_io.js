/**
 * SVG serialization, import parsing, thumbnail rendering, sample generation, and SVG/PNG/Print export.
 */

const SVG_NS = "http://www.w3.org/2000/svg";

function buildPaperDefsAndRect(paperStyle, width, height, idPrefix = "fn") {
  if (!paperStyle || paperStyle === "transparent") {
    return null;
  }

  const group = document.createElementNS(SVG_NS, "g");
  group.setAttribute("id", "paper-background");

  const bgRect = document.createElementNS(SVG_NS, "rect");
  bgRect.setAttribute("x", "0");
  bgRect.setAttribute("y", "0");
  bgRect.setAttribute("width", String(width));
  bgRect.setAttribute("height", String(height));
  bgRect.setAttribute("fill", paperStyle === "lined" ? "#fffef9" : "#ffffff");
  group.appendChild(bgRect);

  if (paperStyle === "white") {
    return { defs: null, group };
  }

  const patId = `${idPrefix}-paper-pattern`;
  const defs = document.createElementNS(SVG_NS, "defs");
  const pattern = document.createElementNS(SVG_NS, "pattern");
  pattern.setAttribute("id", patId);
  pattern.setAttribute("patternUnits", "userSpaceOnUse");

  if (paperStyle === "lined") {
    pattern.setAttribute("width", String(width));
    pattern.setAttribute("height", "40");
    const line = document.createElementNS(SVG_NS, "line");
    line.setAttribute("x1", "0");
    line.setAttribute("y1", "39.5");
    line.setAttribute("x2", String(width));
    line.setAttribute("y2", "39.5");
    line.setAttribute("stroke", "#cbd5e1");
    line.setAttribute("stroke-width", "1");
    pattern.appendChild(line);
  } else if (paperStyle === "grid") {
    pattern.setAttribute("width", "32");
    pattern.setAttribute("height", "32");
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", "M 32 0 L 0 0 0 32");
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "#cbd5e1");
    path.setAttribute("stroke-width", "1");
    pattern.appendChild(path);
  } else if (paperStyle === "dots") {
    pattern.setAttribute("width", "28");
    pattern.setAttribute("height", "28");
    const dot = document.createElementNS(SVG_NS, "circle");
    dot.setAttribute("cx", "14");
    dot.setAttribute("cy", "14");
    dot.setAttribute("r", "1.4");
    dot.setAttribute("fill", "#94a3b8");
    pattern.appendChild(dot);
  }

  defs.appendChild(pattern);

  const patRect = document.createElementNS(SVG_NS, "rect");
  patRect.setAttribute("x", "0");
  patRect.setAttribute("y", "0");
  patRect.setAttribute("width", String(width));
  patRect.setAttribute("height", String(height));
  patRect.setAttribute("fill", `url(#${patId})`);
  group.appendChild(patRect);

  return { defs, group };
}

/**
 * Produce a clean, standards-compliant SVG 1.1 document string without editor UI overlays.
 */
export function serializeCleanSvg(svgEl, { includePaper = false, paperStyle = "white" } = {}) {
  const clone = svgEl.cloneNode(true);
  clone.setAttribute("xmlns", SVG_NS);
  clone.setAttribute("version", "1.1");

  const width = Number(clone.getAttribute("width")) || 1200;
  const height = Number(clone.getAttribute("height")) || 900;
  if (!clone.getAttribute("viewBox")) {
    clone.setAttribute("viewBox", `0 0 ${width} ${height}`);
  }

  const overlay = clone.querySelector("#editor-overlay");
  if (overlay) {
    overlay.remove();
  }
  const existingPaper = clone.querySelector("#paper-background");
  if (existingPaper) {
    existingPaper.remove();
  }

  if (includePaper && paperStyle && paperStyle !== "transparent") {
    const built = buildPaperDefsAndRect(paperStyle, width, height);
    if (built) {
      if (built.defs) {
        clone.insertBefore(built.defs, clone.firstChild);
      }
      const inkLayer = clone.querySelector("#ink-layer");
      if (inkLayer) {
        clone.insertBefore(built.group, inkLayer);
      } else {
        clone.insertBefore(built.group, clone.firstChild);
      }
    }
  }

  const serializer = new XMLSerializer();
  let xml = serializer.serializeToString(clone);
  if (!xml.startsWith("<?xml")) {
    xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + xml;
  }
  return xml;
}

/**
 * Serialize a page snapshot object ({ width, height, inkHtml, engine, paperStyle }) to SVG.
 */
export function serializePageToSvg(page, { includePaper = false, paperStyle = null } = {}) {
  const svg = document.createElementNS(SVG_NS, "svg");
  const w = Math.max(100, Math.round(page?.width || 1200));
  const h = Math.max(100, Math.round(page?.height || 900));
  svg.setAttribute("xmlns", SVG_NS);
  svg.setAttribute("version", "1.1");
  svg.setAttribute("width", String(w));
  svg.setAttribute("height", String(h));
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);

  const g = document.createElementNS(SVG_NS, "g");
  g.setAttribute("id", "ink-layer");
  g.setAttribute("data-engine", page?.engine || "drawn");
  g.innerHTML = page?.inkHtml || "";
  svg.appendChild(g);

  return serializeCleanSvg(svg, {
    includePaper,
    paperStyle: paperStyle ?? page?.paperStyle ?? "white",
  });
}

/**
 * Build an inline data URL preview SVG for thumbnails in the page strip.
 */
export function renderPageThumbnailUrl(page) {
  const svgStr = serializePageToSvg(page, {
    includePaper: true,
    paperStyle: page?.paperStyle || "white",
  });
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svgStr)}`;
}

/**
 * Parse an uploaded/saved SVG document string into { width, height, inkHtml, engine }.
 */
export function parseImportedSvg(svgText) {
  const parser = new DOMParser();
  const doc = parser.parseFromString(svgText, "image/svg+xml");
  const parseErr = doc.querySelector("parsererror");
  if (parseErr) {
    throw new Error("SVGの解析に失敗しました。");
  }

  const root = doc.documentElement;
  let width = parseFloat(root.getAttribute("width") || "0");
  let height = parseFloat(root.getAttribute("height") || "0");
  const viewBox = root.getAttribute("viewBox");
  if (viewBox) {
    const parts = viewBox.trim().split(/[\s,]+/).map(Number);
    if (parts.length === 4 && parts[2] > 0 && parts[3] > 0) {
      if (!width) width = parts[2];
      if (!height) height = parts[3];
    }
  }
  width = Math.max(100, Math.round(width || 1200));
  height = Math.max(100, Math.round(height || 900));

  const inkLayer = root.querySelector("#ink-layer");
  const engine = inkLayer?.getAttribute("data-engine") || "imported";

  let inkHtml = "";
  if (inkLayer) {
    inkHtml = inkLayer.innerHTML;
  } else {
    const nodes = root.querySelectorAll("path, polyline, polygon, line, circle, ellipse, rect");
    const fragments = [];
    nodes.forEach((node) => {
      if (node.closest("defs") || node.closest("#paper-background")) return;
      fragments.push(node.outerHTML);
    });
    inkHtml = fragments.join("\n");
  }

  return { width, height, inkHtml, engine };
}

export function downloadSvg(svgString, filename = "flashnotes.svg") {
  const blob = new Blob([svgString], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename.endsWith(".svg") ? filename : `${filename}.svg`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function exportPng(
  svgString,
  width,
  height,
  { scale = 2, backgroundColor = "#ffffff", filename = "flashnotes.png" } = {}
) {
  const svgBlob = new Blob([svgString], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(svgBlob);

  try {
    const img = await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("PNG書き出し用のSVG描画に失敗しました。"));
      image.src = url;
    });

    const canvas = document.createElement("canvas");
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const ctx = canvas.getContext("2d");
    if (backgroundColor && backgroundColor !== "transparent") {
      ctx.fillStyle = backgroundColor;
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    }
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    const pngBlob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!pngBlob) {
      throw new Error("PNGの生成に失敗しました。");
    }
    const pngUrl = URL.createObjectURL(pngBlob);
    const a = document.createElement("a");
    a.href = pngUrl;
    a.download = filename.endsWith(".png") ? filename : `${filename}.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(pngUrl), 1000);
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * Open a clean print/Save-as-PDF sheet containing all pages of the current notebook.
 */
export function printMultiPageNotebook(title, pages, { includePaper = true } = {}) {
  const win = window.open("", "_blank");
  if (!win) {
    throw new Error("ポップアップがブロックされました。ブラウザ設定で許可してください。");
  }
  const landscapeVotes = (pages || []).filter((p) => (p?.width || 1200) > (p?.height || 900)).length;
  const isMajorityLandscape = landscapeVotes >= (pages?.length || 1) / 2;
  const pageBlocks = pages
    .map((p, idx) => {
      const svg = serializePageToSvg(p, {
        includePaper,
        paperStyle: p.paperStyle || "white",
      });
      return `<section class="print-page" aria-label="Page ${idx + 1}">${svg}</section>`;
    })
    .join("\n");

  const safeTitle = String(title || "FlashNotes").replace(/</g, "&lt;");
  win.document.write(`<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8" />
<title>${safeTitle}</title>
<style>
  @page { size: A4 ${isMajorityLandscape ? "landscape" : "portrait"}; margin: 0; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #e2e8f0; font-family: sans-serif; }
  .print-page {
    background: #fff;
    margin: 12px auto;
    width: 100%;
    max-width: ${isMajorityLandscape ? "297mm" : "210mm"};
    aspect-ratio: ${isMajorityLandscape ? "297 / 210" : "210 / 297"};
    padding: 3mm;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 6px 24px rgba(0,0,0,.15);
    page-break-after: always;
    break-after: page;
  }
  .print-page:last-child { page-break-after: auto; break-after: auto; }
  .print-page svg { display: block; width: 100%; height: 100%; max-width: 100%; max-height: 100%; object-fit: contain; }
  @media print {
    html, body { margin: 0; padding: 0; background: #fff; }
    .print-page {
      margin: 0;
      padding: 2.5mm;
      box-shadow: none;
      width: 100vw;
      height: 100vh;
      max-width: none;
      aspect-ratio: auto;
      overflow: hidden;
    }
  }
</style>
</head>
<body>${pageBlocks}<script>window.onload=()=>{setTimeout(()=>window.print(),250);};</script></body>
</html>`);
  win.document.close();
}

/**
 * Synthesize a realistic shaded notebook PNG Blob purely in the browser (works offline on GitHub Pages).
 */
export async function generateSampleNoteBlob() {
  const w = 1040;
  const h = 760;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");

  const imgData = ctx.createImageData(w, h);
  const d = imgData.data;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const diag = (x / w) * 0.62 + (y / h) * 0.38;
      const shadow = 1.0 - 0.52 * (1.0 / (1.0 + Math.exp(-10.0 * (diag - 0.48))));
      const idx = (y * w + x) * 4;
      d[idx] = Math.round(244 * shadow);
      d[idx + 1] = Math.round(236 * shadow);
      d[idx + 2] = Math.round(222 * shadow);
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);

  // Faint notebook ruled lines (using globalAlpha to blend over curved lighting)
  ctx.strokeStyle = "rgba(110, 122, 132, 0.32)";
  ctx.lineWidth = 1.6;
  for (let y = 84; y < h - 36; y += 52) {
    ctx.beginPath();
    ctx.moveTo(36, y);
    ctx.lineTo(w - 36, y);
    ctx.stroke();
  }

  // Dark pen handwriting + math diagram
  ctx.strokeStyle = "rgba(22, 24, 30, 0.92)";
  ctx.fillStyle = "rgba(22, 24, 30, 0.92)";
  ctx.lineWidth = 4;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.font = "bold 40px sans-serif";
  ctx.fillText("Vector Note #01", 120, 130);
  ctx.beginPath();
  ctx.moveTo(120, 145);
  ctx.lineTo(440, 145);
  ctx.stroke();

  // Sine wave
  ctx.beginPath();
  for (let i = 0; i <= 32; i++) {
    const px = 120 + i * 11;
    const py = 240 - Math.sin(i * 0.42) * 34;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();

  // Blue axes & parabola
  ctx.strokeStyle = "rgba(32, 92, 210, 0.92)";
  ctx.fillStyle = "rgba(32, 92, 210, 0.92)";
  ctx.beginPath();
  ctx.moveTo(570, 440);
  ctx.lineTo(920, 440);
  ctx.moveTo(610, 490);
  ctx.lineTo(610, 190);
  ctx.stroke();
  ctx.beginPath();
  for (let t = 0; t <= 18; t++) {
    const px = 620 + t * 14;
    const py = 428 - t * t * 0.65;
    if (t === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.font = "bold 30px sans-serif";
  ctx.fillText("y = x^2", 740, 235);

  // Red box + circle
  ctx.strokeStyle = "rgba(210, 38, 42, 0.92)";
  ctx.fillStyle = "rgba(210, 38, 42, 0.92)";
  ctx.strokeRect(130, 440, 340, 175);
  ctx.fillText("Check Point!", 175, 515);
  ctx.beginPath();
  ctx.arc(760, 595, 58, 0, Math.PI * 2);
  ctx.stroke();

  return await new Promise((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error("サンプル画像生成に失敗しました"))),
      "image/png"
    );
  });
}
