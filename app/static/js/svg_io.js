/**
 * SVG serialization, import parsing, and SVG/PNG export utilities.
 */

const SVG_NS = "http://www.w3.org/2000/svg";

function buildPaperDefsAndRect(paperStyle, width, height) {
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

  const defs = document.createElementNS(SVG_NS, "defs");
  const pattern = document.createElementNS(SVG_NS, "pattern");
  pattern.setAttribute("id", "fn-paper-pattern");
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
  patRect.setAttribute("fill", "url(#fn-paper-pattern)");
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

  // Strip transient editor overlays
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
  let engine = inkLayer?.getAttribute("data-engine") || "imported";

  let inkHtml = "";
  if (inkLayer) {
    inkHtml = inkLayer.innerHTML;
  } else {
    // Wrap loose paths/shapes from external SVGs into editable elements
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
