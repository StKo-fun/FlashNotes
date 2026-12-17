/**
 * Pure Client-Side Multi-Page ISO A4 PDF 1.4 Generator.
 * Maps 1 notebook page cleanly to 1 exact A4 sheet (Landscape for wide spreads, Portrait for tall pages)
 * rendered at high print resolution without external libraries or browser header/footer clutter.
 */

import { serializePageToSvg } from "./svg_io.js";

const A4_PORTRAIT_PT = [595.28, 841.89];
const A4_LANDSCAPE_PT = [841.89, 595.28];

async function renderSvgPageToA4JpegBytes(page, { includePaper = true, dpi = 300 } = {}) {
  const isLandscape = (page?.width || 1200) > (page?.height || 900);
  const [ptW, ptH] = isLandscape ? A4_LANDSCAPE_PT : A4_PORTRAIT_PT;

  // Convert PDF points (1/72 in) to raster pixels at target DPI
  const scaleDpi = dpi / 72;
  const pxW = Math.round(ptW * scaleDpi);
  const pxH = Math.round(ptH * scaleDpi);

  const paperStyle = includePaper ? page?.paperStyle || "white" : "white";
  const svgStr = serializePageToSvg(page, {
    includePaper: true,
    paperStyle: paperStyle === "transparent" ? "white" : paperStyle,
  });

  const svgBlob = new Blob([svgStr], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(svgBlob);

  try {
    const img = await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("PDF出力用のページ描画に失敗しました。"));
      image.src = url;
    });

    const canvas = document.createElement("canvas");
    canvas.width = pxW;
    canvas.height = pxH;
    const ctx = canvas.getContext("2d", { alpha: false });
    ctx.fillStyle = paperStyle === "lined" ? "#fffef9" : "#ffffff";
    ctx.fillRect(0, 0, pxW, pxH);

    // Clean 2.5mm printer-safe quiet margin (~0.85% of A4) while filling the A4 sheet proportionally
    const marginPx = Math.round(Math.min(pxW, pxH) * (2.5 / 210));
    const availW = Math.max(10, pxW - marginPx * 2);
    const availH = Math.max(10, pxH - marginPx * 2);
    const srcW = Math.max(1, page?.width || img.naturalWidth || 1200);
    const srcH = Math.max(1, page?.height || img.naturalHeight || 900);
    const fitScale = Math.min(availW / srcW, availH / srcH);
    const drawW = srcW * fitScale;
    const drawH = srcH * fitScale;
    const dx = (pxW - drawW) * 0.5;
    const dy = (pxH - drawH) * 0.5;

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, dx, dy, drawW, drawH);

    let jpgBlob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
    if (!jpgBlob && dpi > 200) {
      // Fallback for mobile memory limits
      return await renderSvgPageToA4JpegBytes(page, { includePaper, dpi: 200 });
    }
    if (!jpgBlob) {
      throw new Error("A4 PDF用JPEGのエンコードに失敗しました。");
    }
    const buf = await jpgBlob.arrayBuffer();
    return {
      jpgBytes: new Uint8Array(buf),
      pxW,
      pxH,
      ptW,
      ptH,
    };
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function buildMultiPageA4PdfBlob(pages, { includePaper = true, onProgress = null } = {}) {
  const validPages = Array.isArray(pages) && pages.length ? pages : [];
  if (!validPages.length) {
    throw new Error("PDFに書き出すページがありません。");
  }

  const encoder = new TextEncoder();
  const chunks = [];
  let cursor = 0;

  const pushBytes = (u8) => {
    chunks.push(u8);
    cursor += u8.byteLength;
  };
  const pushStr = (str) => pushBytes(encoder.encode(str));

  // Header + binary marker
  pushStr("%PDF-1.4\n");
  pushBytes(new Uint8Array([0x25, 0xe2, 0xe3, 0xcf, 0xd3, 0x0a]));

  const pageObjIds = [];
  const totalPages = validPages.length;
  const dpi = totalPages > 16 ? 216 : 300;

  const offsets = new Map();
  const nextObjId = (id, writeBody) => {
    offsets.set(id, cursor);
    pushStr(`${id} 0 obj\n`);
    writeBody();
    pushStr("\nendobj\n");
  };

  // Reserve 1 = Catalog, 2 = Pages; page objects start at 3 (3 objs per page)
  const firstPageId = 3;
  for (let i = 0; i < totalPages; i++) {
    pageObjIds.push(firstPageId + i * 3);
  }

  nextObjId(1, () => {
    pushStr("<< /Type /Catalog /Pages 2 0 R >>");
  });

  nextObjId(2, () => {
    const kids = pageObjIds.map((id) => `${id} 0 R`).join(" ");
    pushStr(`<< /Type /Pages /Kids [ ${kids} ] /Count ${totalPages} >>`);
  });

  for (let i = 0; i < totalPages; i++) {
    if (typeof onProgress === "function") {
      onProgress(i + 1, totalPages);
    }
    const { jpgBytes, pxW, pxH, ptW, ptH } = await renderSvgPageToA4JpegBytes(validPages[i], {
      includePaper,
      dpi,
    });
    const pageId = firstPageId + i * 3;
    const contId = pageId + 1;
    const imgId = pageId + 2;

    const contentStreamStr = `q\n${ptW.toFixed(2)} 0 0 ${ptH.toFixed(2)} 0 0 cm\n/Im0 Do\nQ\n`;
    const contentBytes = encoder.encode(contentStreamStr);

    nextObjId(pageId, () => {
      pushStr(
        `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${ptW.toFixed(2)} ${ptH.toFixed(2)}] /Resources << /XObject << /Im0 ${imgId} 0 R >> >> /Contents ${contId} 0 R >>`
      );
    });

    nextObjId(contId, () => {
      pushStr(`<< /Length ${contentBytes.byteLength} >>\nstream\n`);
      pushBytes(contentBytes);
      pushStr("endstream");
    });

    nextObjId(imgId, () => {
      pushStr(
        `<< /Type /XObject /Subtype /Image /Width ${pxW} /Height ${pxH} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${jpgBytes.byteLength} >>\nstream\n`
      );
      pushBytes(jpgBytes);
      pushStr("\nendstream");
    });
  }

  const maxObjId = firstPageId + totalPages * 3 - 1;
  const xrefOffset = cursor;
  pushStr(`xref\n0 ${maxObjId + 1}\n`);
  pushStr("0000000000 65535 f \r\n");
  for (let id = 1; id <= maxObjId; id++) {
    const off = offsets.get(id) || 0;
    pushStr(`${String(off).padStart(10, "0")} 00000 n \r\n`);
  }
  pushStr(`trailer\n<< /Size ${maxObjId + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`);

  return new Blob(chunks, { type: "application/pdf" });
}

export async function exportMultiPageA4Pdf(
  title,
  pages,
  { includePaper = true, filename = null, onProgress = null } = {}
) {
  const blob = await buildMultiPageA4PdfBlob(pages, { includePaper, onProgress });
  const safeBase = (filename || title || "flashnotes").replace(/[\\/:*?"<>|]/g, "_");
  const dlName = safeBase.toLowerCase().endsWith(".pdf") ? safeBase : `${safeBase}.pdf`;

  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = dlName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
  return { blob, filename: dlName, pageCount: pages.length };
}
