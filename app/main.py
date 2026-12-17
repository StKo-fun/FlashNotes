"""FastAPI entrypoint for FlashNotes."""

from __future__ import annotations

import base64
import json
import socket
import time
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import segno
import vtracer
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from app import storage
from app.pipeline.preprocess import (
    PreprocessOptions,
    QualityMode,
    detect_page_corners,
    load_image_from_bytes,
    preprocess_image,
)
from app.pipeline.vectorize_stroke import vectorize_centerline
from app.pipeline.vectorize_vtracer import vectorize_vtracer
from app.schemas import (
    ConvertResponse,
    DetectPageResponse,
    HealthResponse,
    NoteCreate,
    NoteDetail,
    NoteSummary,
    NoteUpdate,
    ServerInfoResponse,
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "docs"

app = FastAPI(title="FlashNotes", version="0.4.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _detect_lan_ip() -> str:
    """Detect the host's primary LAN IPv4 address without sending network traffic."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    finally:
        sock.close()

    try:
        hostname_ip = socket.gethostbyname(socket.gethostname())
        if hostname_ip and not hostname_ip.startswith("127."):
            return hostname_ip
    except OSError:
        pass
    return "127.0.0.1"


def _encode_png_data_url(bgr: np.ndarray) -> str:
    ok, png_buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG preview")
    b64 = base64.b64encode(png_buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _parse_corners_json(corners_str: str) -> list[list[float]] | None:
    if not corners_str.strip():
        return None
    try:
        parsed = json.loads(corners_str)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="トリミング座標のJSON形式が不正です。") from exc
    if not isinstance(parsed, list) or len(parsed) != 4:
        raise HTTPException(status_code=400, detail="トリミング座標は4点である必要があります。")
    out: list[list[float]] = []
    for pt in parsed:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise HTTPException(status_code=400, detail="トリミング座標の各点は [x, y] である必要があります。")
        out.append([max(0.0, min(1.0, float(pt[0]))), max(0.0, min(1.0, float(pt[1])))])
    return out


def _build_sample_note_png() -> bytes:
    """Generate a realistic photographed notebook page with shadow, ruled lines, and 3-color ink."""
    w, h = 1100, 820
    rng = np.random.default_rng(7)

    paper = np.full((h, w, 3), (222, 236, 245), dtype=np.float32)
    grain = rng.normal(0.0, 2.2, size=(h, w, 1)).astype(np.float32)
    paper = np.clip(paper + grain, 0, 255)

    yy, xx = np.mgrid[0:h, 0:w]
    diag = (xx / float(w)) * 0.62 + (yy / float(h)) * 0.38
    shadow = 1.0 - 0.54 * (1.0 / (1.0 + np.exp(-10.0 * (diag - 0.48))))
    img = np.clip(paper * shadow[:, :, None], 0, 255).astype(np.uint8)

    for y in range(86, h - 40, 56):
        cv2.line(img, (36, y), (w - 36, y), (168, 178, 184), 2, cv2.LINE_AA)
    cv2.line(img, (118, 36), (118, h - 36), (165, 165, 205), 2, cv2.LINE_AA)

    ink_black = (24, 24, 30)
    cv2.putText(img, "Vector Note #01", (150, 136), cv2.FONT_HERSHEY_SIMPLEX, 1.45, ink_black, 4, cv2.LINE_AA)
    cv2.line(img, (150, 152), (555, 152), ink_black, 4, cv2.LINE_AA)

    wave = np.array(
        [[160 + i * 26, int(255 - 32 * np.sin(i * 0.7))] for i in range(15)],
        dtype=np.int32,
    )
    cv2.polylines(img, [wave], False, ink_black, 5, cv2.LINE_AA)

    cv2.line(img, (170, 360), (260, 360), ink_black, 5, cv2.LINE_AA)
    cv2.line(img, (215, 315), (215, 405), ink_black, 5, cv2.LINE_AA)
    cv2.line(img, (310, 320), (390, 400), ink_black, 5, cv2.LINE_AA)
    cv2.line(img, (390, 320), (310, 400), ink_black, 5, cv2.LINE_AA)

    ink_blue = (198, 76, 28)
    cv2.arrowedLine(img, (620, 470), (960, 470), ink_blue, 4, cv2.LINE_AA, tipLength=0.04)
    cv2.arrowedLine(img, (660, 520), (660, 210), ink_blue, 4, cv2.LINE_AA, tipLength=0.05)
    parabola = np.array(
        [[670 + t * 14, int(455 - (t * t) * 0.65)] for t in range(19)],
        dtype=np.int32,
    )
    cv2.polylines(img, [parabola], False, ink_blue, 5, cv2.LINE_AA)
    cv2.putText(img, "y = x^2", (775, 255), cv2.FONT_HERSHEY_SIMPLEX, 1.0, ink_blue, 3, cv2.LINE_AA)

    ink_red = (34, 38, 212)
    cv2.rectangle(img, (165, 475), (515, 655), ink_red, 5, cv2.LINE_AA)
    cv2.putText(img, "Check Point!", (210, 550), cv2.FONT_HERSHEY_SIMPLEX, 1.15, ink_red, 4, cv2.LINE_AA)
    cv2.polylines(
        img,
        [np.array([[220, 600], [245, 628], [305, 578]], dtype=np.int32)],
        False,
        ink_red,
        5,
        cv2.LINE_AA,
    )
    cv2.circle(img, (810, 645), 62, ink_red, 5, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode sample note")
    return buf.tobytes()


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        opencv_version=cv2.__version__,
        vtracer_version=getattr(vtracer, "__version__", "unknown"),
    )


@app.get("/api/server-info", response_model=ServerInfoResponse)
async def server_info(request: Request) -> ServerInfoResponse:
    ip = _detect_lan_ip()
    port = request.url.port or 8000
    lan_url = f"http://{ip}:{port}"
    qr = segno.make(lan_url)
    qr_svg = qr.svg_inline(scale=5, border=2, dark="#18181b")
    return ServerInfoResponse(
        lan_url=lan_url,
        ip=ip,
        port=port,
        qr_svg=qr_svg,
    )


@app.get("/api/sample-note")
async def sample_note() -> Response:
    png_bytes = _build_sample_note_png()
    return Response(content=png_bytes, media_type="image/png")


@app.post("/api/detect-page", response_model=DetectPageResponse)
async def detect_page(file: UploadFile = File(...)) -> DetectPageResponse:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="画像ファイルが空です。")
    try:
        bgr = load_image_from_bytes(raw_bytes, max_dimension=1600)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"画像の読み込みに失敗しました: {exc}") from exc

    corners, detected = detect_page_corners(bgr)
    h, w = bgr.shape[:2]
    return DetectPageResponse(detected=detected, corners=corners, width=w, height=h)


@app.post("/api/convert", response_model=ConvertResponse)
async def convert_note(
    file: UploadFile = File(...),
    engine: Literal["centerline", "vtracer"] = Form("vtracer"),
    quality_mode: QualityMode = Form("high"),
    color_mode: Literal["color", "monochrome"] = Form("color"),
    mono_color: str = Form("#111827"),
    max_colors: int = Form(5),
    sensitivity: int = Form(50),
    shadow_strength: int = Form(65),
    remove_lines: bool = Form(True),
    auto_crop: bool = Form(True),
    auto_deskew: bool = Form(True),
    clean_margins: bool = Form(True),
    corners: str = Form(""),
    min_speckle: int = Form(1),
    thickness_adjust: int = Form(0),
    smoothing: float = Form(1.2),
    stroke_scale: float = Form(1.0),
    max_dimension: int = Form(0),
) -> ConvertResponse:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="画像ファイルが空です。")

    parsed_corners = _parse_corners_json(corners)
    resolved_max_dim = max(400, min(2800, max_dimension)) if max_dimension > 0 else 0

    t0 = time.perf_counter()
    options = PreprocessOptions(
        quality_mode=quality_mode,
        color_mode=color_mode,
        mono_color=mono_color,
        max_colors=max(2, min(8, max_colors)),
        sensitivity=max(0, min(100, sensitivity)),
        shadow_strength=max(0, min(100, shadow_strength)),
        remove_lines=remove_lines,
        auto_crop=auto_crop,
        auto_deskew=auto_deskew,
        clean_margins=clean_margins,
        min_speckle=max(0, min(50, min_speckle)),
        thickness_adjust=max(-3, min(3, thickness_adjust)),
        max_dimension=resolved_max_dim,
        corners=parsed_corners,
    )

    try:
        prep = preprocess_image(raw_bytes, options)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"画像の読み込みに失敗しました: {exc}") from exc

    if engine == "vtracer":
        svg_str, path_count, colors = vectorize_vtracer(
            prep,
            color_mode=color_mode,
            filter_speckle=max(1, min(32, min_speckle)),
            smoothing=max(0.5, min(5.0, smoothing)),
            max_colors=options.max_colors,
        )
    else:
        svg_str, path_count, colors = vectorize_centerline(
            prep,
            smoothing=max(0.4, min(5.0, smoothing)),
            stroke_scale=max(0.4, min(3.0, stroke_scale)),
        )

    try:
        preview_cleaned = _encode_png_data_url(prep.cleaned_bgr)
        preview_original = _encode_png_data_url(prep.cropped_bgr)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return ConvertResponse(
        svg=svg_str,
        width=prep.width,
        height=prep.height,
        path_count=path_count,
        colors=colors,
        engine=engine,
        preview_cleaned_data_url=preview_cleaned,
        preview_original_data_url=preview_original,
        used_corners=prep.used_corners,
        processing_ms=elapsed_ms,
    )


@app.get("/api/notes", response_model=list[NoteSummary])
async def api_list_notes() -> list[NoteSummary]:
    return storage.list_notes()


@app.post("/api/notes", response_model=NoteDetail, status_code=201)
async def api_create_note(payload: NoteCreate) -> NoteDetail:
    return storage.create_note(payload)


@app.get("/api/notes/{note_id}", response_model=NoteDetail)
async def api_get_note(note_id: str) -> NoteDetail:
    try:
        return storage.get_note(note_id)
    except storage.InvalidNoteIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except storage.NoteNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ノートが見つかりません。") from exc


@app.put("/api/notes/{note_id}", response_model=NoteDetail)
async def api_update_note(note_id: str, payload: NoteUpdate) -> NoteDetail:
    try:
        return storage.update_note(note_id, payload)
    except storage.InvalidNoteIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except storage.NoteNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ノートが見つかりません。") from exc


@app.delete("/api/notes/{note_id}")
async def api_delete_note(note_id: str) -> dict[str, str]:
    try:
        storage.delete_note(note_id)
        return {"status": "deleted"}
    except storage.InvalidNoteIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except storage.NoteNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ノートが見つかりません。") from exc


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="frontend")
