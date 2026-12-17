"""FastAPI entrypoint for FlashNotes."""

from __future__ import annotations

import base64
import socket
import time
from pathlib import Path
from typing import Literal

import cv2
import segno
import vtracer
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import storage
from app.pipeline.preprocess import PreprocessOptions, preprocess_image
from app.pipeline.vectorize_stroke import vectorize_centerline
from app.pipeline.vectorize_vtracer import vectorize_vtracer
from app.schemas import (
    ConvertResponse,
    HealthResponse,
    NoteCreate,
    NoteDetail,
    NoteSummary,
    NoteUpdate,
    ServerInfoResponse,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="FlashNotes", version="0.1.0")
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
    qr_svg = qr.svg_inline(scale=5, border=2, dark="#1a1a2e")
    return ServerInfoResponse(
        lan_url=lan_url,
        ip=ip,
        port=port,
        qr_svg=qr_svg,
    )


@app.post("/api/convert", response_model=ConvertResponse)
async def convert_note(
    file: UploadFile = File(...),
    engine: Literal["centerline", "vtracer"] = Form("centerline"),
    color_mode: Literal["color", "monochrome"] = Form("color"),
    mono_color: str = Form("#1a1a2e"),
    max_colors: int = Form(5),
    sensitivity: int = Form(50),
    shadow_strength: int = Form(65),
    remove_lines: bool = Form(False),
    auto_crop: bool = Form(False),
    min_speckle: int = Form(6),
    thickness_adjust: int = Form(0),
    smoothing: float = Form(1.6),
    stroke_scale: float = Form(1.0),
    max_dimension: int = Form(1600),
) -> ConvertResponse:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="画像ファイルが空です。")

    t0 = time.perf_counter()
    options = PreprocessOptions(
        color_mode=color_mode,
        mono_color=mono_color,
        max_colors=max(2, min(8, max_colors)),
        sensitivity=max(0, min(100, sensitivity)),
        shadow_strength=max(0, min(100, shadow_strength)),
        remove_lines=remove_lines,
        auto_crop=auto_crop,
        min_speckle=max(1, min(100, min_speckle)),
        thickness_adjust=max(-3, min(3, thickness_adjust)),
        max_dimension=max(400, min(2800, max_dimension)),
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

    ok, png_buf = cv2.imencode(".png", prep.cleaned_bgr)
    if not ok:
        raise HTTPException(status_code=500, detail="プレビュー画像の生成に失敗しました。")
    b64 = base64.b64encode(png_buf.tobytes()).decode("ascii")
    preview_url = f"data:image/png;base64,{b64}"
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return ConvertResponse(
        svg=svg_str,
        width=prep.width,
        height=prep.height,
        path_count=path_count,
        colors=colors,
        engine=engine,
        preview_cleaned_data_url=preview_url,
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
