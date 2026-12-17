"""FastAPI endpoint tests for conversion, detect-page, sample-note, QR, and notes CRUD."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import storage
from app.main import app
from tests.test_preprocess import make_desk_bordered_bw_doc_png, make_synthetic_note_png


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(storage, "NOTES_DIR", tmp_path / "notes")
    return TestClient(app)


def test_index_and_health(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "FlashNotes" in res.text

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert "opencv_version" in body
    assert "vtracer_version" in body


def test_server_info_returns_qr_svg(client: TestClient) -> None:
    res = client.get("/api/server-info")
    assert res.status_code == 200
    data = res.json()
    assert data["lan_url"].startswith("http://")
    assert "<svg" in data["qr_svg"]
    assert "<path" in data["qr_svg"]


def test_detect_page_endpoint(client: TestClient) -> None:
    png_bytes = make_desk_bordered_bw_doc_png()
    res = client.post(
        "/api/detect-page",
        files={"file": ("exam.png", png_bytes, "image/png")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["detected"] is True
    assert len(data["corners"]) == 4


def test_convert_with_custom_corners(client: TestClient) -> None:
    png_bytes = make_desk_bordered_bw_doc_png()
    custom_corners = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
    res = client.post(
        "/api/convert",
        files={"file": ("exam.png", png_bytes, "image/png")},
        data={
            "engine": "vtracer",
            "corners": json.dumps(custom_corners),
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["used_corners"] == custom_corners
    assert payload["preview_original_data_url"].startswith("data:image/png;base64,")
    assert payload["path_count"] >= 2


@pytest.mark.parametrize("engine", ["vtracer", "centerline"])
def test_sample_note_converts_cleanly(client: TestClient, engine: str) -> None:
    sample_res = client.get("/api/sample-note")
    assert sample_res.status_code == 200
    assert sample_res.headers["content-type"].startswith("image/png")

    res = client.post(
        "/api/convert",
        files={"file": ("sample_note.png", sample_res.content, "image/png")},
        data={
            "quality_mode": "high",
            "engine": engine,
            "color_mode": "color",
            "remove_lines": "true",
            "sensitivity": "52",
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["engine"] == engine
    assert payload["path_count"] >= 6
    assert len(payload["colors"]) >= 3
    assert payload["svg"].startswith("<?xml")


@pytest.mark.parametrize("engine", ["vtracer", "centerline"])
def test_convert_endpoint(client: TestClient, engine: str) -> None:
    png_bytes = make_synthetic_note_png(800, 600)
    res = client.post(
        "/api/convert",
        files={"file": ("note.png", png_bytes, "image/png")},
        data={
            "quality_mode": "high",
            "engine": engine,
            "color_mode": "color",
            "remove_lines": "true",
            "auto_crop": "false",
            "sensitivity": "55",
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["engine"] == engine
    assert payload["width"] == 800
    assert payload["height"] == 600
    assert payload["path_count"] >= 3
    assert payload["svg"].startswith("<?xml")
    assert payload["preview_cleaned_data_url"].startswith("data:image/png;base64,")
    assert payload["preview_original_data_url"].startswith("data:image/png;base64,")


def test_notes_crud_lifecycle(client: TestClient) -> None:
    sample_svg = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600" viewBox="0 0 800 600">'
        '<g id="ink-layer"><path d="M10 10 L100 100" fill="none" stroke="#1a1a2e" stroke-width="3"/></g>'
        "</svg>"
    )

    created_res = client.post(
        "/api/notes",
        json={"title": "数学ノート1", "svg": sample_svg, "width": 800, "height": 600, "paper_style": "grid"},
    )
    assert created_res.status_code == 201
    note = created_res.json()
    note_id = note["id"]
    assert note["title"] == "数学ノート1"
    assert note["path_count"] == 1

    list_res = client.get("/api/notes")
    assert list_res.status_code == 200
    items = list_res.json()
    assert len(items) == 1
    assert items[0]["id"] == note_id

    get_res = client.get(f"/api/notes/{note_id}")
    assert get_res.status_code == 200
    assert get_res.json()["svg"] == sample_svg

    updated_svg = sample_svg.replace("</g>", '<path d="M20 20 L80 80" stroke="#dc2626" fill="none" stroke-width="4"/></g>')
    upd_res = client.put(
        f"/api/notes/{note_id}",
        json={"title": "数学ノート1(iPad追記)", "svg": updated_svg},
    )
    assert upd_res.status_code == 200
    assert upd_res.json()["title"] == "数学ノート1(iPad追記)"
    assert upd_res.json()["path_count"] == 2

    del_res = client.delete(f"/api/notes/{note_id}")
    assert del_res.status_code == 200
    assert client.get(f"/api/notes/{note_id}").status_code == 404
