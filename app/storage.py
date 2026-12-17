"""File-based note storage for sharing and resuming notes between PC and iPad."""

from __future__ import annotations

import json
import re
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from app.schemas import NoteCreate, NoteDetail, NoteSummary, NoteUpdate

BASE_DIR = Path(__file__).resolve().parent.parent
NOTES_DIR = BASE_DIR / "data" / "notes"

_NOTE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


class NoteNotFoundError(FileNotFoundError):
    """Raised when a requested note does not exist."""


class InvalidNoteIdError(ValueError):
    """Raised when a note_id fails validation."""


def _ensure_notes_dir() -> Path:
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    return NOTES_DIR


def _validate_note_id(note_id: str) -> str:
    if not _NOTE_ID_RE.match(note_id):
        raise InvalidNoteIdError(f"Invalid note id: {note_id!r}")
    return note_id


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _count_svg_paths(svg: str) -> int:
    try:
        root = ET.fromstring(svg)
        return sum(1 for elem in root.iter() if elem.tag.split("}")[-1] == "path")
    except ET.ParseError:
        return len(re.findall(r"<path\b", svg))


def _meta_path(note_id: str) -> Path:
    return _ensure_notes_dir() / f"{note_id}.json"


def _svg_path(note_id: str) -> Path:
    return _ensure_notes_dir() / f"{note_id}.svg"


def list_notes() -> list[NoteSummary]:
    """Return all saved notes sorted by updated_at descending."""
    notes_dir = _ensure_notes_dir()
    items: list[NoteSummary] = []
    for meta_file in notes_dir.glob("*.json"):
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            items.append(NoteSummary(**data))
        except (OSError, ValueError, TypeError):
            continue
    items.sort(key=lambda item: item.updated_at, reverse=True)
    return items


def get_note(note_id: str) -> NoteDetail:
    """Load metadata and SVG contents for a saved note."""
    _validate_note_id(note_id)
    meta_file = _meta_path(note_id)
    svg_file = _svg_path(note_id)
    if not meta_file.exists() or not svg_file.exists():
        raise NoteNotFoundError(note_id)
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    svg_text = svg_file.read_text(encoding="utf-8")
    return NoteDetail(**meta, svg=svg_text)


def create_note(payload: NoteCreate) -> NoteDetail:
    """Create and persist a new note."""
    _ensure_notes_dir()
    note_id = uuid.uuid4().hex[:12]
    now = _now_iso()
    path_count = _count_svg_paths(payload.svg)
    meta = {
        "id": note_id,
        "title": payload.title.strip(),
        "width": payload.width,
        "height": payload.height,
        "path_count": path_count,
        "paper_style": payload.paper_style,
        "created_at": now,
        "updated_at": now,
    }
    _svg_path(note_id).write_text(payload.svg, encoding="utf-8")
    _meta_path(note_id).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return NoteDetail(**meta, svg=payload.svg)


def update_note(note_id: str, payload: NoteUpdate) -> NoteDetail:
    """Update an existing note's title, SVG, dimensions, or paper style."""
    existing = get_note(note_id)
    new_svg = payload.svg if payload.svg is not None else existing.svg
    new_title = payload.title.strip() if payload.title is not None else existing.title
    new_width = payload.width if payload.width is not None else existing.width
    new_height = payload.height if payload.height is not None else existing.height
    new_paper = payload.paper_style if payload.paper_style is not None else existing.paper_style
    new_path_count = _count_svg_paths(new_svg)

    meta = {
        "id": existing.id,
        "title": new_title,
        "width": new_width,
        "height": new_height,
        "path_count": new_path_count,
        "paper_style": new_paper,
        "created_at": existing.created_at,
        "updated_at": _now_iso(),
    }
    _svg_path(note_id).write_text(new_svg, encoding="utf-8")
    _meta_path(note_id).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return NoteDetail(**meta, svg=new_svg)


def delete_note(note_id: str) -> None:
    """Delete a saved note and its SVG file."""
    _validate_note_id(note_id)
    meta_file = _meta_path(note_id)
    svg_file = _svg_path(note_id)
    if not meta_file.exists() and not svg_file.exists():
        raise NoteNotFoundError(note_id)
    if meta_file.exists():
        meta_file.unlink()
    if svg_file.exists():
        svg_file.unlink()
