"""Pydantic schemas for FlashNotes API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    opencv_version: str
    vtracer_version: str


class ServerInfoResponse(BaseModel):
    lan_url: str
    ip: str
    port: int
    qr_svg: str


class DetectPageResponse(BaseModel):
    detected: bool
    corners: list[list[float]]
    width: int
    height: int


class ConvertResponse(BaseModel):
    svg: str
    width: int
    height: int
    path_count: int
    colors: list[str]
    engine: Literal["centerline", "vtracer"]
    preview_cleaned_data_url: str
    preview_original_data_url: str = ""
    used_corners: list[list[float]] = Field(default_factory=list)
    processing_ms: float


class NoteCreate(BaseModel):
    title: str = Field(default="無題のノート", min_length=1, max_length=120)
    svg: str = Field(..., min_length=10)
    width: int = Field(default=1200, ge=1, le=20000)
    height: int = Field(default=900, ge=1, le=20000)
    paper_style: str = Field(default="white", max_length=32)


class NoteUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    svg: str | None = Field(default=None, min_length=10)
    width: int | None = Field(default=None, ge=1, le=20000)
    height: int | None = Field(default=None, ge=1, le=20000)
    paper_style: str | None = Field(default=None, max_length=32)


class NoteSummary(BaseModel):
    id: str
    title: str
    width: int
    height: int
    path_count: int
    paper_style: str
    created_at: str
    updated_at: str


class NoteDetail(NoteSummary):
    svg: str
