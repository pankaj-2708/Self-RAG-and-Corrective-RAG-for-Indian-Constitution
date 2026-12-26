"""Pydantic request and response schemas for thread endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, field_validator

from apps.api.config import config


class ThreadSummary(BaseModel):
    """Minimal thread metadata returned in lists and rename responses."""

    thread_id: str
    title: str


class ListThreadsResponse(BaseModel):
    """Paginated list of threads for the authenticated user."""

    threads: list[ThreadSummary]
    page: int
    has_more: bool


class ThreadMessage(BaseModel):
    """User or assistant message from a thread's conversation history."""

    id: str
    role: Literal["user", "assistant"]
    content: str


class ThreadDetailResponse(BaseModel):
    """Thread metadata and chronological user/assistant messages."""

    thread_id: str
    title: str
    messages: list[ThreadMessage]


class RenameThreadRequest(BaseModel):
    """Payload for renaming a thread."""

    title: str

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        """Trim title and enforce 1..max_title_length characters."""
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Title cannot be empty")
        max_len = config.threads.max_title_length
        if len(trimmed) > max_len:
            raise ValueError(f"Title must be at most {max_len} characters")
        return trimmed
