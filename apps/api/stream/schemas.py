"""Pydantic request schema for the streaming endpoint."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, field_validator


class StreamRequest(BaseModel):
    """Payload for starting a streaming RAG workflow turn."""

    thread_id: UUID
    query: str
    verify_answer: bool = False

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """Trim query and ensure it is not empty."""
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Query cannot be empty")
        return trimmed
