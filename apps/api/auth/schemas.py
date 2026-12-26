"""Pydantic request and response schemas for authentication endpoints."""

from __future__ import annotations

from pydantic import BaseModel, EmailStr, Field


class SignupRequest(BaseModel):
    """Payload for email + password registration."""

    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class SigninRequest(BaseModel):
    """Payload for email + password sign-in."""

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class UserResponse(BaseModel):
    """Public user identity returned by auth endpoints."""

    id: str
    email: str


class ErrorResponse(BaseModel):
    """Standard error payload returned by auth exception handlers."""

    detail: str
