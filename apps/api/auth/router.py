"""Authentication routes for password and Google OIDC flows."""

from __future__ import annotations

from uuid import uuid4

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import RedirectResponse
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth.dependencies import get_current_user
from apps.api.auth.exceptions import (
    AccountExistsOAuthError,
    EmailAlreadyExistsError,
    InvalidCredentialsError,
    OAuthFailedError,
)
from apps.api.auth.oauth import get_google_client
from apps.api.auth.schemas import SigninRequest, SignupRequest, UserResponse
from apps.api.auth.security import (
    clear_session_cookie,
    create_access_token,
    hash_password,
    normalize_email,
    set_session_cookie,
    verify_password,
)
from apps.api.config import config
from apps.api.database.setup import get_session
from apps.api.database.tables import User

router = APIRouter(prefix="/auth", tags=["auth"])


def _issue_session_cookie(response: Response, user: User) -> None:
    token = create_access_token(user.user_id)
    set_session_cookie(response, token)


@router.post(
    "/signup-using-password",
    status_code=status.HTTP_201_CREATED,
    response_model=UserResponse,
)
async def signup_using_password(
    payload: SignupRequest,
    response: Response,
    session: AsyncSession = Depends(get_session),
) -> UserResponse:
    """Create a new user with email and password and set the sessionId cookie."""
    email = normalize_email(payload.email)
    existing = await session.execute(select(User).where(User.email == email))
    if existing.scalar_one_or_none() is not None:
        raise EmailAlreadyExistsError()

    user = User(
        user_id=str(uuid4()),
        user_name=email.split("@")[0],
        email=email,
        password_hash=hash_password(payload.password),
        google_sub=None,
    )
    session.add(user)
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        raise EmailAlreadyExistsError() from exc

    _issue_session_cookie(response, user)
    return UserResponse(id=user.user_id, email=user.email)


@router.post(
    "/signin-using-password",
    status_code=status.HTTP_200_OK,
    response_model=UserResponse,
)
async def signin_using_password(
    payload: SigninRequest,
    response: Response,
    session: AsyncSession = Depends(get_session),
) -> UserResponse:
    """Authenticate an existing email + password user and set the sessionId cookie."""
    email = normalize_email(payload.email)
    result = await session.execute(select(User).where(User.email == email))
    user = result.scalar_one_or_none()

    if (
        user is None
        or user.password_hash is None
        or not verify_password(payload.password, user.password_hash)
    ):
        raise InvalidCredentialsError()

    _issue_session_cookie(response, user)
    return UserResponse(id=user.user_id, email=user.email)


@router.get("/google/login")
async def google_login(request: Request) -> Response:
    """Redirect the user to Google's OpenID Connect authorization endpoint."""
    client = get_google_client()
    try:
        return await client.authorize_redirect(request, config.auth.google_redirect_uri)
    except Exception as exc:
        raise OAuthFailedError() from exc


@router.get("/google")
async def google_callback(
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Handle Google OIDC callback, sign in or register user, and set sessionId."""
    client = get_google_client()
    try:
        token = await client.authorize_access_token(request)
        userinfo = token.get("userinfo")
        if not userinfo:
            userinfo = await client.userinfo(token=token)
    except Exception as exc:
        raise OAuthFailedError() from exc

    sub = userinfo.get("sub") if isinstance(userinfo, dict) else None
    raw_email = userinfo.get("email") if isinstance(userinfo, dict) else None
    email_verified = (
        userinfo.get("email_verified") if isinstance(userinfo, dict) else None
    )

    if not sub or not raw_email or email_verified is not True:
        raise OAuthFailedError()

    email = normalize_email(raw_email)

    sub_result = await session.execute(select(User).where(User.google_sub == sub))
    user = sub_result.scalar_one_or_none()

    if user is None:
        email_result = await session.execute(select(User).where(User.email == email))
        if email_result.scalar_one_or_none() is not None:
            # Do not auto-link an existing email/password account to prevent pre-hijacking.
            raise AccountExistsOAuthError()

        name = userinfo.get("name") if isinstance(userinfo, dict) else None
        user = User(
            user_id=str(uuid4()),
            user_name=name or email.split("@")[0],
            email=email,
            password_hash=None,
            google_sub=sub,
        )
        session.add(user)
        try:
            await session.commit()
        except IntegrityError as exc:
            await session.rollback()
            raise OAuthFailedError() from exc

    redirect = RedirectResponse(url="/new", status_code=status.HTTP_303_SEE_OTHER)
    _issue_session_cookie(redirect, user)
    return redirect


@router.get(
    "/me",
    status_code=status.HTTP_200_OK,
    response_model=UserResponse,
)
async def auth_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return the authenticated user's id and email."""
    return UserResponse(id=current_user.user_id, email=current_user.email)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout() -> Response:
    """Clear the sessionId cookie."""
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    clear_session_cookie(response)
    return response
