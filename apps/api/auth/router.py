"""Authentication routes for password and Google OIDC flows."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import RedirectResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.auth.dependencies import get_current_user
from apps.api.auth.exceptions import (
    AccountExistsOAuthError,
    EmailAlreadyExistsError,
    InvalidCredentialsError,
    OAuthFailedError,
    UnauthorizedError,
)
from apps.api.auth.oauth import get_google_client
from apps.api.auth.schemas import (
    ErrorResponse,
    SigninRequest,
    SignupRequest,
    UserResponse,
)
from apps.api.auth.security import (
    clear_refresh_cookie,
    clear_session_cookie,
    create_access_token,
    format_refresh_token,
    generate_refresh_secret,
    hash_password,
    hash_refresh_secret,
    normalize_email,
    parse_refresh_token,
    set_refresh_cookie,
    set_session_cookie,
    verify_password,
    verify_token_hash,
)
from apps.api.config import config
from apps.api.database.setup import get_session
from apps.api.database.tables import Session as UserSession
from apps.api.database.tables import User
from apps.api.logging import get_logger
from apps.api.telemetry import set_span_attributes, traced

logger = get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])


@traced("auth.create_session")
async def _create_session_and_set_cookies(
    session: AsyncSession,
    response: Response,
    user: User,
) -> None:
    """Lock user row, enforce max active sessions (LRU eviction), and issue cookies."""
    now = datetime.now(UTC)

    # Lock the user row so concurrent logins cannot exceed max_sessions.
    await session.execute(
        select(User).where(User.user_id == user.user_id).with_for_update()
    )

    active_result = await session.execute(
        select(UserSession)
        .where(
            UserSession.user_id == user.user_id,
            UserSession.revoked_at.is_(None),
            UserSession.expires_at > now,
        )
        .order_by(
            func.coalesce(UserSession.rotated_at, UserSession.created_at).asc(),
            UserSession.created_at.asc(),
        )
    )
    active_sessions = list(active_result.scalars().all())

    max_sessions = config.auth.max_sessions
    evicted = 0
    if len(active_sessions) >= max_sessions:
        to_revoke = len(active_sessions) - max_sessions + 1
        for old_session in active_sessions[:to_revoke]:
            old_session.revoked_at = now
        evicted = to_revoke
    set_span_attributes(**{"app.user_id": user.user_id, "auth.sessions_evicted": evicted})

    sid = uuid4()
    secret = generate_refresh_secret()
    new_session = UserSession(
        id=sid,
        user_id=user.user_id,
        token_hash=hash_refresh_secret(secret),
        prev_hash=None,
        rotated_at=None,
        created_at=now,
        expires_at=now + timedelta(seconds=config.auth.refresh_ttl_seconds),
        revoked_at=None,
    )
    session.add(new_session)
    await session.commit()

    access_token = create_access_token(user.user_id, sid)
    refresh_token = format_refresh_token(sid, secret)
    set_session_cookie(response, access_token)
    set_refresh_cookie(
        response,
        refresh_token,
        max_age=config.auth.refresh_ttl_seconds,
    )


@router.post(
    "/signup-using-password",
    status_code=status.HTTP_201_CREATED,
    response_model=UserResponse,
    responses={
        status.HTTP_409_CONFLICT: {
            "model": ErrorResponse,
            "description": "Email is already registered.",
            "content": {
                "application/json": {
                    "example": {"detail": EmailAlreadyExistsError.detail}
                }
            },
        },
    },
)
async def signup_using_password(
    payload: SignupRequest,
    response: Response,
    session: AsyncSession = Depends(get_session),
) -> UserResponse:
    """Create a new user with email and password and issue session cookies."""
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

    await _create_session_and_set_cookies(session, response, user)
    logger.info("user_signed_up", user_id=user.user_id)
    return UserResponse(id=user.user_id, email=user.email)


@router.post(
    "/signin-using-password",
    status_code=status.HTTP_200_OK,
    response_model=UserResponse,
    responses={
        status.HTTP_401_UNAUTHORIZED: {
            "model": ErrorResponse,
            "description": "Unknown email, wrong password, or Google-only account.",
            "content": {
                "application/json": {
                    "example": {"detail": InvalidCredentialsError.detail}
                }
            },
        },
    },
)
async def signin_using_password(
    payload: SigninRequest,
    response: Response,
    session: AsyncSession = Depends(get_session),
) -> UserResponse:
    """Authenticate an existing email + password user and issue session cookies."""
    email = normalize_email(payload.email)
    result = await session.execute(select(User).where(User.email == email))
    user = result.scalar_one_or_none()

    if (
        user is None
        or user.password_hash is None
        or not verify_password(payload.password, user.password_hash)
    ):
        raise InvalidCredentialsError()

    await _create_session_and_set_cookies(session, response, user)
    logger.info("user_signed_in", user_id=user.user_id)
    return UserResponse(id=user.user_id, email=user.email)


@router.get(
    "/google/login",
    status_code=status.HTTP_302_FOUND,
    response_class=RedirectResponse,
    responses={
        status.HTTP_302_FOUND: {
            "description": "Redirect to Google's OpenID Connect authorization endpoint.",
            "headers": {
                "Location": {
                    "description": "Google OIDC authorization URL.",
                    "schema": {"type": "string", "format": "uri"},
                }
            },
        },
        status.HTTP_303_SEE_OTHER: {
            "description": (
                "OAuth is not configured or redirecting to Google failed; "
                "redirects to `/signup?error=oauth_failed`."
            ),
            "headers": {
                "Location": {
                    "description": "`/signup?error=oauth_failed`",
                    "schema": {"type": "string"},
                }
            },
        },
    },
)
async def google_login(request: Request) -> Response:
    """Redirect the user to Google's OpenID Connect authorization endpoint."""
    client = get_google_client()
    try:
        return await client.authorize_redirect(request, config.auth.google_redirect_uri)
    except Exception as exc:
        logger.exception("google_oauth_redirect_failed")
        raise OAuthFailedError() from exc


@router.get(
    "/google",
    status_code=status.HTTP_303_SEE_OTHER,
    response_class=RedirectResponse,
    responses={
        status.HTTP_303_SEE_OTHER: {
            "description": (
                "Redirects to:\n"
                "- `/new` on success (sets `sessionId` and `refreshToken` cookies).\n"
                "- `/signup?error=account_exists` if the email belongs to an existing password account.\n"
                "- `/signup?error=oauth_failed` if OAuth fails, is misconfigured, or email is unverified."
            ),
            "headers": {
                "Location": {
                    "description": "Target frontend route (`/new`, `/signup?error=account_exists`, or `/signup?error=oauth_failed`).",
                    "schema": {"type": "string"},
                }
            },
        },
    },
)
async def google_callback(
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Handle Google OIDC callback, sign in or register user, and issue cookies."""
    client = get_google_client()
    try:
        token = await client.authorize_access_token(request)
        userinfo = token.get("userinfo")
        if not userinfo:
            userinfo = await client.userinfo(token=token)
    except Exception as exc:
        logger.exception("google_oauth_callback_failed")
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
    await _create_session_and_set_cookies(session, redirect, user)
    return redirect


@router.post(
    "/session/refresh",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        status.HTTP_204_NO_CONTENT: {
            "description": (
                "Session refreshed. Rotates `refreshToken` and sets both cookies, "
                "or sets only `sessionId` when within the grace period."
            ),
        },
        status.HTTP_401_UNAUTHORIZED: {
            "model": ErrorResponse,
            "description": "Missing, malformed, expired, revoked, or reused refresh token.",
            "content": {
                "application/json": {
                    "example": {"detail": UnauthorizedError.detail}
                }
            },
        },
    },
)
async def refresh_session(
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> Response:
    """Rotate refresh token or serve a new access JWT within the grace period."""
    raw_token = request.cookies.get(config.auth.refresh_cookie_name)
    if not raw_token:
        raise UnauthorizedError()

    sid, secret = parse_refresh_token(raw_token)
    presented_hash = hash_refresh_secret(secret)
    now = datetime.now(UTC)

    result = await session.execute(
        select(UserSession).where(UserSession.id == sid).with_for_update()
    )
    db_session = result.scalar_one_or_none()

    if (
        db_session is None
        or db_session.revoked_at is not None
        or db_session.expires_at <= now
    ):
        raise UnauthorizedError()

    if verify_token_hash(presented_hash, db_session.token_hash):
        new_secret = generate_refresh_secret()
        db_session.prev_hash = db_session.token_hash
        db_session.token_hash = hash_refresh_secret(new_secret)
        db_session.rotated_at = now
        await session.commit()

        response = Response(status_code=status.HTTP_204_NO_CONTENT)
        set_session_cookie(
            response, create_access_token(db_session.user_id, db_session.id)
        )
        remaining_seconds = max(0, int((db_session.expires_at - now).total_seconds()))
        set_refresh_cookie(
            response,
            format_refresh_token(db_session.id, new_secret),
            max_age=remaining_seconds,
        )
        return response

    within_grace = (
        db_session.prev_hash is not None
        and db_session.rotated_at is not None
        and verify_token_hash(presented_hash, db_session.prev_hash)
        and (now - db_session.rotated_at)
        <= timedelta(seconds=config.auth.refresh_grace_period_seconds)
    )
    if within_grace:
        response = Response(status_code=status.HTTP_204_NO_CONTENT)
        set_session_cookie(
            response, create_access_token(db_session.user_id, db_session.id)
        )
        return response

    # Reuse detected: revoke session and persist before returning 401.
    db_session.revoked_at = now
    await session.commit()
    logger.warning(
        "refresh_token_reuse_detected",
        user_id=db_session.user_id,
        session_id=str(db_session.id),
    )
    raise UnauthorizedError()


@router.get(
    "/me",
    status_code=status.HTTP_200_OK,
    response_model=UserResponse,
    responses={
        status.HTTP_401_UNAUTHORIZED: {
            "model": ErrorResponse,
            "description": "Missing, invalid, or expired `sessionId` cookie, or user not found.",
            "content": {
                "application/json": {
                    "example": {"detail": UnauthorizedError.detail}
                }
            },
        },
    },
)
async def auth_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return the authenticated user's id and email."""
    return UserResponse(id=current_user.user_id, email=current_user.email)


@router.post(
    "/session/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        status.HTTP_204_NO_CONTENT: {
            "description": (
                "Revokes the session matching `refreshToken` (if valid) and clears "
                "`sessionId` and `refreshToken` cookies. Always returns 204 even if "
                "the cookie is missing or invalid."
            ),
        },
    },
)
async def logout(
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> Response:
    """Revoke the session matching refreshToken and clear both auth cookies."""
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    raw_token = request.cookies.get(config.auth.refresh_cookie_name)

    if raw_token:
        try:
            sid, secret = parse_refresh_token(raw_token)
        except UnauthorizedError:
            pass
        else:
            result = await session.execute(
                select(UserSession).where(UserSession.id == sid).with_for_update()
            )
            db_session = result.scalar_one_or_none()
            if db_session is not None and verify_token_hash(
                hash_refresh_secret(secret), db_session.token_hash
            ):
                if db_session.revoked_at is None:
                    db_session.revoked_at = datetime.now(UTC)
                    await session.commit()
                    logger.info(
                        "user_logged_out",
                        user_id=db_session.user_id,
                        session_id=str(db_session.id),
                    )

    clear_session_cookie(response)
    clear_refresh_cookie(response)
    return response
