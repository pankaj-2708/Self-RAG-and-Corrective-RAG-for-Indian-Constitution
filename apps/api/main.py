import time
from contextlib import asynccontextmanager
from uuid import uuid4

import structlog
import uvicorn
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.sessions import SessionMiddleware

from apps.api.auth import AuthError, auth_error_handler, auth_router
from apps.api.config import config
from apps.api.database.setup import engine
from apps.api.logging import configure_logging, get_logger
from apps.api.metrics import setup_prometheus
from apps.api.stream import stream_router
from apps.api.telemetry import setup_telemetry, shutdown_telemetry
from apps.api.threads import threads_router

configure_logging(env=config.env.app_env)
logger = get_logger(__name__)


async def internal_server_error_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Log unhandled exceptions and return a consistent JSON 500 response."""
    logger.exception(
        "unhandled_exception",
        method=request.method,
        path=request.url.path,
        exc_info=exc,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"},
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage startup and graceful shutdown of telemetry exporters."""
    try:
        yield
    finally:
        shutdown_telemetry()


app = FastAPI(root_path=config.server.root_path, lifespan=lifespan)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    structlog.contextvars.clear_contextvars()
    request_id = request.headers.get("x-request-id") or str(uuid4())
    structlog.contextvars.bind_contextvars(
        request_id=request_id,
        method=request.method,
        path=request.url.path,
    )
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.exception("request_failed", duration_ms=duration_ms)
        raise
    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        "request_completed",
        status_code=response.status_code,
        duration_ms=duration_ms,
    )
    response.headers["X-Request-ID"] = request_id
    return response


app.add_exception_handler(AuthError, auth_error_handler)
app.add_exception_handler(Exception, internal_server_error_handler)
app.add_middleware(
    SessionMiddleware,
    secret_key=config.auth.session_secret,
    same_site="lax",
    https_only=config.auth.cookie_secure,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.cors.allow_origins,
    allow_methods=config.cors.allow_methods,
    allow_headers=config.cors.allow_headers,
)
app.include_router(auth_router)
app.include_router(threads_router)
app.include_router(stream_router)
setup_prometheus(app)
setup_telemetry(app, engine=engine)


if __name__ == "__main__":
    uvicorn.run(app, host=config.server.host, port=config.server.port)
