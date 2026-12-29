import logging

import uvicorn
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.middleware.sessions import SessionMiddleware

from apps.api.auth import AuthError, auth_error_handler, auth_router
from apps.api.config import config
from apps.api.streaming import run_workflow
from apps.api.threads import threads_router

logger = logging.getLogger(__name__)


async def internal_server_error_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Log unhandled exceptions and return a consistent JSON 500 response."""
    logger.exception(
        "Unhandled error for %s %s", request.method, request.url.path, exc_info=exc
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"},
    )


app = FastAPI(root_path=config.server.root_path)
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


@app.get("/rag/stream")
async def rag_stream(thread_id: str, query: str):
    return StreamingResponse(
        run_workflow(thread_id, query),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    uvicorn.run(app, host=config.server.host, port=config.server.port)
