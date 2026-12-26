import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import messages_to_dict
from starlette.middleware.sessions import SessionMiddleware

from apps.api.auth import AuthError, auth_error_handler, auth_router
from apps.api.config import config
from apps.api.streaming import run_workflow
from apps.api.threads import threads_router
from constitution_rag.workflow import get_workflow

app = FastAPI(root_path=config.server.root_path)
app.add_exception_handler(AuthError, auth_error_handler)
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


@app.get("/all_chats")
async def get_all_chats():
    """
    Returns all chat threads with their chat_id and formatted messages.
    Only the latest checkpoint per thread_id is included.
    Threads are ordered by the most recent checkpoint (newest first), so a
    thread that was just appended to floats to the top of the list.
    """
    try:
        results = []

        async with get_workflow() as (workflow, ck_ptr):
            # Pick the latest checkpoint row per thread_id, then order those
            # by the same checkpoint_id descending. LangGraph's checkpoint_id
            # starts with a sortable timestamp prefix, so this gives us
            # most-recently-updated first.
            async with ck_ptr.conn.cursor() as cursor:
                await cursor.execute("""
                    SELECT thread_id, MAX(checkpoint_id) AS latest_checkpoint
                    FROM checkpoints
                    GROUP BY thread_id
                    ORDER BY latest_checkpoint DESC
                    """)
                rows = await cursor.fetchall()
                thread_ids = [row["thread_id"] for row in rows]

            for thread_id in thread_ids:
                state = await workflow.aget_state(
                    config={"configurable": {"thread_id": thread_id}}
                )
                raw_messages = state.values.get("messages", [])
                formatted_messages = [
                    {"role": msg["type"], "content": msg["data"].get("content", "")}
                    for msg in messages_to_dict(raw_messages)
                ]
                results.append({"chat_id": thread_id, "messages": formatted_messages})

        return {"status": "success", "response": results}
    except Exception as e:
        print(e)
        return {"status": "failed", "error": str(e)}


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
