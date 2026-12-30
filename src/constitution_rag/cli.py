#

import os
import re
import warnings
import logging
import time

import asyncio
from constitution_rag.workflow import flush_langfuse, get_workflow
import argparse
import uuid
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.markdown import Markdown
from rich.live import Live
from rich.console import Group

console = Console()

RESPONSE_STREAM_NODES: dict[str, str | None] = {
    "direct_generation_node": None,
    "answer_from_context_node": "response",
    "revise_answer_node": "revised_response",
    "rewrite_answer_node": "rewritten_response",
}

_SIMPLE_JSON_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


def _extract_chunk_text(content) -> str:
    """Extract plain text from a streamed message chunk content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def _extract_partial_json_string(raw: str, field: str) -> str:
    """Incrementally decode a JSON string field value from a partial stream."""
    match = re.search(rf'"{re.escape(field)}"\s*:\s*"', raw)
    if not match:
        return ""

    out: list[str] = []
    i = match.end()
    length = len(raw)

    while i < length:
        ch = raw[i]
        if ch == '"':
            break
        if ch == "\\":
            if i + 1 >= length:
                break
            nxt = raw[i + 1]
            if nxt == "u":
                if i + 6 > length:
                    break
                hex_part = raw[i + 2 : i + 6]
                try:
                    out.append(chr(int(hex_part, 16)))
                except ValueError:
                    break
                i += 6
            elif nxt in _SIMPLE_JSON_ESCAPES:
                out.append(_SIMPLE_JSON_ESCAPES[nxt])
                i += 2
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(ch)
            i += 1

    return "".join(out)


async def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument(
        "--thread_id",
        required=False,
        help="Thread ID. If not provided, a random UUID will be generated.",
    )

    args = parser.parse_args()

    thread_id = str(args.thread_id) if args.thread_id else str(uuid.uuid4())

    console.print(
        Panel.fit(
            "[bold blue]Constitution RAG CLI (Async)[/bold blue]", border_style="blue"
        )
    )

    try:
        async with get_workflow() as (workflow, ck_ptr):
            while True:
                console.print(
                    Panel(
                        f"Thread ID: [cyan]{thread_id}[/cyan]",
                        expand=False,
                        border_style="dim",
                    )
                )
                human = Prompt.ask("[bold green]Human[/bold green]")
                if human.lower() == "exit":
                    console.print("[bold red]Exiting...[/bold red]")
                    break
                elif human.lower() == "/new":
                    thread_id = str(uuid.uuid4())
                    console.print(
                        Panel.fit(
                            f"[bold yellow]Started a new session with thread ID:[/bold yellow] [cyan]{thread_id}[/cyan]",
                            border_style="yellow",
                        )
                    )
                    continue

                existing = await ck_ptr.aget_tuple(
                    {"configurable": {"thread_id": thread_id}}
                )
                if existing:
                    # if conv already exists
                    initial_state = {
                        "user_query": human,
                        "k": 2,
                        "max_retriever_queries": 3,
                        "max_retry_for_groundness_checking": 1,
                        "max_retry_for_answer_relevant_checking": 1,
                        "verify_answer": True,
                    }
                else:
                    initial_state = {
                        "user_query": human,
                        "k": 2,
                        "max_retriever_queries": 3,
                        "max_retry_for_groundness_checking": 1,
                        "max_retry_for_answer_relevant_checking": 1,
                        "verify_answer": True,
                        "max_turns_before_summarisation": 2,
                        "messages_to_include": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                    }

                start_time = time.time()
                active_stream_node: str | None = None
                stream_buffer = ""
                progress = Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    console=console,
                    transient=True,
                )
                task = progress.add_task("[cyan]Running workflow...", total=None)

                with Live(
                    progress, console=console, transient=True, refresh_per_second=10
                ) as live:
                    async for mode, chunk in workflow.astream(
                        initial_state,
                        {
                            "configurable": {"thread_id": thread_id},
                            "metadata": {
                                "langfuse_session_id": thread_id,
                                "langfuse_tags": ["cli"],
                            },
                        },
                        stream_mode=["updates", "messages"],
                    ):
                        if mode == "updates":
                            if not chunk:
                                continue
                            for node_name, node_output in chunk.items():
                                progress.update(
                                    task, description=f"[cyan]Completed {node_name}..."
                                )
                                if (
                                    isinstance(node_output, dict)
                                    and node_output.get("generated_response")
                                ):
                                    live.update(
                                        Group(
                                            progress,
                                            Panel(
                                                Markdown(
                                                    node_output["generated_response"]
                                                ),
                                                title=f"[bold magenta]AI ({node_name})[/bold magenta]",
                                                border_style="magenta",
                                            ),
                                        )
                                    )
                                if node_name == active_stream_node:
                                    active_stream_node = None
                                    stream_buffer = ""
                        elif mode == "messages":
                            message_chunk, metadata = chunk
                            node_name = (metadata or {}).get("langgraph_node", "")
                            if node_name in RESPONSE_STREAM_NODES:
                                text = _extract_chunk_text(
                                    getattr(message_chunk, "content", "")
                                )
                                if not text:
                                    continue
                                if node_name != active_stream_node:
                                    active_stream_node = node_name
                                    stream_buffer = ""
                                stream_buffer += text
                                json_field = RESPONSE_STREAM_NODES[node_name]
                                display_text = (
                                    _extract_partial_json_string(
                                        stream_buffer, json_field
                                    )
                                    if json_field
                                    else stream_buffer
                                )
                                if display_text:
                                    progress.update(
                                        task,
                                        description=f"[cyan]Streaming {node_name}...",
                                    )
                                    live.update(
                                        Group(
                                            progress,
                                            Panel(
                                                Markdown(display_text),
                                                title=f"[bold magenta]AI ({node_name} - streaming...)[/bold magenta]",
                                                border_style="magenta",
                                            ),
                                        )
                                    )
                            elif node_name:
                                progress.update(
                                    task, description=f"[cyan]Streaming {node_name}..."
                                )

                response = await workflow.aget_state(
                    config={"configurable": {"thread_id": thread_id}}
                )
                elapsed_time = time.time() - start_time
                ai_response = response.values["generated_response"]
                in_tokens = response.values.get("input_tokens", 0)
                out_tokens = response.values.get("output_tokens", 0)

                console.print(
                    Panel(
                        Markdown(ai_response),
                        title="[bold magenta]AI[/bold magenta]",
                        subtitle=f"[dim]Time taken: {elapsed_time:.2f}s | Input Tokens: {in_tokens} | Output Tokens: {out_tokens}[/dim]",
                        border_style="magenta",
                    )
                )
    finally:
        flush_langfuse()


def run():
    asyncio.run(main())


if __name__ == "__main__":
    run()
