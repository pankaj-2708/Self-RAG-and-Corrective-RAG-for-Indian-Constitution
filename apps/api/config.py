"""Application configuration for the API service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

REQUIRED_ENV_VARS: tuple[str, ...] = (
    "AWS_BEARER_TOKEN_BEDROCK",
    "TAVILY_API_KEY",
    "CHECKPOINTER_DB_URI",
    "BACKEND_DB_URI",
)


@dataclass(frozen=True)
class ServerConfig:
    """HTTP server binding settings."""

    host: str = "0.0.0.0"
    port: int = 8000


@dataclass(frozen=True)
class CorsConfig:
    """CORS middleware settings."""

    allow_origins: list[str] = field(default_factory=lambda: ["*"])
    allow_methods: list[str] = field(default_factory=lambda: ["*"])
    allow_headers: list[str] = field(default_factory=lambda: ["*"])


@dataclass(frozen=True)
class PipelineDefaultsConfig:
    """Default parameters passed to the LangGraph RAG workflow."""

    k: int = 2
    max_retriever_queries: int = 3
    max_retry_for_groundness_checking: int = 1
    max_retry_for_answer_relevant_checking: int = 1
    max_turns_before_summarisation: int = 2
    messages_to_include: int = 0


@dataclass(frozen=True)
class StreamingConfig:
    """Truncation limits for SSE node summaries."""

    context_title_max_length: int = 80
    retrieved_preview_max_length: int = 120
    evidence_preview_max_length: int = 150
    explanation_preview_max_length: int = 150


@dataclass(frozen=True)
class DatabaseConfig:
    """SQLAlchemy async engine and session settings."""

    echo: bool = True  # Set to False in production
    pool_pre_ping: bool = True
    pool_size: int = 10
    max_overflow: int = 20
    expire_on_commit: bool = False
    autoflush: bool = False


@dataclass(frozen=True)
class EnvConfig:
    """Environment variables required or optionally used by the API."""

    aws_bearer_token_bedrock: str
    tavily_api_key: str
    checkpointer_db_uri: str
    database_url: str
    langsmith_tracing_v2: str | None = None
    langsmith_endpoint: str | None = None
    langsmith_api_key: str | None = None
    langsmith_project: str | None = None


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration container for the API."""

    env: EnvConfig
    server: ServerConfig = field(default_factory=ServerConfig)
    cors: CorsConfig = field(default_factory=CorsConfig)
    pipeline_defaults: PipelineDefaultsConfig = field(
        default_factory=PipelineDefaultsConfig
    )
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)


def _load_env() -> EnvConfig:
    """Load environment variables from .env and validate required keys."""
    load_dotenv()

    missing = [var for var in REQUIRED_ENV_VARS if not os.getenv(var)]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variable(s): {', '.join(missing)}"
        )

    return EnvConfig(
        aws_bearer_token_bedrock=os.environ["AWS_BEARER_TOKEN_BEDROCK"],
        tavily_api_key=os.environ["TAVILY_API_KEY"],
        checkpointer_db_uri=os.environ["CHECKPOINTER_DB_URI"],
        database_url=os.environ["BACKEND_DB_URI"],
        langsmith_tracing_v2=os.getenv("LANGSMITH_TRACING_V2"),
        langsmith_endpoint=os.getenv("LANGSMITH_ENDPOINT"),
        langsmith_api_key=os.getenv("LANGSMITH_API_KEY"),
        langsmith_project=os.getenv("LANGSMITH_PROJECT"),
    )


def load_config() -> AppConfig:
    """Load environment variables and return an AppConfig with defaults."""
    return AppConfig(env=_load_env())


config: AppConfig = load_config()
