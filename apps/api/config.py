"""Application configuration for the API service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

from dotenv import load_dotenv

REQUIRED_ENV_VARS: tuple[str, ...] = (
    "AWS_BEARER_TOKEN_BEDROCK",
    "TAVILY_API_KEY",
    "CHECKPOINTER_DB_URI",
    "BACKEND_DB_URI",
    "JWT_SECRET",
    "PASSWORD_PEPPER",
    "SESSION_SECRET",
)


@dataclass(frozen=True)
class ServerConfig:
    """HTTP server binding settings."""

    host: str = "0.0.0.0"
    port: int = 8000
    root_path: str = "/api"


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
    verify_answer: bool = False


@dataclass(frozen=True)
class StreamingConfig:
    """Truncation limits for SSE node summaries."""

    context_title_max_length: int = 80
    retrieved_preview_max_length: int = 120
    evidence_preview_max_length: int = 150
    explanation_preview_max_length: int = 150


@dataclass(frozen=True)
class ThreadsConfig:
    """Pagination and title length limits for user threads."""

    page_size: int = 10
    default_title_length: int = 60
    max_title_length: int = 100


@dataclass(frozen=True)
class UsageConfig:
    """Usage quota window, token limits, and new-thread title length."""

    window_hours: int = 5
    input_token_limit: int = 100_000
    output_token_limit: int = 20_000
    thread_title_length: int = 60


@dataclass(frozen=True)
class RunsConfig:
    """Concurrency, execution timeout, and stale-run reaper settings."""

    max_concurrent_runs: int = 3
    timeout_seconds: int = 300
    stale_timeout_seconds: int = 360


AppEnv = Literal["development", "test", "production"]


@dataclass(frozen=True)
class DatabaseConfig:
    """SQLAlchemy async engine and session settings."""

    echo: bool = False
    pool_pre_ping: bool = True
    pool_size: int = 10
    max_overflow: int = 20
    expire_on_commit: bool = False
    autoflush: bool = False


@dataclass(frozen=True)
class AuthConfig:
    """Authentication, JWT cookie, password hashing, and OIDC settings."""

    jwt_secret: str
    password_pepper: str
    session_secret: str
    cookie_name: str = "sessionId"
    access_ttl_seconds: int = 10 * 60
    refresh_ttl_seconds: int = 7 * 24 * 60 * 60
    refresh_cookie_name: str = "refreshToken"
    refresh_cookie_path: str = "/api/auth/session"
    max_sessions: int = 5
    refresh_grace_period_seconds: int = 10
    cookie_secure: bool = False
    cookie_samesite: Literal["lax", "strict", "none"] = "lax"
    cookie_path: str = "/"
    jwt_algorithm: str = "HS256"
    google_client_id: str | None = None
    google_client_secret: str | None = None
    google_redirect_uri: str = "http://localhost/api/auth/google"
    google_server_metadata_url: str = (
        "https://accounts.google.com/.well-known/openid-configuration"
    )


@dataclass(frozen=True)
class EnvConfig:
    """Environment variables required or optionally used by the API."""

    aws_bearer_token_bedrock: str
    tavily_api_key: str
    checkpointer_db_uri: str
    database_url: str
    app_env: AppEnv = "development"
    langsmith_tracing_v2: str | None = None
    langsmith_endpoint: str | None = None
    langsmith_api_key: str | None = None
    langsmith_project: str | None = None


@dataclass(frozen=True)
class TelemetryConfig:
    """OpenTelemetry tracing and OTLP gRPC exporter settings."""

    enabled: bool = False
    service_name: str = "constitution-rag-api"
    service_version: str = "0.1.0"
    otlp_endpoint: str = "http://localhost:4317"
    otlp_insecure: bool = True
    sample_rate: float = 1.0


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration container for the API."""

    env: EnvConfig
    auth: AuthConfig
    server: ServerConfig = field(default_factory=ServerConfig)
    cors: CorsConfig = field(default_factory=CorsConfig)
    pipeline_defaults: PipelineDefaultsConfig = field(
        default_factory=PipelineDefaultsConfig
    )
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    threads: ThreadsConfig = field(default_factory=ThreadsConfig)
    usage: UsageConfig = field(default_factory=UsageConfig)
    runs: RunsConfig = field(default_factory=RunsConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)


def _parse_app_env(value: str | None) -> AppEnv:
    """Parse and validate APP_ENV, defaulting to development."""
    if not value or not value.strip():
        return "development"
    normalized = value.strip().lower()
    if normalized not in {"development", "test", "production"}:
        raise ValueError(
            f"Invalid APP_ENV {value!r}; expected 'development', 'test', or 'production'"
        )
    return normalized  # type: ignore[return-value]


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
        app_env=_parse_app_env(os.getenv("APP_ENV")),
        langsmith_tracing_v2=os.getenv("LANGSMITH_TRACING_V2"),
        langsmith_endpoint=os.getenv("LANGSMITH_ENDPOINT"),
        langsmith_api_key=os.getenv("LANGSMITH_API_KEY"),
        langsmith_project=os.getenv("LANGSMITH_PROJECT"),
    )


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse a boolean environment variable."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    """Parse an integer environment variable."""
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _load_auth_config(app_env: AppEnv) -> AuthConfig:
    """Load auth configuration from environment variables."""
    return AuthConfig(
        jwt_secret=os.environ["JWT_SECRET"],
        password_pepper=os.environ["PASSWORD_PEPPER"],
        session_secret=os.environ["SESSION_SECRET"],
        access_ttl_seconds=_parse_int(
            os.getenv("AUTH_ACCESS_TTL_SECONDS"), default=10 * 60
        ),
        refresh_ttl_seconds=_parse_int(
            os.getenv("AUTH_REFRESH_TTL_SECONDS"), default=7 * 24 * 60 * 60
        ),
        max_sessions=_parse_int(os.getenv("AUTH_MAX_SESSIONS"), default=5),
        refresh_grace_period_seconds=_parse_int(
            os.getenv("AUTH_REFRESH_GRACE_PERIOD_SECONDS"), default=10
        ),
        cookie_secure=_parse_bool(
            os.getenv("AUTH_COOKIE_SECURE"), default=app_env == "production"
        ),
        google_client_id=os.getenv("GOOGLE_CLIENT_ID") or None,
        google_client_secret=os.getenv("GOOGLE_CLIENT_SECRET") or None,
        google_redirect_uri=os.getenv(
            "GOOGLE_REDIRECT_URI", "http://localhost/api/auth/google"
        ),
    )


def _load_database_config(app_env: AppEnv) -> DatabaseConfig:
    """Load database configuration from environment variables."""
    return DatabaseConfig(
        echo=_parse_bool(os.getenv("DB_ECHO"), default=app_env == "development"),
    )


def _load_cors_config() -> CorsConfig:
    """Load CORS configuration from environment variables."""
    raw_origins = os.getenv("CORS_ALLOW_ORIGINS")
    if raw_origins and raw_origins.strip():
        origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
        return CorsConfig(allow_origins=origins)
    return CorsConfig()


def _load_usage_config() -> UsageConfig:
    """Load usage quota configuration from environment variables."""
    return UsageConfig(
        window_hours=_parse_int(os.getenv("USAGE_WINDOW_HOURS"), default=5),
        input_token_limit=_parse_int(
            os.getenv("USAGE_INPUT_TOKEN_LIMIT"), default=100_000
        ),
        output_token_limit=_parse_int(
            os.getenv("USAGE_OUTPUT_TOKEN_LIMIT"), default=20_000
        ),
        thread_title_length=_parse_int(
            os.getenv("USAGE_THREAD_TITLE_LENGTH"), default=60
        ),
    )


def _parse_float(value: str | None, default: float) -> float:
    """Parse a float environment variable."""
    if value is None or not value.strip():
        return default
    return float(value.strip())


def _load_telemetry_config() -> TelemetryConfig:
    """Load OpenTelemetry configuration from environment variables."""
    sample_rate = _parse_float(os.getenv("OTEL_TRACES_SAMPLE_RATE"), default=1.0)
    if not 0.0 <= sample_rate <= 1.0:
        raise ValueError(
            f"Invalid OTEL_TRACES_SAMPLE_RATE {sample_rate!r}; expected 0.0..1.0"
        )
    return TelemetryConfig(
        enabled=_parse_bool(os.getenv("OTEL_ENABLED"), default=False),
        service_name=os.getenv("OTEL_SERVICE_NAME", "constitution-rag-api"),
        service_version=os.getenv("OTEL_SERVICE_VERSION", "0.1.0"),
        otlp_endpoint=os.getenv(
            "OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317"
        ),
        otlp_insecure=_parse_bool(
            os.getenv("OTEL_EXPORTER_OTLP_INSECURE"), default=True
        ),
        sample_rate=sample_rate,
    )


def _load_runs_config() -> RunsConfig:
    """Load run concurrency and timeout configuration from environment variables."""
    return RunsConfig(
        max_concurrent_runs=_parse_int(
            os.getenv("RUNS_MAX_CONCURRENT"), default=3
        ),
        timeout_seconds=_parse_int(
            os.getenv("RUNS_TIMEOUT_SECONDS"), default=300
        ),
        stale_timeout_seconds=_parse_int(
            os.getenv("RUNS_STALE_TIMEOUT_SECONDS"), default=360
        ),
    )


def load_config() -> AppConfig:
    """Load environment variables and return an AppConfig with defaults."""
    env = _load_env()
    return AppConfig(
        env=env,
        auth=_load_auth_config(env.app_env),
        cors=_load_cors_config(),
        database=_load_database_config(env.app_env),
        usage=_load_usage_config(),
        runs=_load_runs_config(),
        telemetry=_load_telemetry_config(),
    )


config: AppConfig = load_config()
