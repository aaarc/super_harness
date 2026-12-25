"""Validated settings for a single upstream model."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AnyHttpUrl,
    BeforeValidator,
    Field,
    PositiveInt,
    SecretStr,
    StringConstraints,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _check_path(value: object) -> object:
    # Path("") would silently grant the current directory.
    if isinstance(value, str) and not value.strip():
        raise ValueError("Allowed file paths cannot be blank")
    return value


class Settings(BaseSettings):
    """Load .env from the working directory, with process variables taking priority."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8-sig",
        extra="forbid",
        hide_input_in_errors=True,
    )

    # The context window is the limit configured on the running server.
    llm_base_url: AnyHttpUrl
    llm_model: NonBlank
    public_model_name: NonBlank = "super-harness"
    llm_context_window: PositiveInt
    llm_api_key: SecretStr | None = None
    llm_connect_timeout: float = Field(default=10, gt=0, allow_inf_nan=False)
    llm_read_timeout: float = Field(default=300, gt=0, allow_inf_nan=False)
    llm_max_retries: int = Field(default=2, ge=0)
    llm_retry_backoff: float = Field(default=1, ge=0, allow_inf_nan=False)

    harness_enabled: bool = True
    max_attempts: PositiveInt = 5
    emergency_extension: int = Field(default=2, ge=0)
    max_truncation_retries: int = Field(default=2, ge=0)
    context_reservation: float = Field(default=0.10, ge=0, le=0.30)
    uncertainty_passthrough_rate: float = Field(default=0.20, ge=0, le=1)
    compaction_enabled: bool = True

    web_search_enabled: bool = False
    python_execution_enabled: bool = False
    file_access_enabled: bool = False
    allowed_file_paths: list[Annotated[Path, BeforeValidator(_check_path)]] = Field(
        default_factory=list
    )

    host: NonBlank = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    harness_api_key: SecretStr | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    enable_tracing: bool = False

    @field_validator("llm_api_key", "harness_api_key", mode="before")
    @classmethod
    def _blank_key_is_unset(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value
