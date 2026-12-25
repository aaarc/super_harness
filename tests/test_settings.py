import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from super_harness.config import Settings
from super_harness.config.__main__ import main

EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"
REQUIRED_ENV = """\
LLM_BASE_URL=http://localhost:1234/v1
LLM_MODEL=test-model
LLM_CONTEXT_WINDOW=8192
"""


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.casefold() in Settings.model_fields:
            monkeypatch.delenv(name)
    Path(".env").write_text(REQUIRED_ENV, encoding="utf-8")


def test_minimal_dotenv_and_defaults() -> None:
    settings = Settings()

    assert str(settings.llm_base_url) == "http://localhost:1234/v1"
    assert settings.llm_model == "test-model"
    assert settings.public_model_name == "super-harness"
    assert settings.llm_connect_timeout == 10
    assert settings.llm_read_timeout == 300
    assert settings.llm_max_retries == 2
    assert settings.llm_retry_backoff == 1
    assert settings.max_truncation_retries == 2
    assert settings.llm_context_window == 8192
    assert settings.llm_api_key is None
    assert settings.harness_api_key is None
    assert settings.harness_enabled
    assert settings.max_attempts == 5
    assert settings.emergency_extension == 2
    assert settings.context_reservation == 0.10
    assert settings.uncertainty_passthrough_rate == 0.20
    assert settings.compaction_enabled
    assert not settings.web_search_enabled
    assert not settings.python_execution_enabled
    assert not settings.file_access_enabled
    assert not settings.allowed_file_paths
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000
    assert settings.log_level == "INFO"
    assert not settings.enable_tracing


def test_manual_model_settings_are_required() -> None:
    Path(".env").write_text("", encoding="utf-8")
    with pytest.raises(ValidationError) as exc:
        Settings()

    missing = {
        str(error["loc"][0]).casefold()
        for error in exc.value.errors()
        if error["type"] == "missing"
    }
    assert missing == {"llm_base_url", "llm_model", "llm_context_window"}


def test_environment_overrides_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_CONTEXT_WINDOW", "16384")
    monkeypatch.setenv("HARNESS_ENABLED", "false")
    monkeypatch.setenv("ALLOWED_FILE_PATHS", '["docs", "test files"]')

    settings = Settings()

    assert settings.llm_context_window == 16384
    assert not settings.harness_enabled
    assert settings.allowed_file_paths == [Path("docs"), Path("test files")]
    assert not settings.file_access_enabled


def test_example_provides_all_settings_and_uses_defaults() -> None:
    baseline = Settings()
    example = EXAMPLE.read_text(encoding="utf-8")
    names = {
        line.partition("=")[0].lower() for line in example.splitlines() if "=" in line
    }
    assert names == set(Settings.model_fields)
    Path(".env").write_text(example, encoding="utf-8")
    required = {"llm_base_url", "llm_model", "llm_context_window"}
    assert Settings().model_dump(exclude=required) == baseline.model_dump(
        exclude=required
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LLM_BASE_URL", "ftp://localhost"),
        ("LLM_MODEL", "   "),
        ("PUBLIC_MODEL_NAME", "  "),
        ("LLM_CONNECT_TIMEOUT", "0"),
        ("LLM_READ_TIMEOUT", "inf"),
        ("LLM_MAX_RETRIES", "-1"),
        ("LLM_RETRY_BACKOFF", "-1"),
        ("MAX_TRUNCATION_RETRIES", "-1"),
        ("LLM_CONTEXT_WINDOW", "0"),
        ("LLM_CONTEXT_WINDOW", "auto"),
        ("CONTEXT_RESERVATION", "-0.01"),
        ("CONTEXT_RESERVATION", "0.31"),
        ("UNCERTAINTY_PASSTHROUGH_RATE", "-0.01"),
        ("UNCERTAINTY_PASSTHROUGH_RATE", "1.01"),
        ("MAX_ATTEMPTS", "0"),
        ("EMERGENCY_EXTENSION", "-1"),
        ("LOG_LEVEL", "VERBOSE"),
        ("HARNESS_ENABLED", "maybe"),
        ("ALLOWED_FILE_PATHS", '["   "]'),
        ("HOST", "   "),
        ("PORT", "0"),
        ("PORT", "65536"),
    ],
)
def test_invalid_setting_is_identified(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError) as exc:
        Settings()

    assert any(str(e["loc"][0]).upper() == name for e in exc.value.errors())


@pytest.mark.parametrize(("reservation", "passthrough"), [(0.0, 0.0), (0.30, 1.0)])
def test_inclusive_limits(
    monkeypatch: pytest.MonkeyPatch, reservation: float, passthrough: float
) -> None:
    monkeypatch.setenv("CONTEXT_RESERVATION", str(reservation))
    monkeypatch.setenv("UNCERTAINTY_PASSTHROUGH_RATE", str(passthrough))
    monkeypatch.setenv("MAX_ATTEMPTS", "1")
    monkeypatch.setenv("EMERGENCY_EXTENSION", "0")

    settings = Settings()

    assert settings.context_reservation == reservation
    assert settings.uncertainty_passthrough_rate == passthrough
    assert settings.max_attempts == 1
    assert settings.emergency_extension == 0


def test_keys_are_independent_and_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "upstream-secret")
    monkeypatch.setenv("HARNESS_API_KEY", "proxy-secret")

    settings = Settings()

    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "upstream-secret"
    assert settings.harness_api_key is not None
    assert settings.harness_api_key.get_secret_value() == "proxy-secret"
    for output in (repr(settings), settings.model_dump_json()):
        assert "upstream-secret" not in output
        assert "proxy-secret" not in output


def test_check_command_succeeds_without_showing_credentials(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    assert Settings().log_level == "DEBUG"
    assert main() == 0
    assert capsys.readouterr().out.strip() == "Configuration valid."


@pytest.mark.parametrize(
    "field", ["LLM_CONTEXT_WINDOW", "ALLOWED_FILE_PATHS", "MISSPELLED_API_KEY"]
)
def test_check_command_reports_field_without_raw_input(
    field: str, capsys: pytest.CaptureFixture[str]
) -> None:
    Path(".env").write_text(
        REQUIRED_ENV + f"{field}=sensitive-value\n", encoding="utf-8"
    )
    assert main() == 1
    output = capsys.readouterr()
    assert field in output.err.upper()
    assert "sensitive-value" not in output.err
    assert not output.out
