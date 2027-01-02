import os

from devquery_ai.config.settings import Settings
from devquery_ai.observability import configure_langsmith, traceable_operation


def test_langsmith_configuration_sets_environment(monkeypatch) -> None:
    for name in (
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGCHAIN_PROJECT",
        "LANGSMITH_ENDPOINT",
        "LANGCHAIN_ENDPOINT",
    ):
        monkeypatch.setenv(name, "")

    settings = Settings(
        _env_file=None,
        langsmith_tracing=True,
        langsmith_api_key="test-key",
        langsmith_project="test-project",
        langsmith_endpoint="https://example.langsmith.test",
    )

    assert configure_langsmith(settings) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "test-key"
    assert os.environ["LANGSMITH_PROJECT"] == "test-project"


def test_langsmith_configuration_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")

    assert configure_langsmith(Settings(_env_file=None, langsmith_tracing=False)) is False
    assert "LANGSMITH_TRACING" not in os.environ
    assert "LANGCHAIN_TRACING_V2" not in os.environ


def test_traceable_operation_preserves_plain_function() -> None:
    @traceable_operation("test_operation")
    def operation(value: int) -> int:
        return value + 1

    assert operation(2) == 3
