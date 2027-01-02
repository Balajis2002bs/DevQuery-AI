import os
from collections.abc import Callable
from typing import Any, TypeVar

from devquery_ai.config.settings import Settings

F = TypeVar("F", bound=Callable[..., Any])


def configure_langsmith(settings: Settings) -> bool:
    """Configure LangSmith environment variables for LangChain and custom traces."""
    if not settings.langsmith_tracing:
        os.environ.pop("LANGSMITH_TRACING", None)
        os.environ.pop("LANGCHAIN_TRACING_V2", None)
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project

    if settings.langsmith_api_key:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
    if settings.langsmith_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
        os.environ["LANGCHAIN_ENDPOINT"] = settings.langsmith_endpoint
    return True


def traceable_operation(name: str, run_type: str = "chain") -> Callable[[F], F]:
    """Decorate an operation with LangSmith when its optional package is available."""
    try:
        from langsmith import traceable
    except ImportError:
        def identity(function: F) -> F:
            return function

        return identity

    return traceable(name=name, run_type=run_type)
