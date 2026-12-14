from devquery_ai.exceptions import ConfigurationError, GenerationError


def create_llm(
    provider: str = "openrouter",
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    temperature: float = 0.1,
    timeout_seconds: float = 60.0,
) -> object:
    provider_name = provider.strip().lower()
    if provider_name not in {"openai", "openrouter", "hosted"}:
        raise ConfigurationError(f"Unsupported LLM provider: {provider}")
    if not model:
        raise ConfigurationError("An LLM model is required for hosted providers")
    if not api_key:
        raise ConfigurationError("An API key is required for hosted LLM providers")

    try:
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, object] = {
            "model": model,
            "temperature": temperature,
            "api_key": api_key,
            "timeout": timeout_seconds,
        }
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOpenAI(**kwargs)
    except Exception as exc:
        raise GenerationError("Could not initialize hosted language model") from exc
