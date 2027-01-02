from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DevQuery AI"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    llm_provider: str = "openrouter"
    llm_model: str = "openai/gpt-4o-mini"
    embedding_provider: str = "openrouter"
    embedding_model: str = "openai/text-embedding-3-small"
    embedding_dimensions: int = 1536

    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Backward-compatible name for existing local configurations.
    openai_api_key: str | None = None

    data_directory: Path = PROJECT_ROOT / "data"
    chroma_persist_directory: Path = PROJECT_ROOT / "data" / "chroma"

    rag_top_k: int = 5
    bm25_enabled: bool = True
    semantic_weight: float = 0.6
    bm25_weight: float = 0.4
    hybrid_candidate_multiplier: int = 4
    rerank_enabled: bool = True
    retrieval_distance_threshold: float = 0.65
    min_context_chars: int = 20
    rag_max_context_chars: int = 16000
    indexing_batch_size: int = 100
    embedding_retry_attempts: int = 5
    llm_timeout_seconds: float = 60.0

    langsmith_tracing: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = "devquery-ai"
    langsmith_endpoint: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
