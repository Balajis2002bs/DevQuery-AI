import hashlib
import math
import time
from abc import ABC, abstractmethod

from devquery_ai.config.logging import get_logger
from devquery_ai.exceptions import ConfigurationError, EmbeddingError

logger = get_logger(__name__)


class EmbeddingProvider(ABC):
    """Interface for converting text into vectors."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError


class HashEmbeddingProvider(EmbeddingProvider):
    """Offline deterministic embeddings for local development and tests."""

    def __init__(self, dimensions: int = 384) -> None:
        if dimensions < 1:
            raise ConfigurationError("Embedding dimensions must be greater than zero")
        self.dimensions = dimensions
        self.model = "deterministic-hash"
        self.provider_name = "hash"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = [self._embed(text) for text in texts]
        if len(vectors) != len(texts):
            raise EmbeddingError("Embedding provider returned an incomplete batch")
        if any(len(vector) != self.dimensions for vector in vectors):
            raise EmbeddingError("Embedding dimension mismatch")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vector = self._embed(text)
        if len(vector) != self.dimensions:
            raise EmbeddingError("Embedding dimension mismatch")
        return vector

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in text.lower().split():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
            for offset in range(0, len(digest), 4):
                value = int.from_bytes(digest[offset : offset + 4], "little", signed=False)
                index = value % self.dimensions
                sign = 1.0 if value & 1 else -1.0
                vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
        return vector


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Hosted embeddings backed by LangChain's OpenAI integration."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        dimensions: int | None = None,
        base_url: str | None = None,
        retry_attempts: int = 5,
    ) -> None:
        from langchain_openai import OpenAIEmbeddings

        self.model = model
        self.dimensions = dimensions or 0
        self.provider_name = "openrouter" if base_url else "openai"
        self.retry_attempts = max(1, retry_attempts)

        kwargs: dict[str, object] = {
            "model": model,
            "check_embedding_ctx_length": True,
        }
        if api_key:
            kwargs["api_key"] = api_key
        if dimensions:
            kwargs["dimensions"] = dimensions
        if base_url:
            kwargs["base_url"] = base_url
        try:
            self._embeddings = OpenAIEmbeddings(**kwargs)
            logger.info("Initialized hosted embedding provider model=%s", model)
        except Exception as exc:
            logger.exception("Failed to initialize hosted embedding provider")
            raise EmbeddingError("Could not initialize hosted embedding provider") from exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        last_error: Exception | None = None
        for attempt in range(self.retry_attempts):
            try:
                vectors = [list(vector) for vector in self._embeddings.embed_documents(texts)]
                if len(vectors) != len(texts):
                    raise EmbeddingError(
                        f"Embedding provider returned {len(vectors)} vectors for {len(texts)} texts"
                    )
                expected = self.dimensions or len(vectors[0])
                if any(len(vector) != expected for vector in vectors):
                    actual = sorted({len(vector) for vector in vectors})
                    raise EmbeddingError(
                        f"Embedding dimension mismatch: expected {expected}, got {actual}"
                    )
                return vectors
            except Exception as exc:
                last_error = exc
                if not self._is_transient_embedding_error(exc):
                    raise EmbeddingError("Hosted document embedding failed") from exc
                if attempt < self.retry_attempts - 1:
                    time.sleep(2 ** attempt)
        logger.exception("Failed to embed %d documents", len(texts))
        raise EmbeddingError("Hosted document embedding failed") from last_error

    def embed_query(self, text: str) -> list[float]:
        last_error: Exception | None = None
        for attempt in range(self.retry_attempts):
            try:
                vector = list(self._embeddings.embed_query(text))
                expected = self.dimensions
                if expected and len(vector) != expected:
                    raise EmbeddingError(
                        f"Embedding dimension mismatch: expected {expected}, got {len(vector)}"
                    )
                return vector
            except Exception as exc:
                last_error = exc
                if not self._is_transient_embedding_error(exc):
                    raise EmbeddingError("Hosted query embedding failed") from exc
                if attempt < self.retry_attempts - 1:
                    time.sleep(2 ** attempt)
        logger.exception("Failed to embed search query")
        raise EmbeddingError("Hosted query embedding failed") from last_error

    def _is_transient_embedding_error(self, exc: Exception) -> bool:
        if isinstance(exc, EmbeddingError):
            return False
        text = str(exc).lower()
        return any(marker in text for marker in (
            "429", "503", "502", "504", "timeout", "temporarily unavailable", "connection"
        ))


def create_embedding_provider(
    provider: str = "hash",
    model: str | None = None,
    api_key: str | None = None,
    dimensions: int = 384,
    base_url: str | None = None,
    retry_attempts: int = 5,
) -> EmbeddingProvider:
    provider_name = provider.strip().lower()
    if provider_name in {"hash", "local", "deterministic"}:
        logger.info("Creating local hash embedding provider dimensions=%d", dimensions)
        return HashEmbeddingProvider(dimensions=dimensions)
    if provider_name in {"openai", "openrouter", "hosted"}:
        if not model:
            raise ConfigurationError("An embedding model is required for hosted providers")
        if not api_key:
            raise ConfigurationError("An API key is required for hosted embedding providers")
        return OpenAIEmbeddingProvider(
            model=model,
            api_key=api_key,
            dimensions=dimensions,
            base_url=base_url,
            retry_attempts=retry_attempts,
        )
    raise ConfigurationError(f"Unsupported embedding provider: {provider}")
