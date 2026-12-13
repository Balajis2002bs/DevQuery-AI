import hashlib
import math
from abc import ABC, abstractmethod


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
            raise ValueError("dimensions must be greater than zero")
        self.dimensions = dimensions
        self.model = "deterministic-hash"
        self.provider_name = "hash"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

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
    ) -> None:
        from langchain_openai import OpenAIEmbeddings

        self.model = model
        self.dimensions = dimensions or 0
        self.provider_name = "openrouter" if base_url else "openai"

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
        self._embeddings = OpenAIEmbeddings(**kwargs)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(vector) for vector in self._embeddings.embed_documents(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(self._embeddings.embed_query(text))


def create_embedding_provider(
    provider: str = "hash",
    model: str | None = None,
    api_key: str | None = None,
    dimensions: int = 384,
    base_url: str | None = None,
) -> EmbeddingProvider:
    provider_name = provider.strip().lower()
    if provider_name in {"hash", "local", "deterministic"}:
        return HashEmbeddingProvider(dimensions=dimensions)
    if provider_name in {"openai", "openrouter", "hosted"}:
        if not model:
            raise ValueError("An embedding model is required for hosted providers")
        if not api_key:
            raise ValueError("An API key is required for hosted embedding providers")
        return OpenAIEmbeddingProvider(
            model=model,
            api_key=api_key,
            dimensions=dimensions,
            base_url=base_url,
        )
    raise ValueError(f"Unsupported embedding provider: {provider}")
