class DevQueryError(RuntimeError):
    """Base exception for all application-specific failures."""


class ConfigurationError(DevQueryError, ValueError):
    """Invalid or missing application configuration."""


class ProviderError(DevQueryError):
    """Failure from an embedding or language-model provider."""


class EmbeddingError(ProviderError):
    """Failure while creating or validating embeddings."""


class VectorStoreError(DevQueryError):
    """Failure while indexing or querying vector storage."""


class GenerationError(ProviderError):
    """Failure while generating a grounded response."""


class IngestionError(DevQueryError):
    """Failure while loading or processing documentation."""


class SourceRegistryError(IngestionError):
    """Invalid source registry configuration."""


class DocumentLoadError(IngestionError):
    """Failure to load a documentation source."""


class ChunkingError(IngestionError):
    """Failure while splitting documentation into chunks."""
