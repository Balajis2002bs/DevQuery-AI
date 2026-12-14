import json
from pathlib import Path

from devquery_ai.config.logging import get_logger
from devquery_ai.exceptions import SourceRegistryError
from devquery_ai.ingestion.models import DocumentationSource

logger = get_logger(__name__)


def load_sources(config_path: Path) -> list[DocumentationSource]:
    if not config_path.exists():
        raise SourceRegistryError(f"Source registry not found: {config_path}")

    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.exception("Invalid JSON in source registry %s", config_path)
        raise SourceRegistryError(f"Invalid source registry JSON: {config_path}") from exc

    if not isinstance(data, list):
        raise SourceRegistryError("Source registry must contain a JSON list")

    sources = [DocumentationSource.model_validate(item) for item in data]
    logger.info("Loaded %d documentation sources from %s", len(sources), config_path)
    return sources


def find_source(
    sources: list[DocumentationSource],
    library: str,
) -> DocumentationSource:
    normalized = library.strip().lower()
    matches = [source for source in sources if source.library.lower() == normalized]
    if len(matches) != 1:
        raise SourceRegistryError(f"Expected one source for '{library}', found {len(matches)}")
    return matches[0]
