import json
from pathlib import Path

from devquery_ai.ingestion.models import DocumentationSource


def load_sources(config_path: Path) -> list[DocumentationSource]:
    if not config_path.exists():
        raise FileNotFoundError(f"Source registry not found: {config_path}")

    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError("Source registry must contain a JSON list")

    return [DocumentationSource.model_validate(item) for item in data]


def find_source(
    sources: list[DocumentationSource],
    library: str,
) -> DocumentationSource:
    normalized = library.strip().lower()
    matches = [source for source in sources if source.library.lower() == normalized]
    if len(matches) != 1:
        raise ValueError(f"Expected one source for '{library}', found {len(matches)}")
    return matches[0]
