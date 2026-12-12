import hashlib
from pathlib import Path

import requests

from devquery_ai.ingestion.models import DocumentationSource


class DocumentationLoader:
    def __init__(self, raw_directory: Path, timeout_seconds: int = 30) -> None:
        self.raw_directory = raw_directory
        self.timeout_seconds = timeout_seconds
        self.raw_directory.mkdir(parents=True, exist_ok=True)

    def load_source(self, source: DocumentationSource) -> list[tuple[str, str, str]]:
        documents: list[tuple[str, str, str]] = []

        for url_value in source.urls:
            url = str(url_value)
            response = requests.get(url, timeout=self.timeout_seconds)
            response.raise_for_status()
            response.encoding = "utf-8"
            documents.append((url, response.text, "html"))

        for file_value in source.local_files:
            path = Path(file_value)
            if not path.is_absolute():
                path = Path.cwd() / path
            if not path.exists():
                raise FileNotFoundError(f"Documentation file not found: {path}")
            documents.append((path.as_uri(), path.read_text(encoding="utf-8"), path.suffix.lower()))

        return documents

    def save_raw(self, source_url: str, content: str, suffix: str = ".html") -> tuple[Path, str]:
        source_hash = hashlib.sha256(source_url.encode("utf-8")).hexdigest()[:16]
        extension = suffix if suffix.startswith(".") else "." + suffix.lstrip(".")
        if extension not in {".html", ".htm", ".md", ".txt"}:
            extension = ".html"

        path = self.raw_directory / f"{source_hash}{extension}"
        path.write_text(content, encoding="utf-8")
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return path, content_hash
