import hashlib
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from devquery_ai.config.logging import get_logger
from devquery_ai.exceptions import DocumentLoadError
from devquery_ai.ingestion.models import DocumentationSource

logger = get_logger(__name__)


class DocumentationLoader:
    def __init__(self, raw_directory: Path, timeout_seconds: int = 30) -> None:
        self.raw_directory = raw_directory
        self.timeout_seconds = timeout_seconds
        self.raw_directory.mkdir(parents=True, exist_ok=True)
        retry = Retry(
            total=5,
            connect=5,
            read=5,
            status=5,
            backoff_factor=1,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET", "HEAD"}),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        self.session = requests.Session()
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def load_source(self, source: DocumentationSource) -> list[tuple[str, str, str]]:
        documents: list[tuple[str, str, str]] = []

        for url_value in source.urls:
            url = str(url_value)
            try:
                response = self.session.get(url, timeout=self.timeout_seconds)
                response.raise_for_status()
                response.encoding = "utf-8"
                documents.append((url, response.text, "html"))
            except requests.RequestException as exc:
                logger.exception("Failed to fetch documentation URL %s", url)
                raise DocumentLoadError(f"Failed to fetch documentation URL: {url}") from exc

        for file_value in source.local_files:
            path = Path(file_value)
            if not path.is_absolute():
                path = Path.cwd() / path
            if not path.exists():
                raise DocumentLoadError(f"Documentation file not found: {path}")
            try:
                content = path.read_text(encoding="utf-8")
            except OSError as exc:
                logger.exception("Failed to read local documentation file %s", path)
                raise DocumentLoadError(f"Failed to read documentation file: {path}") from exc
            documents.append((path.as_uri(), content, path.suffix.lower()))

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

    def _configure_http_session(self, session: requests.Session) -> None:
        retry_strategy = Retry(
            total=5,
            status_forcelist={429, 500, 502, 503, 504},
            method_whitelist=["HEAD", "GET", "OPTIONS"],
            backoff_factor=1,
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
