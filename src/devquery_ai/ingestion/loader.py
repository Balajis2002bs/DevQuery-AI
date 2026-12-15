import hashlib
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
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
            seed_url = str(url_value)
            if source.recursive_crawl:
                crawled = self._crawl(seed_url, source.max_crawl_pages)
            else:
                crawled = self._fetch_page(seed_url)
            documents.extend(crawled)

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

    def _is_invalid_documentation(self, response: requests.Response) -> str | None:
        text = response.text.lower()
        markers = (
            "page not found", "404 not found", "the requested page could not be found",
            "redirecting", "you are being redirected", "access denied", "page unavailable",
        )
        if any(marker in text[:12000] for marker in markers):
            return "Redirect notice, unavailable page, or not found response"

        soup = BeautifulSoup(response.text, "html.parser")
        title = soup.title.get_text(" ", strip=True).lower() if soup.title else ""
        if title in {"404", "404 not found", "page not found", "not found"}:
            return "Page title indicates an invalid documentation page"
        if not soup.get_text(" ", strip=True):
            return "Page contains no readable documentation content"
        return None

    def _fetch_page(self, url: str) -> list[tuple[str, str, str]]:
        try:
            response = self.session.get(url, timeout=self.timeout_seconds)
            response.raise_for_status()
            response.encoding = "utf-8"
        except requests.RequestException as exc:
            logger.exception("Failed to fetch documentation URL %s", url)
            raise DocumentLoadError(f"Failed to fetch documentation URL: {url}") from exc

        invalid_reason = self._is_invalid_documentation(response)
        if invalid_reason:
            logger.warning("Skipping invalid documentation page %s: %s", response.url, invalid_reason)
            raise DocumentLoadError(f"Invalid documentation page: {response.url}: {invalid_reason}")
        history = getattr(response, "history", [])
        final_url = getattr(response, "url", url) or url
        if history:
            logger.info("Documentation URL redirected: %s -> %s", url, final_url)
        headers = getattr(response, "headers", {})
        content_type = headers.get("Content-Type", "")
        suffix = ".md" if final_url.lower().endswith(".md") or "text/markdown" in content_type else "html"
        return [(final_url, response.text, suffix)]

    def _crawl(self, seed_url: str, max_pages: int) -> list[tuple[str, str, str]]:
        queue = [seed_url]
        visited: set[str] = set()
        documents: list[tuple[str, str, str]] = []
        seed_host = urlparse(seed_url).netloc.lower()

        while queue and len(visited) < max_pages:
            url = queue.pop(0)
            normalized = url.split("#", 1)[0]
            if normalized in visited:
                continue
            visited.add(normalized)

            try:
                fetched = self._fetch_page(normalized)
            except DocumentLoadError as exc:
                logger.warning("Crawl skipped %s: %s", normalized, exc)
                continue

            for final_url, html, suffix in fetched:
                documents.append((final_url, html, suffix))
                soup = BeautifulSoup(html, "html.parser")
                for anchor in soup.select("a[href]"):
                    candidate = urljoin(final_url, anchor.get("href", "")).split("#", 1)[0]
                    parsed = urlparse(candidate)
                    if parsed.scheme not in {"http", "https"}:
                        continue
                    if parsed.netloc.lower() != seed_host:
                        continue
                    if candidate in visited or candidate in queue:
                        continue
                    queue.append(candidate)

        logger.info("Crawled %d pages for %s", len(documents), seed_url)
        return documents
