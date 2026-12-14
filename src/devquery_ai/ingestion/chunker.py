import hashlib
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from devquery_ai.config.logging import get_logger
from devquery_ai.exceptions import ChunkingError
from devquery_ai.ingestion.models import DocumentationSource, DocumentChunk

logger = get_logger(__name__)


HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
CODE_FENCE_PATTERN = re.compile(r"```.*?```", re.DOTALL)


class DocumentationChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        if chunk_size < 1:
            raise ChunkingError("Chunk size must be greater than zero")
        if chunk_overlap < 0:
            raise ChunkingError("Chunk overlap cannot be negative")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def _mask_fenced_code_headings(self, markdown: str) -> str:
        chars = list(markdown)
        for match in CODE_FENCE_PATTERN.finditer(markdown):
            start, end = match.span()
            for position in range(start, end):
                if chars[position] not in "\r\n":
                    chars[position] = " "
        return "".join(chars)

    def _markdown_sections(self, markdown: str, fallback_title: str) -> list[tuple[str, str | None, str]]:
        masked = self._mask_fenced_code_headings(markdown)
        matches = list(HEADING_PATTERN.finditer(masked))
        if not matches:
            return [(fallback_title, None, markdown.strip())]

        sections: list[tuple[str, str | None, str]] = []
        stack: dict[int, str] = {}
        cursor = 0

        preamble = markdown[: matches[0].start()].strip()
        if preamble:
            sections.append((fallback_title, None, preamble))

        for index, match in enumerate(matches):
            level = len(match.group(1))
            title = match.group(2).strip()
            stack[level] = title
            for lower_level in [key for key in stack if key > level]:
                del stack[lower_level]

            parent = None
            for parent_level in sorted((key for key in stack if key < level), reverse=True):
                parent = stack[parent_level]
                break

            end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
            body = markdown[match.start() : end].strip()
            if level == 1:
                parent_section = None
            else:
                parent_section = parent or fallback_title
            sections.append((title, parent_section, body))
            cursor = end

        return sections

    def _split_large_section(self, text: str) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        protected = CODE_FENCE_PATTERN.findall(text)
        if protected:
            pieces: list[str] = []
            cursor = 0
            for match in CODE_FENCE_PATTERN.finditer(text):
                prose = text[cursor : match.start()].strip()
                code = match.group(0).strip()
                if prose and len(prose) + len(code) + 2 <= self.chunk_size:
                    pieces.append(f"{prose}\n\n{code}")
                else:
                    if prose:
                        pieces.extend(self._split_large_section(prose))
                    pieces.append(code)
                cursor = match.end()
            trailing = text[cursor:].strip()
            if trailing:
                pieces.extend(self._split_large_section(trailing))
            return pieces

        return self.splitter.split_text(text)

    def chunk(
        self,
        source: DocumentationSource,
        source_url: str,
        markdown: str,
        section_title: str,
        source_hash: str,
    ) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []

        try:
            sections = self._markdown_sections(markdown, section_title)
            for hierarchical_title, parent_section, section_text in sections:
                split_parts = self._split_large_section(section_text)
                for index, text in enumerate(split_parts, start=1):
                    cleaned = text.strip()
                    if not cleaned:
                        continue

                    identity = (
                        f"{source.library}|{source.version}|{source_url}|"
                        f"{hierarchical_title}|{source_hash}|{cleaned}"
                    )
                    chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
                    content_type = "code_example" if CODE_FENCE_PATTERN.search(cleaned) else source.content_type
                    chunks.append(
                        DocumentChunk(
                            chunk_id=chunk_id,
                            text=cleaned,
                            library=source.library,
                            version=source.version,
                            source_url=source_url,
                            section_title=hierarchical_title,
                            parent_section=parent_section,
                            content_type=content_type,
                            source_hash=source_hash,
                        )
                    )
        except Exception as exc:
            logger.exception("Failed to chunk documentation %s", source_url)
            raise ChunkingError(f"Failed to chunk documentation: {source_url}") from exc

        return chunks
