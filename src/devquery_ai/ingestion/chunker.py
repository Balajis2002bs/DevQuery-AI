import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter

from devquery_ai.ingestion.models import DocumentationSource, DocumentChunk


class DocumentationChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n## ", "\n# ", "\n\n", "\n", " ", ""],
        )

    def chunk(
        self,
        source: DocumentationSource,
        source_url: str,
        markdown: str,
        section_title: str,
        source_hash: str,
    ) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []

        for index, text in enumerate(self.splitter.split_text(markdown), start=1):
            cleaned = text.strip()
            if not cleaned:
                continue

            identity = f"{source.library}|{source.version}|{source_url}|{index}|{source_hash}|{cleaned}"
            chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=cleaned,
                    library=source.library,
                    version=source.version,
                    source_url=source_url,
                    section_title=section_title,
                    content_type=source.content_type,
                    source_hash=source_hash,
                )
            )

        return chunks
