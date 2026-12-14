import json
from pathlib import Path

from devquery_ai.ingestion.chunker import DocumentationChunker
from devquery_ai.ingestion.cleaner import clean_html
from devquery_ai.ingestion.loader import DocumentationLoader
from devquery_ai.ingestion.models import DocumentationSource, DocumentChunk


class DocumentationIngestionPipeline:
    def __init__(
        self,
        raw_directory: Path,
        processed_directory: Path,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ) -> None:
        self.raw_directory = raw_directory
        self.processed_directory = processed_directory
        self.loader = DocumentationLoader(raw_directory)
        self.chunker = DocumentationChunker(chunk_size, chunk_overlap)
        self.processed_directory.mkdir(parents=True, exist_ok=True)

    def ingest_source(self, source: DocumentationSource) -> list[DocumentChunk]:
        all_chunks: list[DocumentChunk] = []

        for source_url, content, suffix in self.loader.load_source(source):
            _, content_hash = self.loader.save_raw(source_url, content, suffix)

            if suffix.lower() in {".html", ".htm", "html", "htm"}:
                markdown, section_title = clean_html(content)
            else:
                markdown = content.strip()
                section_title = source.library

            chunks = self.chunker.chunk(
                source=source,
                source_url=source_url,
                markdown=markdown,
                section_title=section_title,
                source_hash=content_hash,
            )
            all_chunks.extend(chunks)

        if all_chunks:
            output_path = self.processed_directory / (
                f"{source.library.lower().replace(' ', '-')}-{source.version}-chunks.jsonl"
            )
            unique_chunks = {chunk.chunk_id: chunk for chunk in all_chunks}

            with output_path.open("w", encoding="utf-8") as file:
                for chunk in unique_chunks.values():
                    file.write(chunk.model_dump_json())
                    file.write("\n")

            manifest_path = self.processed_directory / "manifest.json"
            if manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    manifest = {}
            else:
                manifest = {}

            entries = manifest.get("sources")
            if not isinstance(entries, list):
                entries = []
            record = {
                "library": source.library,
                "version": source.version,
                "chunk_count": len(unique_chunks),
                "output_file": str(output_path),
                "raw_directory": str(self.raw_directory),
            }
            entries = [
                item for item in entries
                if not (item.get("library") == source.library and item.get("version") == source.version)
            ]
            entries.append(record)
            manifest = {"sources": entries}
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return all_chunks
