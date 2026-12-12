from devquery_ai.ingestion.chunker import DocumentationChunker
from devquery_ai.ingestion.models import DocumentationSource


def test_chunker_creates_metadata_and_stable_unique_ids() -> None:
    source = DocumentationSource(library="Python", version="3.13", urls=[])
    chunker = DocumentationChunker(chunk_size=200, chunk_overlap=20)

    chunks = chunker.chunk(
        source=source,
        source_url="https://docs.python.org/3.13/",
        markdown="# Install\n\nUse pip or uv.",
        section_title="Install",
        source_hash="abc123",
    )

    assert len(chunks) == 1
    assert chunks[0].chunk_id
    assert chunks[0].library == "Python"
    assert chunks[0].version == "3.13"
    assert chunks[0].source_url == "https://docs.python.org/3.13/"
