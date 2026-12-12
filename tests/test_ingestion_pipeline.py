from devquery_ai.ingestion.models import DocumentationSource
from devquery_ai.ingestion.pipeline import DocumentationIngestionPipeline


def test_pipeline_ingests_local_markdown(tmp_path) -> None:
    docs_directory = tmp_path / "docs"
    docs_directory.mkdir()
    markdown_file = docs_directory / "example.md"
    markdown_file.write_text("# Setup\n\nInstall the library.", encoding="utf-8")

    source = DocumentationSource(
        library="Example",
        version="1.0",
        local_files=[str(markdown_file)],
    )
    pipeline = DocumentationIngestionPipeline(
        raw_directory=tmp_path / "raw",
        processed_directory=tmp_path / "processed",
    )

    chunks = pipeline.ingest_source(source)

    assert chunks
    assert chunks[0].text
    assert chunks[0].source_url.startswith("file:")
    assert (tmp_path / "processed" / "example-1.0-chunks.jsonl").exists()
