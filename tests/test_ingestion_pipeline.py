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


def test_pipeline_manifest_preserves_previous_sources(tmp_path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    first = docs / "first.md"
    second = docs / "second.md"
    first.write_text("# Python\n\nPython documentation.", encoding="utf-8")
    second.write_text("# Pandas\n\nPandas documentation.", encoding="utf-8")

    pipeline = DocumentationIngestionPipeline(tmp_path / "raw", tmp_path / "processed")
    pipeline.ingest_source(DocumentationSource(library="Python", version="3.13", local_files=[str(first)]))
    pipeline.ingest_source(DocumentationSource(library="Pandas", version="2.3", local_files=[str(second)]))

    import json
    manifest = json.loads((tmp_path / "processed" / "manifest.json").read_text(encoding="utf-8"))
    names = {(item["library"], item["version"]) for item in manifest["sources"]}
    assert names == {("Python", "3.13"), ("Pandas", "2.3")}
