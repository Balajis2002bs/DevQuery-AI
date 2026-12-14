import pytest

from devquery_ai.ingestion.indexer import ChromaIndexer
from devquery_ai.ingestion.models import DocumentChunk
from devquery_ai.retrieval.embeddings import HashEmbeddingProvider, create_embedding_provider


def chunk(chunk_id: str, library: str, version: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        library=library,
        version=version,
        source_url="https://docs.example.com/guide",
        section_title="Guide",
        content_type="documentation",
        source_hash="abc",
    )


def test_chroma_index_persists_and_filters(tmp_path) -> None:
    provider = HashEmbeddingProvider(dimensions=384)
    indexer = ChromaIndexer(tmp_path / "chroma", provider)
    indexer.index_chunks([
        chunk("python-1", "Python", "3.13", "Create a virtual environment with venv."),
        chunk("pandas-1", "Pandas", "2.0", "Use groupby to aggregate dataframe rows."),
    ], recreate=True)

    restarted = ChromaIndexer(tmp_path / "chroma", provider)
    results = restarted.search("virtual environment", top_k=3, library="Python", version="3.13")

    assert results
    assert all(result.library == "Python" for result in results)
    assert all(result.version == "3.13" for result in results)


def test_search_empty_collection_returns_no_results(tmp_path) -> None:
    indexer = ChromaIndexer(tmp_path / "chroma", HashEmbeddingProvider())

    assert indexer.search("any query") == []


def test_chroma_reindex_removes_stale_chunks(tmp_path) -> None:
    provider = HashEmbeddingProvider()
    indexer = ChromaIndexer(tmp_path / "chroma", provider)
    indexer.index_chunks([chunk("old", "Python", "3.13", "Old documentation")], recreate=True)
    indexer.upsert_chunks([chunk("new", "Python", "3.13", "New documentation")])

    assert set(indexer.collection.get()["ids"]) == {"old", "new"}


def test_hosted_embedding_requires_model_and_api_key() -> None:
    with pytest.raises(ValueError, match="embedding model"):
        create_embedding_provider(provider="openrouter", api_key="test-key")

    with pytest.raises(ValueError, match="API key"):
        create_embedding_provider(provider="openrouter", model="openai/text-embedding-3-small")


def test_unsupported_embedding_provider() -> None:
    with pytest.raises(ValueError, match="Unsupported embedding provider"):
        create_embedding_provider(provider="unknown")


def test_embedding_metadata_mismatch_fails_fast(tmp_path) -> None:
    original = ChromaIndexer(tmp_path / "chroma", HashEmbeddingProvider(dimensions=384))
    original.index_chunks([chunk("one", "Python", "3.13", "Python docs")], recreate=True)

    mismatched = ChromaIndexer(tmp_path / "chroma", HashEmbeddingProvider(dimensions=256))
    with pytest.raises(ValueError, match="Embedding configuration mismatch"):
        mismatched.index_chunks([chunk("two", "Python", "3.13", "More docs")])


def test_sync_library_removes_stale_chunks_without_partial_upsert_deleting_data(tmp_path) -> None:
    provider = HashEmbeddingProvider()
    indexer = ChromaIndexer(tmp_path / "chroma", provider)
    indexer.index_chunks([chunk("old", "Python", "3.13", "Old documentation")], recreate=True)

    indexer.upsert_chunks([chunk("new", "Python", "3.13", "New documentation")])
    assert set(indexer.collection.get()["ids"]) == {"old", "new"}

    indexer.sync_library(
        [chunk("replacement", "Python", "3.13", "Replacement documentation")],
        "Python",
        "3.13",
    )
    assert indexer.collection.count() == 1
    assert indexer.collection.get()["ids"] == ["replacement"]


def test_batch_upsert_reuses_embeddings_for_unchanged_chunks(tmp_path) -> None:
    class CountingProvider(HashEmbeddingProvider):
        def __init__(self):
            super().__init__(384)
            self.document_calls = 0

        def embed_documents(self, texts):
            self.document_calls += 1
            return super().embed_documents(texts)

    provider = CountingProvider()
    indexer = ChromaIndexer(tmp_path / "chroma", provider, batch_size=2)
    original = chunk("one", "Python", "3.13", "One documentation chunk")
    second = chunk("two", "Python", "3.13", "Two documentation chunk")
    indexer.index_chunks([original, second], recreate=True)

    assert provider.document_calls == 1
    indexer.upsert_chunks([original])
    assert provider.document_calls == 1

    changed = chunk("three", "Python", "3.13", "Three documentation chunk")
    indexer.upsert_chunks([changed])
    assert provider.document_calls == 2


def test_partial_upsert_preserves_existing_chunks(tmp_path) -> None:
    provider = HashEmbeddingProvider()
    indexer = ChromaIndexer(tmp_path / "chroma", provider)
    indexer.index_chunks([chunk("old", "Python", "3.13", "Old documentation")], recreate=True)
    indexer.upsert_chunks([chunk("new", "Python", "3.13", "New documentation")])

    assert set(indexer.collection.get()["ids"]) == {"old", "new"}


def test_sync_pandas_preserves_python_and_fastapi(tmp_path) -> None:
    provider = HashEmbeddingProvider()
    indexer = ChromaIndexer(tmp_path / "chroma", provider)
    python = chunk("python", "Python", "3.13", "Python docs")
    fastapi = chunk("fastapi", "FastAPI", "0.115", "FastAPI docs")
    pandas_old = chunk("pandas-old", "Pandas", "2.3", "Old pandas docs")
    indexer.index_chunks([python, fastapi, pandas_old], recreate=True)

    pandas_new = chunk("pandas-new", "Pandas", "2.3", "New pandas docs")
    indexer.sync_library([pandas_new], "Pandas", "2.3")

    ids = set(indexer.collection.get()["ids"])
    assert ids == {"python", "fastapi", "pandas-new"}
