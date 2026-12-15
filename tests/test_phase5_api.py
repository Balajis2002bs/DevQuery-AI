from fastapi.testclient import TestClient

from devquery_ai.api.app import app
from devquery_ai.api.taxonomy import get_sublibraries

client = TestClient(app)


def test_sources_include_sublibraries() -> None:
    response = client.get("/sources")
    assert response.status_code == 200

    payload = response.json()
    chromadb = next(item for item in payload if item["library"] == "ChromaDB")
    assert "Collection management" in chromadb["sub_libraries"]
    assert "Query and retrieval APIs" in chromadb["sub_libraries"]


def test_sklearn_taxonomy_is_registered() -> None:
    sublibraries = get_sublibraries("Scikit-learn")
    assert "sklearn.preprocessing" in sublibraries
    assert "sklearn.metrics.pairwise" in sublibraries


def test_pytorch_taxonomy_is_registered() -> None:
    sublibraries = get_sublibraries("PyTorch")
    assert "torch.nn" in sublibraries
    assert "torch.cuda" in sublibraries


def test_blank_question_returns_consistent_validation_error() -> None:
    response = client.post("/query", json={"question": "   "})
    assert response.status_code == 422
    payload = response.json()
    assert payload["error"] == "validation_error"
    assert "message" in payload


def test_unknown_library_ingest_returns_consistent_error() -> None:
    response = client.post("/ingest", json={"library": "NoSuchLibrary"})
    assert response.status_code == 404
    payload = response.json()
    assert payload["error"] == "validation_error"
    assert "message" in payload


def test_ingestion_status_shape() -> None:
    response = client.get("/ingestion/status")
    assert response.status_code == 200
    payload = response.json()
    assert "indexed_chunks" in payload
    assert "sources_configured" in payload


def test_query_uses_stubbed_chain(monkeypatch) -> None:
    from devquery_ai.api import routes

    class StubChunk:
        library = "ChromaDB"
        version = "1.5.9"
        section_title = "Configure Collections"
        source_url = "https://docs.trychroma.com/docs/collections/configure.md"
        content_type = "guide"
        chunk_id = "stub-chunk"
        distance = 0.1
        text = "Cosine can be selected with the hnsw space configuration."

    class StubResult:
        def __init__(self):
            self.answer = "Use `hnsw.space = cosine`."
            self.sources = [StubChunk.source_url]
            self.context = [StubChunk()]
            self.error_type = None

    class StubChain:
        def answer(self, question, **kwargs):
            assert kwargs["library"] == "ChromaDB"
            assert kwargs["submodule"] == "Cosine similarity"
            return StubResult()

    monkeypatch.setattr(routes, "_build_chain", lambda: StubChain())

    response = client.post("/query", json={
        "question": "How do I configure cosine similarity?",
        "library": "ChromaDB",
        "sub_library": "Cosine similarity",
        "top_k": 5,
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "Use `hnsw.space = cosine`."
    assert payload["citations"][0]["source_url"].startswith("https://docs.trychroma.com")
