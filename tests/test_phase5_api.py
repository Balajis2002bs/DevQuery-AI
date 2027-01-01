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


def test_unrelated_questions_in_one_session_retrieve_from_current_question(monkeypatch) -> None:
    from types import SimpleNamespace

    from devquery_ai.api import routes

    class RecordingChain:
        def __init__(self):
            self.calls = []

        def answer(self, question, **kwargs):
            self.calls.append((question, kwargs))
            return SimpleNamespace(
                answer=f"Answer for: {question}",
                sources=[],
                context=[],
                error_type=None,
            )

    chain = RecordingChain()
    monkeypatch.setattr(routes, "_build_chain", lambda: chain)
    conversation_id = "unrelated-query-regression"

    client.post("/query", json={
        "question": "How do I create a DataFrame?",
        "library": "Pandas",
        "conversation_id": conversation_id,
    })
    response = client.post("/query", json={
        "question": "How do I handle missing values?",
        "library": "Pandas",
        "conversation_id": conversation_id,
    })

    assert response.status_code == 200
    assert len(chain.calls) == 2
    current_question, current_kwargs = chain.calls[1]
    assert current_question == "How do I handle missing values?"
    assert current_kwargs["retrieval_query"] == current_question
    assert current_kwargs["conversation_history"] == []
    assert "Answer for: How do I create a DataFrame?" not in current_kwargs["retrieval_query"]
    assert response.json()["answer"] != "Answer for: How do I create a DataFrame?"


def test_follow_up_uses_history_separately_from_retrieval_query(monkeypatch) -> None:
    from types import SimpleNamespace

    from devquery_ai.api import routes

    class RecordingChain:
        def __init__(self):
            self.calls = []

        def answer(self, question, **kwargs):
            self.calls.append((question, kwargs))
            return SimpleNamespace(
                answer="Use `fillna()` for this option.",
                sources=[],
                context=[],
                error_type=None,
            )

    chain = RecordingChain()
    monkeypatch.setattr(routes, "_build_chain", lambda: chain)
    first_question = "How does Pandas handle missing values?"
    first = client.post("/query", json={
        "question": first_question,
        "library": "Pandas",
        "conversation_id": "follow-up-regression",
    }).json()
    second_question = "What about the second approach?"
    second = client.post("/query", json={
        "question": second_question,
        "library": "Pandas",
        "conversation_id": first["conversation_id"],
    })

    assert second.status_code == 200
    current_question, current_kwargs = chain.calls[1]
    assert current_question == second_question
    assert current_kwargs["retrieval_query"] == f"{first_question}\nFollow-up: {second_question}"
    assert current_kwargs["conversation_history"][-1]["question"] == first_question
    assert current_kwargs["conversation_history"][-1]["answer"] == "Use `fillna()` for this option."
    assert "Use `fillna()` for this option." not in current_kwargs["retrieval_query"]


def test_switching_library_starts_an_isolated_conversation(monkeypatch) -> None:
    from types import SimpleNamespace

    from devquery_ai.api import routes

    class RecordingChain:
        def __init__(self):
            self.calls = []

        def answer(self, question, **kwargs):
            self.calls.append((question, kwargs))
            return SimpleNamespace(
                answer=f"Scoped answer for {kwargs['library']}",
                sources=[],
                context=[],
                error_type=None,
            )

    chain = RecordingChain()
    monkeypatch.setattr(routes, "_build_chain", lambda: chain)
    first = client.post("/query", json={
        "question": "Explain DataFrame indexing.",
        "library": "Pandas",
        "conversation_id": "library-switch-regression",
    }).json()
    second = client.post("/query", json={
        "question": "Explain array indexing.",
        "library": "NumPy",
        "conversation_id": first["conversation_id"],
    })

    assert second.status_code == 200
    payload = second.json()
    assert payload["conversation_id"] != first["conversation_id"]
    assert chain.calls[1][1]["conversation_history"] == []
    assert chain.calls[1][1]["library"] == "NumPy"
    assert chain.calls[1][1]["retrieval_query"] == "Explain array indexing."
