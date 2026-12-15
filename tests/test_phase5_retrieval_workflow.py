import json
from pathlib import Path

from fastapi.testclient import TestClient

from devquery_ai.api.app import app
from devquery_ai.ingestion.models import DocumentationSource

client = TestClient(app)


def test_sources_endpoint_exposes_registered_hierarchy() -> None:
    response = client.get("/sources")
    assert response.status_code == 200
    payload = {item["library"]: item for item in response.json()}
    assert "ChromaDB" in payload
    assert "ChromaDB" in payload
    assert "Collection management" in payload["ChromaDB"]["sub_libraries"]
    assert "Distance metrics" in payload["ChromaDB"]["sub_libraries"]


def test_query_accepts_submodule_filter() -> None:
    response = client.post("/query", json={
        "question": "How do I configure cosine similarity?",
        "library": "ChromaDB",
        "sub_library": "Cosine similarity",
        "top_k": 3,
    })
    assert response.status_code in {200, 502, 503}
    if response.status_code == 200:
        payload = response.json()
        assert payload["library"] == "ChromaDB"
        assert payload["sub_library"] == "Cosine similarity"


def test_evaluation_dataset_is_loadable() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "retrieval_questions.json"
    questions = json.loads(path.read_text(encoding="utf-8"))
    assert len(questions) >= 10
    assert all(item["library"] and item["question"] for item in questions)


def test_documentation_source_supports_crawl_options() -> None:
    source = DocumentationSource.model_validate({
        "library": "Example",
        "version": "1.0",
        "urls": ["https://example.com/docs"],
        "recursive_crawl": True,
        "max_crawl_pages": 20,
    })
    assert source.recursive_crawl is True
    assert source.max_crawl_pages == 20
