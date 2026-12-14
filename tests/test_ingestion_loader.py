from devquery_ai.ingestion.loader import DocumentationLoader
from devquery_ai.ingestion.models import DocumentationSource


class MockResponse:
    text = "# Python’s documentation ¶"
    encoding = ""

    def raise_for_status(self) -> None:
        return None


def test_loader_requests_utf8_decoding(monkeypatch, tmp_path) -> None:
    response = MockResponse()

    def mock_get(*args, **kwargs):
        return response

    monkeypatch.setattr("devquery_ai.ingestion.loader.requests.Session.get", mock_get)

    loader = DocumentationLoader(tmp_path)
    source = DocumentationSource(library="Python", version="3.13", urls=["https://example.com/docs"])

    documents = loader.load_source(source)

    assert response.encoding == "utf-8"
    assert documents[0][1] == "# Python’s documentation ¶"
