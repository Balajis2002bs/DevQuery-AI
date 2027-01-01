from devquery_ai.ingestion.models import DocumentChunk
from devquery_ai.retrieval.bm25 import BM25Retriever
from devquery_ai.retrieval.retriever import SemanticRetriever


def chunk(chunk_id: str, text: str, library: str = "Python") -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        library=library,
        version="3.13",
        source_url="https://docs.example.com",
        section_title="Guide",
        submodule="venv",
        content_type="documentation",
        source_hash="abc",
        distance=0.2,
    )


def test_bm25_retrieves_exact_lexical_match() -> None:
    retriever = BM25Retriever([
        chunk("one", "Create a virtual environment with python -m venv."),
        chunk("two", "Pandas groups tabular data with groupby."),
    ])

    results = retriever.retrieve("python -m venv", top_k=1)

    assert results
    assert results[0][0].chunk_id == "one"


def test_hybrid_retriever_fuses_semantic_and_bm25_results() -> None:
    semantic_only = chunk("semantic", "A completely different virtual environment explanation.")
    lexical = chunk("lexical", "Run python -m venv exact command.")

    class Indexer:
        def search(self, query, top_k, library, version, submodule=None):
            assert top_k == 8
            assert library == "Python"
            assert submodule == "venv"
            return [semantic_only]

        def get_chunks(self, library=None, version=None, submodule=None):
            return [semantic_only, lexical]

    retriever = SemanticRetriever(Indexer(), top_k=2, candidate_multiplier=4)
    results = retriever.retrieve("python -m venv", library="Python", submodule="venv")

    assert {item.chunk_id for item in results} == {"semantic", "lexical"}
    assert all(item.hybrid_score is not None for item in results)
    assert next(item for item in results if item.chunk_id == "lexical").bm25_score is not None


def test_hybrid_can_be_disabled() -> None:
    expected = chunk("one", "Semantic result")

    class Indexer:
        def search(self, query, top_k, library, version, submodule=None):
            return [expected]

        def get_chunks(self, library=None, version=None, submodule=None):
            raise AssertionError("BM25 corpus should not be loaded")

    retriever = SemanticRetriever(Indexer(), top_k=1, bm25_enabled=False)

    assert retriever.retrieve("query") == [expected]
