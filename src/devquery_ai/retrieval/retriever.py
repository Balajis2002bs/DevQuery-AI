from devquery_ai.ingestion.indexer import ChromaIndexer
from devquery_ai.ingestion.models import DocumentChunk


class SemanticRetriever:
    """Retrieve documentation chunks with optional library/version filters."""

    def __init__(self, indexer: ChromaIndexer, top_k: int = 5) -> None:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero")
        self.indexer = indexer
        self.top_k = top_k

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        library: str | None = None,
        version: str | None = None,
    ) -> list[DocumentChunk]:
        if not query or not query.strip():
            return []
        return self.indexer.search(
            query=query.strip(),
            top_k=top_k or self.top_k,
            library=library,
            version=version,
        )

    invoke = retrieve


Retriever = SemanticRetriever
