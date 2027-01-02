from devquery_ai.ingestion.models import DocumentChunk
from devquery_ai.observability import traceable_operation


class ChunkReranker:
    """Rank retrieved chunks by distance and remove low-confidence matches."""

    def __init__(self, distance_threshold: float = 0.65) -> None:
        if not 0 <= distance_threshold <= 2:
            raise ValueError("distance_threshold must be between 0 and 2")
        self.distance_threshold = distance_threshold

    def filter_relevant(self, chunks: list[DocumentChunk]) -> list[DocumentChunk]:
        # A cosine-distance cutoff is meaningful for pure vector results, but hybrid
        # results already have a reciprocal-rank score that may include a strong BM25
        # match. Do not discard those lexical matches using an unrelated distance.
        return [
            chunk
            for chunk in chunks
            if chunk.hybrid_score is not None
            or chunk.distance is None
            or chunk.distance <= self.distance_threshold
        ]

    @traceable_operation("rerank_chunks", run_type="retriever")
    def rerank(
        self,
        query: str,
        chunks: list[DocumentChunk],
        limit: int | None = None,
    ) -> list[DocumentChunk]:
        del query
        ranked = self.filter_relevant(chunks)
        if any(chunk.hybrid_score is not None for chunk in ranked):
            ranked.sort(key=lambda chunk: (chunk.hybrid_score or 0.0), reverse=True)
        else:
            ranked.sort(key=lambda chunk: chunk.distance if chunk.distance is not None else float("inf"))
        return ranked[:limit] if limit is not None else ranked

    __call__ = rerank


Reranker = ChunkReranker
