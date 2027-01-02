from __future__ import annotations

from devquery_ai.ingestion.models import DocumentChunk
from devquery_ai.observability import traceable_operation
from devquery_ai.retrieval.bm25 import BM25Retriever, tokenize


class SemanticRetriever:
    """Retrieve documentation chunks with optional library/version filters."""

    def __init__(
        self,
        indexer: object,
        top_k: int = 5,
        bm25_enabled: bool = True,
        semantic_weight: float = 0.6,
        bm25_weight: float = 0.4,
        candidate_multiplier: int = 4,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero")
        if semantic_weight < 0 or bm25_weight < 0:
            raise ValueError("Retrieval weights must be non-negative")
        if semantic_weight + bm25_weight <= 0:
            raise ValueError("At least one retrieval weight must be positive")
        if candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be greater than zero")
        self.indexer = indexer
        self.top_k = top_k
        self.bm25_enabled = bm25_enabled
        self.semantic_weight = semantic_weight
        self.bm25_weight = bm25_weight
        self.candidate_multiplier = candidate_multiplier

    @staticmethod
    def _select_relevant_diverse(
        chunks: list[DocumentChunk],
        limit: int,
    ) -> list[DocumentChunk]:
        """Remove repeated passages, then cover distinct sections before filling gaps."""
        unique: list[DocumentChunk] = []
        seen_texts: list[set[str]] = []
        for chunk in chunks:
            tokens = set(tokenize(chunk.text))
            normalized = " ".join(chunk.text.casefold().split())
            duplicate = False
            for existing, existing_tokens in zip(unique, seen_texts):
                if normalized == " ".join(existing.text.casefold().split()):
                    duplicate = True
                    break
                smaller_size = min(len(tokens), len(existing_tokens))
                if smaller_size >= 20 and len(tokens & existing_tokens) / smaller_size >= 0.92:
                    duplicate = True
                    break
            if not duplicate:
                unique.append(chunk)
                seen_texts.append(tokens)

        selected: list[DocumentChunk] = []
        deferred: list[DocumentChunk] = []
        seen_sections: set[tuple[str, str]] = set()
        for chunk in unique:
            section = (chunk.source_url, chunk.section_title.casefold())
            if section not in seen_sections:
                selected.append(chunk)
                seen_sections.add(section)
            else:
                deferred.append(chunk)
            if len(selected) >= limit:
                return selected[:limit]

        selected.extend(deferred[: max(0, limit - len(selected))])
        return selected

    @traceable_operation("semantic_retrieval", run_type="retriever")
    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        library: str | None = None,
        version: str | None = None,
        submodule: str | None = None,
    ) -> list[DocumentChunk]:
        if not query or not query.strip():
            return []
        limit = top_k or self.top_k
        corpus_getter = getattr(self.indexer, "get_chunks", None)
        use_hybrid = self.bm25_enabled and callable(corpus_getter)
        candidate_top_k = limit * self.candidate_multiplier if use_hybrid else limit
        search_kwargs = {
            "top_k": candidate_top_k,
            "library": library,
            "version": version,
        }
        if submodule:
            search_kwargs["submodule"] = submodule

        retrieval_query = query.strip()
        if submodule and submodule.casefold() not in retrieval_query.casefold():
            # UI focus areas are taxonomy labels; indexed submodule metadata is often
            # inferred API names, so treat this as a soft lexical/semantic hint.
            retrieval_query = f"{retrieval_query}\nDocumentation focus: {submodule}"

        semantic = self.indexer.search(query=retrieval_query, **search_kwargs)
        if not self.bm25_enabled or not use_hybrid:
            return self._select_relevant_diverse(semantic, limit)

        corpus = corpus_getter(library=library, version=version, submodule=submodule)
        bm25 = BM25Retriever(corpus).retrieve(
            retrieval_query,
            top_k=limit * self.candidate_multiplier,
        )

        ranked: dict[str, dict[str, object]] = {}
        rrf_k = 60
        for rank, chunk in enumerate(semantic, start=1):
            entry = ranked.setdefault(chunk.chunk_id, {"chunk": chunk, "score": 0.0, "bm25": None})
            entry["score"] = float(entry["score"]) + self.semantic_weight / (rrf_k + rank)

        for rank, (chunk, bm25_score) in enumerate(bm25, start=1):
            entry = ranked.setdefault(chunk.chunk_id, {"chunk": chunk, "score": 0.0, "bm25": bm25_score})
            entry["score"] = float(entry["score"])+ self.bm25_weight / (rrf_k + rank)
            entry["bm25"] = bm25_score

        fused = []
        for entry in ranked.values():
            chunk = entry["chunk"]
            if not isinstance(chunk, DocumentChunk):
                continue
            chunk.hybrid_score = float(entry["score"])
            bm25_score = entry["bm25"]
            chunk.bm25_score = float(bm25_score) if bm25_score is not None else None
            if chunk.distance is None:
                chunk.distance = 0.5
            fused.append(chunk)

        fused.sort(key=lambda chunk: (chunk.hybrid_score or 0.0), reverse=True)
        return self._select_relevant_diverse(fused, limit)

    invoke = retrieve


Retriever = SemanticRetriever
