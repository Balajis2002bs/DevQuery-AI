from __future__ import annotations

import math
import re

from devquery_ai.ingestion.models import DocumentChunk


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*")


def tokenize(text: str) -> list[str]:
    """Tokenize documentation text for BM25 retrieval."""
    return [token.lower() for token in _TOKEN_PATTERN.findall(text)]


class BM25Retriever:
    """In-memory BM25 retriever over a filtered documentation chunk corpus."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        self.k1 = 1.5
        self.b = 0.75
        tokenized = [tokenize(chunk.text) for chunk in self.chunks]
        self._doc_lengths = [len(tokens) for tokens in tokenized]
        self.avg_doc_len = (
            sum(self._doc_lengths) / len(self._doc_lengths)
            if self._doc_lengths
            else 1.0
        )
        self._document_frequency: dict[str, int] = {}
        for tokens in tokenized:
            for token in set(tokens):
                self._document_frequency[token] = self._document_frequency.get(token, 0) + 1

    def _bm25_score(self, doc: DocumentChunk, query: str) -> float:
        doc_tokens = tokenize(doc.text)
        query_tokens = tokenize(query)

        score = 0.0
        for q_token in query_tokens:
            if q_token in doc_tokens:
                tf = doc_tokens.count(q_token)
                df = self._document_frequency.get(q_token, 0)
                idf = math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))
                score += (
                    idf
                    * tf
                    * (self.k1 + 1)
                    / (tf + self.k1 * (1 - self.b + self.b * len(doc_tokens) / self.avg_doc_len))
                )

        return score

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[DocumentChunk, float]]:
        if not query.strip() or not self.chunks:
            return []
        limit = min(max(1, top_k), len(self.chunks))
        scored_chunks = [(chunk, self._bm25_score(chunk, query)) for chunk in self.chunks]
        ranked = sorted(scored_chunks, key=lambda item: item[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked[:limit] if score > 0]
