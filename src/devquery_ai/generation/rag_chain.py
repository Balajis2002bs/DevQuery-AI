from dataclasses import dataclass

from devquery_ai.config.logging import get_logger
from devquery_ai.exceptions import GenerationError
from devquery_ai.generation.prompts import (
    FALLBACK_ANSWER,
    PROVIDER_ERROR_ANSWER,
    build_grounded_messages,
    validate_citations,
)
from devquery_ai.ingestion.models import DocumentChunk
from devquery_ai.retrieval.reranker import ChunkReranker
from devquery_ai.retrieval.retriever import SemanticRetriever

logger = get_logger(__name__)


@dataclass
class RAGResult:
    answer: str
    sources: list[str]
    context: list[DocumentChunk]
    error_type: str | None = None


class RAGChain:
    """Retrieve context, rerank it, and generate a source-grounded answer."""

    def __init__(
        self,
        retriever: SemanticRetriever,
        llm: object | None = None,
        reranker: ChunkReranker | None = None,
        min_context_chars: int = 40,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.reranker = reranker
        self.min_context_chars = min_context_chars

    def _sources(self, chunks: list[DocumentChunk]) -> list[str]:
        unique: list[str] = []
        for chunk in chunks:
            if chunk.source_url and chunk.source_url not in unique:
                unique.append(chunk.source_url)
        return unique

    def _generate(self, prompt: str) -> str:
        if self.llm is None:
            raise GenerationError("No language model is configured")
        try:
            if hasattr(self.llm, "invoke"):
                response = self.llm.invoke(prompt)
            elif callable(self.llm):
                response = self.llm(prompt)
            else:
                raise GenerationError("Invalid language model implementation")
            content = getattr(response, "content", response)
            if isinstance(content, list):
                content = "".join(
                    item.get("text", "") if isinstance(item, dict) else str(item)
                    for item in content
                )
            answer = str(content).strip()
            if not answer:
                raise GenerationError("Language model returned an empty answer")
            return answer
        except GenerationError:
            raise
        except Exception as exc:
            logger.exception("RAG generation failed")
            raise GenerationError("Could not generate a grounded answer") from exc

    def answer(
        self,
        question: str,
        library: str | None = None,
        version: str | None = None,
        top_k: int | None = None,
    ) -> RAGResult:
        if not question or not question.strip():
            raise ValueError("question must not be empty")

        chunks = self.retriever.retrieve(
            question,
            top_k=top_k,
            library=library,
            version=version,
        )
        if self.reranker is not None:
            chunks = self.reranker.filter_relevant(chunks)
            chunks = self.reranker.rerank(question, chunks, limit=top_k)

        context_chars = sum(len(chunk.text.strip()) for chunk in chunks)
        if not chunks or context_chars < self.min_context_chars:
            return RAGResult(FALLBACK_ANSWER, self._sources(chunks), chunks, "insufficient_context")

        messages = build_grounded_messages(question, chunks)
        prompt = messages
        try:
            generated = self._generate(prompt)
        except GenerationError as exc:
            logger.warning("Language provider failed: %s", exc)
            return RAGResult(
                PROVIDER_ERROR_ANSWER,
                self._sources(chunks),
                chunks,
                "provider_error",
            )
        sources = self._sources(chunks)
        return RAGResult(validate_citations(generated, sources), sources, chunks)

    query = answer
    invoke = answer


RagChain = RAGChain
