from dataclasses import dataclass

from devquery_ai.config.logging import get_logger
from devquery_ai.exceptions import GenerationError
from devquery_ai.generation.prompts import (
    FALLBACK_ANSWER,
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

    def _generate(self, prompt: object) -> str:
        if self.llm is None:
            raise GenerationError("No language model is configured")

        normalized_prompt = prompt
        if isinstance(prompt, list) and hasattr(self.llm, "model_name"):
            try:
                from langchain_core.messages import HumanMessage, SystemMessage

                normalized_prompt = []
                for message in prompt:
                    if not isinstance(message, dict):
                        normalized_prompt.append(message)
                    elif message.get("role") == "system":
                        normalized_prompt.append(SystemMessage(content=message.get("content", "")))
                    else:
                        normalized_prompt.append(HumanMessage(content=message.get("content", "")))
            except Exception:  # noqa: BLE001
                normalized_prompt = prompt

        last_error: Exception | None = None
        for attempt in range(2):
            try:
                if hasattr(self.llm, "invoke"):
                    response = self.llm.invoke(normalized_prompt)
                elif callable(self.llm):
                    response = self.llm(normalized_prompt)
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
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.warning(
                    "RAG generation attempt %d failed: %s: %s",
                    attempt + 1,
                    type(exc).__name__,
                    exc,
                )

        raise GenerationError("Could not generate a grounded answer") from last_error

    def _context_summary(self, question: str, chunks: list[DocumentChunk]) -> str:
        """Render retrieved context as a polished, concise documentation summary."""
        if not chunks:
            return ""

        source_lines: list[str] = []
        seen_sections: set[str] = set()
        sections: list[str] = []

        for chunk in chunks[:4]:
            section = (chunk.section_title or chunk.parent_section or "Documentation").strip()
            if section in seen_sections:
                continue
            seen_sections.add(section)

            excerpt = " ".join(chunk.text.strip().split())
            excerpt = excerpt.replace("[tab]", "").replace("[accordion]", "")
            if "```" in excerpt:
                excerpt = excerpt.split("```", 1)[0].strip()
            if len(excerpt) > 520:
                cut = excerpt[:517].rsplit(" ", 1)[0]
                excerpt = cut.rstrip(".,;:") + "..."

            if not excerpt:
                continue
            sections.append(f"### {section}\n\n{excerpt}")
            if chunk.source_url:
                source_lines.append(f"- [{section}]({chunk.source_url})")

        library = chunks[0].library
        answer = (
            f"## {library}: relevant documentation\n\n"
            "The indexed documentation for this topic is summarized below.\n\n"
            + "\n\n".join(sections)
        )
        if source_lines:
            answer += "\n\n## Sources\n\n" + "\n".join(list(dict.fromkeys(source_lines)))
        return answer

    def answer(
        self,
        question: str,
        library: str | None = None,
        version: str | None = None,
        submodule: str | None = None,
        top_k: int | None = None,
    ) -> RAGResult:
        if not question or not question.strip():
            raise ValueError("question must not be empty")

        effective_top_k = top_k or getattr(self.retriever, "top_k", 5)

        retrieve_kwargs = {
            "top_k": effective_top_k,
            "library": library,
            "version": version,
        }
        if submodule:
            retrieve_kwargs["submodule"] = submodule
        chunks = self.retriever.retrieve(question, **retrieve_kwargs)
        retrieved_chunks = chunks
        if self.reranker is not None:
            reranked = self.reranker.filter_relevant(retrieved_chunks)
            reranked = self.reranker.rerank(question, reranked, limit=effective_top_k)
            # A strict reranker must not erase all usable documentation context.
            if reranked:
                chunks = reranked

        if not chunks:
            return RAGResult(FALLBACK_ANSWER, self._sources(chunks), chunks, "insufficient_context")

        messages = build_grounded_messages(question, chunks)
        prompt = messages
        try:
            generated = self._generate(prompt)
        except GenerationError as exc:
            logger.warning("Language provider failed: %s", exc)
            summary = self._context_summary(question, chunks)
            return RAGResult(
                summary,
                self._sources(chunks),
                chunks,
                "provider_error",
            )
        sources = self._sources(chunks)

        if ("I don't have enough relevant documentation" in generated or
                "temporarily unavailable" in generated.lower() or
                "not enough relevant documentation" in generated.lower()):
            generated = self._context_summary(question, chunks)

        return RAGResult(validate_citations(generated, sources), sources, chunks)

    def answer_from_context(self, question: str, chunks: list[DocumentChunk]) -> RAGResult:
        """Generate from already-retrieved and reranked context."""
        if not question or not question.strip():
            raise ValueError("question must not be empty")

        if not chunks:
            return RAGResult(FALLBACK_ANSWER, self._sources(chunks), chunks, "insufficient_context")

        try:
            generated = self._generate(build_grounded_messages(question, chunks))
        except GenerationError as exc:
            logger.warning("Language provider failed: %s", exc)
            summary = self._context_summary(question, chunks)
            return RAGResult(summary, self._sources(chunks), chunks, "provider_error")

        sources = self._sources(chunks)
        if ("I don't have enough relevant documentation" in generated or
                "temporarily unavailable" in generated.lower() or
                "not enough relevant documentation" in generated.lower()):
            generated = self._context_summary(question, chunks)
            return RAGResult(generated, sources, chunks, "insufficient_context")
        return RAGResult(validate_citations(generated, sources), sources, chunks)

    query = answer
    invoke = answer


RagChain = RAGChain
