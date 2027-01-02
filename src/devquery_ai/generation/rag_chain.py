import hashlib
import time
from dataclasses import dataclass

from devquery_ai.config.logging import get_logger
from devquery_ai.exceptions import GenerationError
from devquery_ai.generation.prompts import (
    FALLBACK_ANSWER,
    build_grounded_messages,
    validate_citations,
)
from devquery_ai.ingestion.models import DocumentChunk
from devquery_ai.observability import traceable_operation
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
        max_context_chars: int = 16000,
    ) -> None:
        if min_context_chars < 0:
            raise ValueError("min_context_chars cannot be negative")
        if max_context_chars < 1:
            raise ValueError("max_context_chars must be greater than zero")
        self.retriever = retriever
        self.llm = llm
        self.reranker = reranker
        self.min_context_chars = min_context_chars
        self.max_context_chars = max_context_chars

    def _sources(self, chunks: list[DocumentChunk]) -> list[str]:
        unique: list[str] = []
        for chunk in chunks:
            if chunk.source_url and chunk.source_url not in unique:
                unique.append(chunk.source_url)
        return unique

    @traceable_operation("rag_generation", run_type="llm")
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
        """Render bounded evidence excerpts when generation is unavailable."""
        if not chunks:
            return ""

        source_lines: list[str] = []
        seen_sections: set[tuple[str, str]] = set()
        seen_text: set[str] = set()
        sections: list[str] = []
        used_chars = 0

        for chunk in chunks:
            section = (chunk.section_title or chunk.parent_section or "Documentation").strip()
            section_key = (chunk.source_url, section.casefold())
            excerpt = " ".join(chunk.text.strip().split())
            excerpt = excerpt.replace("[tab]", "").replace("[accordion]", "").strip()
            text_key = excerpt.casefold()
            if not excerpt or text_key in seen_text:
                continue
            cost = len(excerpt) + (len(section) + 10 if section_key not in seen_sections else 0)
            if sections and used_chars + cost > self.max_context_chars:
                continue
            if not sections and len(excerpt) > self.max_context_chars:
                excerpt = excerpt[: self.max_context_chars].rsplit(" ", 1)[0].rstrip() + "…"
                cost = len(excerpt)

            if section_key not in seen_sections:
                sections.append(f"### {section}\n\n{excerpt}")
                seen_sections.add(section_key)
            else:
                sections.append(excerpt)
            seen_text.add(text_key)
            used_chars += cost
            if chunk.source_url:
                source_line = f"- [{section}]({chunk.source_url})"
                if source_line not in source_lines:
                    source_lines.append(source_line)

        if not sections:
            return FALLBACK_ANSWER

        library = chunks[0].library
        answer = (
            f"## Retrieved {library} documentation\n\n"
            "The answer generator was unavailable. These retrieved excerpts are source material "
            "and may not fully answer the question.\n\n"
            + "\n\n".join(sections)
        )
        if source_lines:
            answer += "\n\n## Sources\n\n" + "\n".join(source_lines)
        logger.info(
            "Rendered retrieval fallback question_fingerprint=%s sections=%d chunks=%d chars=%d",
            hashlib.sha256(question.encode("utf-8")).hexdigest()[:12],
            len(seen_sections),
            len(seen_text),
            used_chars,
        )
        return answer

    def _fit_context(self, chunks: list[DocumentChunk]) -> list[DocumentChunk]:
        """Keep ranked evidence within the configured context character budget."""
        selected: list[DocumentChunk] = []
        used_chars = 0
        for chunk in chunks:
            text_size = len(chunk.text.strip())
            if selected and used_chars + text_size > self.max_context_chars:
                continue
            selected.append(chunk)
            used_chars += text_size
        return selected

    def _insufficient_context(self, chunks: list[DocumentChunk]) -> bool:
        return sum(len(chunk.text.strip()) for chunk in chunks) < self.min_context_chars

    @traceable_operation("rag_answer", run_type="chain")
    def answer(
        self,
        question: str,
        library: str | None = None,
        version: str | None = None,
        submodule: str | None = None,
        top_k: int | None = None,
        retrieval_query: str | None = None,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> RAGResult:
        if not question or not question.strip():
            raise ValueError("question must not be empty")

        search_query = (retrieval_query or question).strip()
        effective_top_k = top_k if top_k is not None else getattr(self.retriever, "top_k", 5)
        query_fingerprint = hashlib.sha256(search_query.encode("utf-8")).hexdigest()[:12]
        retrieval_started = time.perf_counter()
        logger.info(
            "Retrieval started fingerprint=%s library=%s version=%s focus=%s top_k=%d",
            query_fingerprint,
            library,
            version,
            submodule,
            effective_top_k,
        )

        retrieve_kwargs = {
            "top_k": effective_top_k,
            "library": library,
            "version": version,
        }
        if submodule:
            retrieve_kwargs["submodule"] = submodule
        retrieved_chunks = self.retriever.retrieve(search_query, **retrieve_kwargs)
        retrieved_count = len(retrieved_chunks)
        if self.reranker is not None:
            chunks = self.reranker.rerank(search_query, retrieved_chunks, limit=effective_top_k)
        else:
            chunks = retrieved_chunks
        chunks = self._fit_context(chunks)

        section_count = len({(chunk.source_url, chunk.section_title.casefold()) for chunk in chunks})
        logger.info(
            "Retrieval completed fingerprint=%s elapsed_ms=%.1f retrieved=%d selected=%d sections=%d chunk_ids=%s",
            query_fingerprint,
            (time.perf_counter() - retrieval_started) * 1000,
            retrieved_count,
            len(chunks),
            section_count,
            [chunk.chunk_id for chunk in chunks],
        )

        if not chunks or self._insufficient_context(chunks):
            logger.info("Insufficient evidence fingerprint=%s", query_fingerprint)
            return RAGResult(FALLBACK_ANSWER, self._sources(chunks), chunks, "insufficient_context")

        messages = build_grounded_messages(question, chunks, conversation_history)
        try:
            generated = self._generate(messages)
        except GenerationError as exc:
            logger.warning("Language provider failed fingerprint=%s: %s", query_fingerprint, exc)
            summary = self._context_summary(question, chunks)
            return RAGResult(summary, self._sources(chunks), chunks, "provider_error")
        sources = self._sources(chunks)

        generated_lower = generated.lower()
        if (
            "i don't have enough relevant documentation" in generated_lower
            or "not enough relevant documentation" in generated_lower
            or "temporarily unavailable" in generated_lower
        ):
            logger.info("Model declined answer due to insufficient evidence fingerprint=%s", query_fingerprint)
            return RAGResult(FALLBACK_ANSWER, sources, chunks, "insufficient_context")

        return RAGResult(validate_citations(generated, sources), sources, chunks)

    @traceable_operation(name="RAG.answer_from_context")
    def answer_from_context(self, question: str, chunks: list[DocumentChunk]) -> RAGResult:
        """Generate from already-retrieved and reranked context."""
        if not question or not question.strip():
            raise ValueError("question must not be empty")

        chunks = self._fit_context(chunks)
        if not chunks or self._insufficient_context(chunks):
            return RAGResult(FALLBACK_ANSWER, self._sources(chunks), chunks, "insufficient_context")

        try:
            generated = self._generate(build_grounded_messages(question, chunks))
        except GenerationError as exc:
            logger.warning("Language provider failed: %s", exc)
            summary = self._context_summary(question, chunks)
            return RAGResult(summary, self._sources(chunks), chunks, "provider_error")

        sources = self._sources(chunks)
        generated_lower = generated.lower()
        if "i don't have enough relevant documentation" in generated_lower or "not enough relevant documentation" in generated_lower:
            return RAGResult(FALLBACK_ANSWER, sources, chunks, "insufficient_context")
        return RAGResult(validate_citations(generated, sources), sources, chunks)

    query = answer
    invoke = answer


RagChain = RAGChain
