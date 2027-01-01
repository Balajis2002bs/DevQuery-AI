import pytest

from devquery_ai.generation.prompts import (
    FALLBACK_ANSWER,
    build_grounded_prompt,
    format_context,
    validate_citations,
)
from devquery_ai.generation.rag_chain import RAGChain
from devquery_ai.ingestion.models import DocumentChunk
from devquery_ai.retrieval.reranker import ChunkReranker


def chunk(chunk_id: str, text: str, distance: float = 0.2) -> DocumentChunk:
    item = DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        library="Python",
        version="3.13",
        source_url="https://docs.python.org/3/library/venv.html",
        section_title="venv",
        content_type="documentation",
        source_hash="abc",
    )
    item.distance = distance
    return item


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.last_query = None

    def retrieve(self, query, top_k=None, library=None, version=None, submodule=None):
        self.last_query = (query, top_k, library, version, submodule)
        return self.chunks


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self, answer="Use python -m venv .venv"):
        self.answer = answer
        self.prompt = None

    def invoke(self, prompt):
        self.prompt = prompt
        return FakeResponse(self.answer)


def test_grounded_prompt_contains_context_and_question():
    context = chunk("one", "A virtual environment is created with python -m venv.")

    prompt = build_grounded_prompt("How do I make an environment?", [context])

    assert "DOCUMENTATION CONTEXT" in prompt
    assert "python -m venv" in prompt
    assert "How do I make an environment?" in prompt
    assert format_context([context]).startswith("[1]")


def test_rag_returns_answer_sources_and_context():
    retrieved = chunk("one", "The venv module creates isolated Python virtual environments.")
    retriever = FakeRetriever([retrieved])
    llm = FakeLLM("Create it with `python -m venv .venv`.")
    chain = RAGChain(retriever, llm=llm)

    result = chain.answer("How do I create a virtual environment?", library="Python", version="3.13")

    assert "python -m venv" in result.answer
    assert result.sources == ["https://docs.python.org/3/library/venv.html"]
    assert result.context == [retrieved]
    assert [message["role"] for message in llm.prompt] == ["system", "user"]
    assert "Do not invent" in llm.prompt[0]["content"]


def test_empty_retrieval_returns_fallback():
    retriever = FakeRetriever([])
    chain = RAGChain(retriever, llm=FakeLLM())

    result = chain.answer("What does an unknown API do?")

    assert result.answer == FALLBACK_ANSWER
    assert result.sources == []


def test_low_confidence_retrieval_is_removed_by_reranker():
    chunks = [
        chunk("good", "Use python -m venv to create an environment.", distance=0.15),
        chunk("bad", "Unrelated text", distance=1.20),
    ]
    reranker = ChunkReranker(distance_threshold=0.65)

    assert reranker.rerank("venv", chunks) == [chunks[0]]


def test_rag_returns_context_summary_for_short_context():
    retriever = FakeRetriever([chunk("short", "venv")])
    chain = RAGChain(retriever, llm=FakeLLM(), reranker=ChunkReranker(), min_context_chars=1)

    result = chain.answer("Explain venv")

    assert "I don't have enough relevant documentation" not in result.answer
    assert "venv" in result.answer


def test_generation_failure_returns_grounded_context():
    class BrokenLLM:
        def invoke(self, prompt):
            raise RuntimeError("provider unavailable")

    retrieved = chunk("one", "The venv module creates isolated Python virtual environments.")
    chain = RAGChain(FakeRetriever([retrieved]), llm=BrokenLLM())

    result = chain.answer("How do I use venv?")

    assert "temporarily unavailable" not in result.answer.lower()
    assert "isolated Python virtual environments" in result.answer
    assert result.error_type == "provider_error"


def test_retriever_passes_library_and_version_filters():
    from devquery_ai.retrieval.retriever import SemanticRetriever

    class Indexer:
        def search(self, query, top_k, library, version):
            assert (query, top_k, library, version) == ("venv", 3, "Python", "3.13")
            return []

    retriever = SemanticRetriever(Indexer(), top_k=5)

    assert retriever.retrieve("venv", top_k=3, library="Python", version="3.13") == []


def test_empty_question_is_rejected():
    chain = RAGChain(FakeRetriever([]), llm=FakeLLM())

    with pytest.raises(ValueError, match="question"):
        chain.answer("   ")


def test_provider_failure_is_distinct_from_insufficient_context():
    retrieved = chunk("one", "The venv module creates isolated Python virtual environments.")

    class BrokenLLM:
        def invoke(self, prompt):
            raise RuntimeError("provider unavailable")

    result = RAGChain(FakeRetriever([retrieved]), llm=BrokenLLM()).answer("How do I use venv?")

    assert "temporarily unavailable" not in result.answer.lower()
    assert "isolated Python virtual environments" in result.answer
    assert result.error_type == "provider_error"


def test_citations_outside_retrieved_sources_are_removed():
    answer = "Use venv. https://not-in-context.example/docs"
    validated = validate_citations(answer, ["https://docs.python.org/3/library/venv.html"])

    assert "not-in-context" not in validated


def test_grounded_messages_are_separate():
    from devquery_ai.generation.prompts import build_grounded_messages

    messages = build_grounded_messages("How do I use venv?", [chunk("one", "Use python -m venv.")])

    assert [message["role"] for message in messages] == ["system", "user"]
    assert "Do not invent" in messages[0]["content"]


def test_model_insufficient_context_is_not_replaced_with_unverified_summary():
    retrieved = chunk("one", "Pandas provides the DataFrame API for tabular data and supports many operations.")
    retriever = FakeRetriever([retrieved])
    llm = FakeLLM("I don't have enough relevant documentation to answer this confidently.")

    result = RAGChain(retriever, llm=llm).answer("What is a DataFrame?", library="Pandas")

    assert result.answer == FALLBACK_ANSWER
    assert result.error_type == "insufficient_context"
    assert result.sources


def test_retrieval_uses_current_question_and_passes_follow_up_context_separately():
    retrieved = chunk("one", "Pandas fillna replaces missing values with the selected value.")
    retriever = FakeRetriever([retrieved])
    llm = FakeLLM("Use `fillna()`.")
    history = [{"question": "How does fillna work?", "answer": "It fills missing values."}]
    chain = RAGChain(retriever, llm=llm)

    result = chain.answer(
        "What about the second option?",
        retrieval_query="How does fillna work?\nFollow-up: What about the second option?",
        conversation_history=history,
    )

    assert retriever.last_query[0] == "How does fillna work?\nFollow-up: What about the second option?"
    assert "CURRENT QUESTION:\nWhat about the second option?" in llm.prompt[1]["content"]
    assert "CONVERSATION CONTEXT (reference resolution only; not evidence)" in llm.prompt[1]["content"]
    assert result.answer.startswith("Use `fillna()`")


def test_retrieval_rejects_all_low_confidence_chunks_without_generating():
    retrieved = chunk("far", "A completely unrelated documentation paragraph.", distance=1.5)

    class MustNotGenerate:
        def invoke(self, prompt):
            raise AssertionError("LLM must not receive unsupported evidence")

    result = RAGChain(
        FakeRetriever([retrieved]),
        llm=MustNotGenerate(),
        reranker=ChunkReranker(distance_threshold=0.65),
    ).answer("How do I configure an unrelated API?")

    assert result.answer == FALLBACK_ANSWER
    assert result.error_type == "insufficient_context"
    assert result.context == []


def test_provider_fallback_keeps_more_than_four_sections_and_multiple_chunks_per_section():
    chunks = [
        chunk(f"section-{index}", f"Evidence for section {index}: " + ("details " * 10))
        for index in range(1, 7)
    ]
    for index, item in enumerate(chunks, start=1):
        item.section_title = f"Section {index}"
        item.source_url = f"https://docs.example.com/section-{index}"

    class BrokenLLM:
        def invoke(self, prompt):
            raise RuntimeError("provider unavailable")

    result = RAGChain(
        FakeRetriever(chunks),
        llm=BrokenLLM(),
        max_context_chars=10000,
    ).answer("Summarize these sections")

    assert result.error_type == "provider_error"
    assert "Section 6" in result.answer
    assert "Evidence for section 6" in result.answer
    assert len(result.context) == 6


def test_generated_answer_receives_evidence_from_multiple_sections():
    first = chunk("missing-values", "fillna replaces missing values with a selected value.")
    second = chunk("interpolate", "interpolate estimates missing values between observations.")
    first.section_title = "Filling by value"
    second.section_title = "Interpolation"

    class CombiningLLM:
        def __init__(self):
            self.prompt = None

        def invoke(self, prompt):
            self.prompt = prompt
            context = prompt[1]["content"]
            assert "Filling by value" in context
            assert "Interpolation" in context
            assert "fillna replaces missing values" in context
            assert "interpolate estimates missing values" in context
            return FakeResponse("Use `fillna()` for constants and `interpolate()` for estimates.")

    llm = CombiningLLM()
    result = RAGChain(FakeRetriever([first, second]), llm=llm).answer(
        "How can I fill missing values using constants or estimates?"
    )

    assert "fillna()" in result.answer
    assert "interpolate()" in result.answer
    assert [item.chunk_id for item in result.context] == ["missing-values", "interpolate"]
