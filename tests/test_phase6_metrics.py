from devquery_ai.evaluation.metrics import (
    EvaluationPipeline,
    calculate_mrr,
    calculate_recall_at_k,
    evaluate_code_syntax,
    verify_citation_references,
)
from devquery_ai.ingestion.models import DocumentChunk


def chunk(chunk_id: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        text="Use python -m venv to create an environment.",
        library="Python",
        version="3.13",
        source_url="https://docs.python.org/3/library/venv.html",
        section_title="venv",
        content_type="documentation",
        source_hash="abc",
    )


def test_retrieval_metrics_support_recall_and_mrr() -> None:
    chunks = [chunk("one"), chunk("relevant")]

    assert calculate_recall_at_k(chunks, {"relevant"}, [1, 2]) == {1: 0.0, 2: 1.0}
    assert calculate_mrr(chunks, {"relevant"}) == 0.5


def test_python_code_syntax_metrics_parse_blocks() -> None:
    report = evaluate_code_syntax("```python\nprint('hello')\n```\n```python\nif:\n```")

    assert report.total_code_blocks == 2
    assert report.valid_blocks == 1
    assert report.invalid_blocks == 1


def test_evaluation_pipeline_rejects_small_top_k() -> None:
    pipeline = EvaluationPipeline(
        retriever=object(),
        rag_chain=object(),
        k_values=[1, 5, 10],
    )

    try:
        pipeline.evaluate_query("question", top_k=5)
    except ValueError as exc:
        assert "top_k" in str(exc)
    else:
        raise AssertionError("Expected top_k validation")


def test_citation_verification_distinguishes_missing_urls() -> None:
    context = chunk("one")
    verification = verify_citation_references(
        "Use [venv docs](https://docs.python.org/3/library/venv.html) and [unknown](https://example.com/nope)",
        [context],
    )

    assert verification["accuracy"] == 0.5
    assert verification["coverage"] == 1.0
    assert verification["missing_from_context"] == ["https://example.com/nope"]


def test_relevance_labels_cover_at_least_150_questions() -> None:
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "relevance_labels.json"
    labels = json.loads(path.read_text(encoding="utf-8"))

    assert len(labels) >= 150
    assert all(row["question"].strip() for row in labels)
    assert all(row["library"] for row in labels)
    assert all(row["submodule"] for row in labels)
    assert all(row["relevant_chunk_ids"] for row in labels)


def test_llm_judge_parses_json_score() -> None:
    from devquery_ai.evaluation.judge import LLMJudge

    class JudgeResponse:
        content = '{"score": 0.75, "reason": "mostly supported"}'

    class JudgeLLM:
        def invoke(self, prompt):
            return JudgeResponse()

    judge = LLMJudge(JudgeLLM(), "faithfulness")

    assert judge("Use python -m venv.", [chunk("one")]) == 0.75
