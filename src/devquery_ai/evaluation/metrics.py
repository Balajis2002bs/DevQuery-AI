"""Phase 6 metrics for DevQuery AI. Scores are fractions, not percentages."""
from __future__ import annotations

import ast
import re
from collections.abc import Callable
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from pydantic import BaseModel, Field

from devquery_ai.ingestion.models import DocumentChunk


class MetricModel(BaseModel):
    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


class RetrievalMetrics(MetricModel):
    recall_at_k: dict[int, float] = Field(default_factory=dict)
    precision_at_k: dict[int, float] = Field(default_factory=dict)
    mrr: float | None = None
    total_queries: int = 0  # Queries with relevance labels
    matched_queries: int = 0
    skipped_queries: int = 0


class GenerationMetrics(MetricModel):
    faithfulness_score: float | None = None
    groundedness_score: float | None = None
    lexical_overlap: float = 0.0
    citation_accuracy: float = 0.0
    citation_coverage: float = 0.0
    citation_missing_urls: list[str] = Field(default_factory=list)
    retrieved_not_cited_urls: list[str] = Field(default_factory=list)
    fallback_rate: float = 0.0
    provider_error_rate: float = 0.0
    total_generations: int = 0
    judged_answers: int = 0


class LatencyMetrics(MetricModel):
    retrieval_latency_ms: list[float] = Field(default_factory=list)
    reranking_latency_ms: list[float] = Field(default_factory=list)
    generation_latency_ms: list[float] = Field(default_factory=list)
    end_to_end_latency_ms: list[float] = Field(default_factory=list)

    def get_summary(self) -> dict[str, dict[str, float]]:
        summary = {}
        for stage in ("retrieval", "reranking", "generation", "end_to_end"):
            values = sorted(getattr(self, f"{stage}_latency_ms"))
            if values:
                summary[stage] = {
                    "count": len(values), "mean": mean(values),
                    **{f"p{p}": values[ceil(len(values) * p / 100) - 1]
                       for p in (50, 95, 99)},
                }
        return summary


class CodeSyntaxMetrics(MetricModel):
    total_code_blocks: int = 0
    valid_blocks: int = 0
    invalid_blocks: int = 0
    errors: list[str] = Field(default_factory=list)
    syntax_success_rate: float | None = None


class EvaluationReport(MetricModel):
    retrieval: RetrievalMetrics
    generation: GenerationMetrics
    latency: LatencyMetrics
    code_syntax: CodeSyntaxMetrics
    per_library: dict[str, dict[str, Any]] = Field(default_factory=dict)
    failures: list[dict[str, Any]] = Field(default_factory=list)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.model_dump()
        data["latency"]["summary"] = self.latency.get_summary()
        import json
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _validate_k(k_values: list[int]) -> None:
    if not k_values or any(k < 1 for k in k_values):
        raise ValueError("k_values must contain positive integers")


def calculate_recall_at_k(retrieved_chunks: list[DocumentChunk],
                          relevant_chunk_ids: set[str],
                          k_values: list[int]) -> dict[int, float]:
    _validate_k(k_values)
    if not relevant_chunk_ids:
        return {}
    ids = [c.chunk_id for c in retrieved_chunks]
    return {k: len(set(ids[:k]) & relevant_chunk_ids) / len(relevant_chunk_ids)
            for k in k_values}


def calculate_precision_at_k(retrieved_chunks: list[DocumentChunk],
                             relevant_chunk_ids: set[str],
                             k_values: list[int]) -> dict[int, float]:
    _validate_k(k_values)
    if not relevant_chunk_ids:
        return {}
    ids = [c.chunk_id for c in retrieved_chunks]
    return {k: len(set(ids[:k]) & relevant_chunk_ids) / k for k in k_values}


def calculate_mrr(retrieved_chunks: list[DocumentChunk],
                  relevant_chunk_ids: set[str]) -> float | None:
    if not relevant_chunk_ids:
        return None
    return next((1 / rank for rank, chunk in enumerate(retrieved_chunks, 1)
                 if chunk.chunk_id in relevant_chunk_ids), 0.0)


def _retrieval_scores(chunks, relevant_ids, k_values) -> dict:
    if not relevant_ids:
        return {}
    return {
        "recall_at_k": calculate_recall_at_k(chunks, relevant_ids, k_values),
        "precision_at_k": calculate_precision_at_k(chunks, relevant_ids, k_values),
        "mrr": calculate_mrr(chunks, relevant_ids),
    }


def _aggregate_retrieval(rows: list[dict], k_values: list[int]) -> RetrievalMetrics:
    scores = [row for row in rows if row]
    return RetrievalMetrics(
        recall_at_k={k: mean(s["recall_at_k"][k] for s in scores) for k in k_values} if scores else {},
        precision_at_k={k: mean(s["precision_at_k"][k] for s in scores) for k in k_values} if scores else {},
        mrr=mean(s["mrr"] for s in scores) if scores else None,
        total_queries=len(scores), matched_queries=sum(s["mrr"] > 0 for s in scores),
        skipped_queries=len(rows) - len(scores),
    )


def evaluate_retrieval_quality(queries: list[dict], retriever: Any,
                               top_k: int = 10, k_values: list[int] | None = None) -> RetrievalMetrics:
    ks = k_values if k_values is not None else [1, 3, 5, 10]
    _validate_k(ks)
    if top_k < max(ks):
        raise ValueError("top_k must cover the largest evaluation cutoff")
    rows = []
    for item in queries:
        ids = set(item.get("relevant_chunk_ids") or [])
        if not ids:
            rows.append({})
            continue
        chunks = retriever.retrieve(item["question"], top_k=top_k,
                                    library=item.get("library"), version=item.get("version"),
                                    submodule=item.get("submodule"))
        rows.append(_retrieval_scores(chunks[:top_k], ids, ks))
    return _aggregate_retrieval(rows, ks)


def evaluate_citation_accuracy(answer: str, context_chunks: list[DocumentChunk]) -> tuple[float, float]:
    """URL membership and retrieved-source coverage, not claim-level support."""
    cited = {url.rstrip(".,;]") for url in re.findall(r"\[[^\]]+\]\((https?://[^)\s]+)\)", answer)}
    available = {c.source_url for c in context_chunks if c.source_url}
    matched = len(cited & available)
    return (matched / len(cited) if cited else 0.0,
            matched / len(available) if available else 0.0)


def lexical_overlap(answer: str, context_chunks: list[DocumentChunk]) -> float:
    """Diagnostic only: shared answer vocabulary does not prove factual support."""
    words = set(re.findall(r"\w+", answer.lower()))
    context = set(re.findall(r"\w+", " ".join(c.text for c in context_chunks).lower()))
    return len(words & context) / len(words) if words else 0.0


def evaluate_faithfulness(answer: str, context_chunks: list[DocumentChunk],
                          llm_judge: Callable | None = None) -> float | None:
    """Optional judge callable: (answer, chunks) -> score in [0, 1]."""
    if not context_chunks or llm_judge is None:
        return None
    judged = llm_judge(answer, context_chunks)
    if judged is None:
        return None
    score = float(judged)
    if not 0 <= score <= 1:
        raise ValueError("Judge score must be between 0 and 1")
    return score


def evaluate_groundedness(answer: str, context_chunks: list[DocumentChunk],
                          llm_judge: Callable | None = None) -> float | None:
    return evaluate_faithfulness(answer, context_chunks, llm_judge)


def extract_code_blocks(text: str) -> list[str]:
    return [code for language, code in re.findall(r"```([^\n]*)\n(.*?)```", text, re.DOTALL)
            if language.strip().lower() in {"python", "py"} and code.strip()]


def evaluate_code_syntax(answer: str) -> CodeSyntaxMetrics:
    """Parse Python without running generated code."""
    blocks = extract_code_blocks(answer)
    errors = []
    for code in blocks:
        try:
            ast.parse(code)
        except (SyntaxError, ValueError) as exc:
            errors.append(str(exc))
    valid = len(blocks) - len(errors)
    return CodeSyntaxMetrics(total_code_blocks=len(blocks), valid_blocks=valid,
                             invalid_blocks=len(errors), errors=errors,
                             syntax_success_rate=valid / len(blocks) if blocks else None)


def measure_latency(func: Callable, *args, **kwargs) -> tuple[Any, float]:
    start = perf_counter()
    result = func(*args, **kwargs)
    return result, (perf_counter() - start) * 1000


class EvaluationPipeline:
    def __init__(self, retriever: Any, rag_chain: Any, k_values: list[int] | None = None,
                 faithfulness_judge: Callable | None = None, groundedness_judge: Callable | None = None):
        self.retriever = retriever
        self.rag_chain = rag_chain
        self.k_values = k_values if k_values is not None else [1, 3, 5, 10]
        _validate_k(self.k_values)
        self.faithfulness_judge = faithfulness_judge
        self.groundedness_judge = groundedness_judge
        self.latency = LatencyMetrics()

    def evaluate_query(self, question: str, library: str | None = None,
                       version: str | None = None, submodule: str | None = None,
                       top_k: int = 10, relevant_chunk_ids: set[str] | None = None) -> dict:
        if top_k < max(self.k_values):
            raise ValueError("top_k must cover the largest evaluation cutoff")
        filters = {"library": library, "version": version, "submodule": submodule, "top_k": top_k}
        chunks, retrieval_ms = measure_latency(self.retriever.retrieve, question, **filters)

        reranking_ms = 0.0
        context_chunks = chunks
        reranker = getattr(self.rag_chain, "reranker", None)
        if reranker is not None:
            reranking_start = perf_counter()
            filtered = reranker.filter_relevant(context_chunks)
            reranked = reranker.rerank(question, filtered, limit=top_k)
            context_chunks = reranked or context_chunks
            reranking_ms = (perf_counter() - reranking_start) * 1000

        answer_from_context = getattr(self.rag_chain, "answer_from_context", None)
        if callable(answer_from_context):
            result, generation_ms = measure_latency(answer_from_context, question, context_chunks)
        else:
            result, generation_ms = measure_latency(self.rag_chain.answer, question, **filters)

        rag_ms = retrieval_ms + reranking_ms + generation_ms
        self.latency.retrieval_latency_ms.append(retrieval_ms)
        if reranking_ms:
            self.latency.reranking_latency_ms.append(reranking_ms)
        self.latency.generation_latency_ms.append(generation_ms)
        self.latency.end_to_end_latency_ms.append(rag_ms)
        context = result.context
        accuracy, coverage = evaluate_citation_accuracy(result.answer, context)
        citation_verification = verify_citation_references(result.answer, context)
        return {
            "question": question, "answer": result.answer, "sources": result.sources,
            "error_type": result.error_type,
            "retrieval_metrics": _retrieval_scores(chunks[:top_k], relevant_chunk_ids or set(), self.k_values),
            "faithfulness": evaluate_faithfulness(result.answer, context, self.faithfulness_judge) if not result.error_type else None,
            "groundedness": evaluate_groundedness(result.answer, context, self.groundedness_judge) if not result.error_type else None,
            "lexical_overlap": lexical_overlap(result.answer, context) if not result.error_type else 0.0,
            "citation_accuracy": accuracy,
            "citation_coverage": coverage,
            "citation_verification": citation_verification,
            "code_syntax": evaluate_code_syntax(result.answer).model_dump(),
            "latency_ms": {"retrieval": retrieval_ms, "end_to_end": rag_ms},
            "context_chunks": [{"chunk_id": c.chunk_id, "library": c.library,
                                "section_title": c.section_title, "distance": c.distance} for c in context],
        }

    def evaluate_dataset(self, dataset: list[dict], top_k: int = 10) -> EvaluationReport:
        self.latency = LatencyMetrics()
        rows, failures = [], []
        groups: dict[str, list[dict]] = {}
        for item in dataset:
            row = self.evaluate_query(item["question"], library=item.get("library"),
                                      version=item.get("version"), submodule=item.get("submodule"),
                                      top_k=top_k, relevant_chunk_ids=set(item.get("relevant_chunk_ids") or []))
            rows.append(row)
            groups.setdefault(item.get("library") or "unspecified", []).append(row)
            if row["error_type"] or (row["retrieval_metrics"] and row["retrieval_metrics"]["mrr"] == 0):
                failures.append({"question": item["question"], "library": item.get("library"),
                                 "error_type": row["error_type"] or "retrieval_miss"})

        def generation(items: list[dict]) -> GenerationMetrics:
            def avg(key):
                values = [r[key] for r in items if r[key] is not None]
                return mean(values) if values else None
            n = len(items)
            return GenerationMetrics(
                total_generations=n, faithfulness_score=avg("faithfulness"),
                groundedness_score=avg("groundedness"), judged_answers=sum(r["faithfulness"] is not None for r in items),
                lexical_overlap=avg("lexical_overlap") or 0.0,
                citation_accuracy=avg("citation_accuracy") or 0.0, citation_coverage=avg("citation_coverage") or 0.0,
                citation_missing_urls=sorted({url for r in items for url in r["citation_verification"]["missing_from_context"]}),
                retrieved_not_cited_urls=sorted({url for r in items for url in r["citation_verification"]["retrieved_not_cited"]}),
                fallback_rate=sum(r["error_type"] == "insufficient_context" for r in items) / n if n else 0.0,
                provider_error_rate=sum(r["error_type"] == "provider_error" for r in items) / n if n else 0.0,
            )

        code = [r["code_syntax"] for r in rows]
        total = sum(c["total_code_blocks"] for c in code)
        valid = sum(c["valid_blocks"] for c in code)
        return EvaluationReport(
            retrieval=_aggregate_retrieval([r["retrieval_metrics"] for r in rows], self.k_values),
            generation=generation(rows), latency=self.latency,
            code_syntax=CodeSyntaxMetrics(total_code_blocks=total, valid_blocks=valid,
                                          invalid_blocks=total-valid, errors=[e for c in code for e in c["errors"]],
                                          syntax_success_rate=valid / total if total else None),
            per_library={name: {"retrieval": _aggregate_retrieval([r["retrieval_metrics"] for r in items], self.k_values).model_dump(),
                                "generation": generation(items).model_dump()} for name, items in groups.items()},
            failures=failures,
        )


def verify_citation_references(answer: str, context_chunks: list[DocumentChunk]) -> dict[str, object]:
    """Verify every URL in the answer against source URLs in retrieved context."""
    cited = {url.rstrip(".,;]") for url in re.findall(r"\[[^\]]+\]\((https?://[^)\s]+)\)", answer)}
    available = {chunk.source_url.rstrip(".,;]") for chunk in context_chunks if chunk.source_url}
    missing = sorted(cited - available)
    uncited = sorted(available - cited)
    matched = len(cited & available)
    return {
        "cited_urls": sorted(cited),
        "retrieved_urls": sorted(available),
        "matched_urls": sorted(cited & available),
        "missing_from_context": missing,
        "retrieved_not_cited": uncited,
        "accuracy": matched / len(cited) if cited else 0.0,
        "coverage": matched / len(available) if available else 0.0,
    }
