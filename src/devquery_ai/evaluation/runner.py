import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from devquery_ai.config.settings import get_settings
from devquery_ai.evaluation.judge import create_llm_judges
from devquery_ai.evaluation.metrics import EvaluationPipeline
from devquery_ai.generation.llm import create_llm
from devquery_ai.generation.rag_chain import RAGChain
from devquery_ai.ingestion.indexer import ChromaIndexer
from devquery_ai.retrieval.embeddings import create_embedding_provider
from devquery_ai.retrieval.reranker import ChunkReranker
from devquery_ai.retrieval.retriever import SemanticRetriever

FALLBACK_MARKER = "I don't have enough relevant documentation"


def load_dataset(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_retrieval(dataset: list[dict], top_k: int = 5) -> dict:
    settings = get_settings()
    api_key = settings.openrouter_api_key or settings.openai_api_key
    provider = create_embedding_provider(
        provider=settings.embedding_provider,
        model=settings.embedding_model,
        api_key=api_key,
        dimensions=settings.embedding_dimensions,
        base_url=settings.openrouter_base_url,
        retry_attempts=settings.embedding_retry_attempts,
    )
    indexer = ChromaIndexer(settings.chroma_persist_directory, provider)
    retriever = SemanticRetriever(
        indexer,
        top_k=top_k,
        bm25_enabled=settings.bm25_enabled,
        semantic_weight=settings.semantic_weight,
        bm25_weight=settings.bm25_weight,
        candidate_multiplier=settings.hybrid_candidate_multiplier,
    )

    per_library: dict[str, dict[str, int]] = defaultdict(lambda: {"tested": 0, "matched": 0, "empty": 0})
    failures: list[dict] = []
    submodule_counts: dict[str, Counter] = defaultdict(Counter)

    for item in dataset:
        library = item["library"]
        submodule = item["submodule"]
        submodule_counts[library][submodule] += 1
        chunks = retriever.retrieve(
            item["question"],
            top_k=top_k,
            library=library,
            submodule=submodule,
        )
        matched = bool(chunks and all(chunk.library == library for chunk in chunks[:top_k]))
        per_library[library]["tested"] += 1
        if matched:
            per_library[library]["matched"] += 1
        else:
            per_library[library]["empty"] += 1
            failures.append({"question": item["question"], "library": library, "submodule": submodule})

    return {
        "questions": len(dataset),
        "per_library": dict(per_library),
        "submodule_counts": {library: dict(counts) for library, counts in submodule_counts.items()},
        "failures": failures,
    }


def evaluate_rag_smoke(dataset: list[dict]) -> dict:
    settings = get_settings()
    api_key = settings.openrouter_api_key or settings.openai_api_key
    if not api_key:
        return {"tested": 0, "fallback": 0, "skipped": "No language-model API key configured"}

    provider = create_embedding_provider(
        provider=settings.embedding_provider,
        model=settings.embedding_model,
        api_key=api_key,
        dimensions=settings.embedding_dimensions,
        base_url=settings.openrouter_base_url,
        retry_attempts=settings.embedding_retry_attempts,
    )
    indexer = ChromaIndexer(settings.chroma_persist_directory, provider)
    retriever = SemanticRetriever(
        indexer,
        top_k=settings.rag_top_k,
        bm25_enabled=settings.bm25_enabled,
        semantic_weight=settings.semantic_weight,
        bm25_weight=settings.bm25_weight,
        candidate_multiplier=settings.hybrid_candidate_multiplier,
    )
    reranker = ChunkReranker(settings.retrieval_distance_threshold) if settings.rerank_enabled else None
    llm = create_llm(settings.llm_provider, settings.llm_model, api_key,
                     settings.openrouter_base_url, timeout_seconds=settings.llm_timeout_seconds)
    chain = RAGChain(retriever, llm=llm, reranker=reranker,
                     min_context_chars=settings.min_context_chars)

    first_by_library: dict[str, dict] = {}
    for item in dataset:
        first_by_library.setdefault(item["library"], item)

    fallback: list[dict] = []
    for library, item in first_by_library.items():
        result = chain.answer(
            item["question"], library=library,
            submodule=item["submodule"], top_k=10,
        )
        if FALLBACK_MARKER in result.answer:
            fallback.append({"library": library, "question": item["question"]})

    return {"tested": len(first_by_library), "fallback": len(fallback), "fallback_items": fallback}


def evaluate_rag_all(dataset: list[dict], top_k: int = 10) -> dict:
    settings = get_settings()
    api_key = settings.openrouter_api_key or settings.openai_api_key
    if not api_key:
        return {"tested": 0, "fallback": 0, "skipped": "No language-model API key configured"}

    provider = create_embedding_provider(
        provider=settings.embedding_provider,
        model=settings.embedding_model,
        api_key=api_key,
        dimensions=settings.embedding_dimensions,
        base_url=settings.openrouter_base_url,
        retry_attempts=settings.embedding_retry_attempts,
    )
    indexer = ChromaIndexer(settings.chroma_persist_directory, provider)
    retriever = SemanticRetriever(
        indexer,
        top_k=top_k,
        bm25_enabled=settings.bm25_enabled,
        semantic_weight=settings.semantic_weight,
        bm25_weight=settings.bm25_weight,
        candidate_multiplier=settings.hybrid_candidate_multiplier,
    )
    reranker = ChunkReranker(settings.retrieval_distance_threshold) if settings.rerank_enabled else None
    llm = create_llm(settings.llm_provider, settings.llm_model, api_key,
                     settings.openrouter_base_url, timeout_seconds=settings.llm_timeout_seconds)
    chain = RAGChain(retriever, llm=llm, reranker=reranker,
                     min_context_chars=settings.min_context_chars)

    fallback: list[dict] = []
    provider_errors: list[dict] = []
    per_library = defaultdict(lambda: {"tested": 0, "answered": 0, "fallback": 0})

    for item in dataset:
        library = item["library"]
        per_library[library]["tested"] += 1
        result = chain.answer(item["question"], library=library,
                              submodule=item["submodule"], top_k=top_k)
        if result.error_type == "provider_error":
            provider_errors.append({"library": library, "question": item["question"]})
        if (FALLBACK_MARKER in result.answer or
                "temporarily unavailable" in result.answer.lower()):
            per_library[library]["fallback"] += 1
            fallback.append({"library": library, "submodule": item["submodule"],
                             "question": item["question"]})
        else:
            per_library[library]["answered"] += 1

    return {"tested": len(dataset), "fallback": len(fallback),
            "fallback_items": fallback, "provider_errors": provider_errors,
            "per_library": dict(per_library)}


def evaluate_full(dataset: list[dict], top_k: int = 10, offline: bool = False) -> dict:
    settings = get_settings()
    api_key = settings.openrouter_api_key or settings.openai_api_key
    provider = create_embedding_provider(
        provider=settings.embedding_provider,
        model=settings.embedding_model,
        api_key=api_key,
        dimensions=settings.embedding_dimensions,
        base_url=settings.openrouter_base_url,
        retry_attempts=settings.embedding_retry_attempts,
    )
    indexer = ChromaIndexer(settings.chroma_persist_directory, provider)
    retriever = SemanticRetriever(
        indexer,
        top_k=top_k,
        bm25_enabled=settings.bm25_enabled,
        semantic_weight=settings.semantic_weight,
        bm25_weight=settings.bm25_weight,
        candidate_multiplier=settings.hybrid_candidate_multiplier,
    )
    llm = None
    if api_key and not offline:
        llm = create_llm(settings.llm_provider, settings.llm_model, api_key,
                         settings.openrouter_base_url, timeout_seconds=settings.llm_timeout_seconds)
    reranker = ChunkReranker(settings.retrieval_distance_threshold) if settings.rerank_enabled else None
    chain = RAGChain(retriever, llm=llm, reranker=reranker,
                     min_context_chars=settings.min_context_chars)

    labeled_dataset = []
    labels_path = Path("data/evaluation/relevance_labels.json")
    label_rows = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else []
    labels_by_key = {
        (row["library"], row["submodule"], row["question"]): set(row["relevant_chunk_ids"])
        for row in label_rows
    }

    for item in dataset:
        row = dict(item)
        key = (row.get("library"), row.get("submodule"), row.get("question"))
        explicit_ids = set(row.get("relevant_chunk_ids") or []) or labels_by_key.get(key, set())
        row["relevant_chunk_ids"] = list(explicit_ids)
        labeled_dataset.append(row)

    faithfulness_judge, groundedness_judge = create_llm_judges(llm)
    pipeline = EvaluationPipeline(
        retriever,
        chain,
        faithfulness_judge=faithfulness_judge,
        groundedness_judge=groundedness_judge,
    )
    report = pipeline.evaluate_dataset(labeled_dataset, top_k=top_k)
    return report.model_dump()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/evaluation/retrieval_questions.json")
    parser.add_argument("--rag-smoke", action="store_true")
    parser.add_argument("--rag-all", action="store_true")
    parser.add_argument("--output", default="data/evaluation/evaluation_results.json")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--offline", action="store_true", help="Disable hosted generation and LLM judging")
    args = parser.parse_args()

    dataset = load_dataset(Path(args.dataset))
    report = evaluate_retrieval(dataset)
    if args.rag_smoke:
        report["rag_smoke"] = evaluate_rag_smoke(dataset)
    if args.rag_all:
        report["rag_all"] = evaluate_rag_all(dataset)
    if args.full:
        report["phase6"] = evaluate_full(dataset, top_k=args.top_k, offline=args.offline)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2)[:5000])


if __name__ == "__main__":
    main()
