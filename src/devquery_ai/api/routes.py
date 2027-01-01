import hashlib
import json
import re
import uuid
from functools import lru_cache

import chromadb
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

from devquery_ai.api.schemas import (
    IngestionStatusResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceCitation,
    SourceResponse,
)
from devquery_ai.api.taxonomy import get_sublibraries
from devquery_ai.config.logging import get_logger
from devquery_ai.config.settings import get_settings
from devquery_ai.exceptions import ConfigurationError, ProviderError, VectorStoreError
from devquery_ai.generation.llm import create_llm
from devquery_ai.generation.rag_chain import RAGChain
from devquery_ai.ingestion.indexer import ChromaIndexer
from devquery_ai.ingestion.models import DocumentationSource
from devquery_ai.ingestion.pipeline import DocumentationIngestionPipeline
from devquery_ai.ingestion.sources import load_sources
from devquery_ai.retrieval.embeddings import create_embedding_provider
from devquery_ai.retrieval.reranker import ChunkReranker
from devquery_ai.retrieval.retriever import SemanticRetriever

router = APIRouter()
logger = get_logger(__name__)

# Optional server-side conversational state. It is intentionally bounded and can be replaced
# by a database or session store in a later deployment phase.
_conversations: dict[str, list[dict[str, str]]] = {}
_conversation_scopes: dict[str, tuple[str | None, str | None, str | None]] = {}
_MAX_CONVERSATION_TURNS = 10
_MAX_CONVERSATIONS = 100
_FOLLOW_UP_REFERENCE = re.compile(
    r"\b(it|they|them|this|that|these|those|former|latter|above|previous|same|"
    r"another|second|first|both|also|instead)\b|\bwhat about\b|\bhow about\b|"
    r"\bwhy is that\b|\bshow (?:me )?(?:an )?example\b",
    re.IGNORECASE,
)


def _scope_key(request: QueryRequest) -> tuple[str | None, str | None, str | None]:
    return tuple(
        value.strip().casefold() if value else None
        for value in (request.library, request.version, request.sub_library)
    )  # type: ignore[return-value]


def _is_follow_up(question: str) -> bool:
    return bool(_FOLLOW_UP_REFERENCE.search(question))


def _source_registry() -> list[DocumentationSource]:
    settings = get_settings()
    registry_path = settings.data_directory.parent / "Data_Ingestion" / "sources.json"
    return load_sources(registry_path)


@lru_cache(maxsize=1)
def _build_chain():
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
    indexer = ChromaIndexer(
        settings.chroma_persist_directory,
        provider,
        batch_size=settings.indexing_batch_size,
    )
    retriever = SemanticRetriever(
        indexer,
        top_k=settings.rag_top_k,
        bm25_enabled=settings.bm25_enabled,
        semantic_weight=settings.semantic_weight,
        bm25_weight=settings.bm25_weight,
        candidate_multiplier=settings.hybrid_candidate_multiplier,
    )
    reranker = ChunkReranker(settings.retrieval_distance_threshold) if settings.rerank_enabled else None

    llm = None
    if api_key:
        llm = create_llm(
            provider=settings.llm_provider,
            model=settings.llm_model,
            api_key=api_key,
            base_url=settings.openrouter_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    return RAGChain(
        retriever=retriever,
        llm=llm,
        reranker=reranker,
        min_context_chars=settings.min_context_chars,
        max_context_chars=settings.rag_max_context_chars,
    )


@router.get("/health")
def health() -> dict[str, str]:
    settings = get_settings()
    return {
        "status": "healthy",
        "app_name": settings.app_name,
        "environment": settings.app_env,
    }


@router.get("/sources", response_model=list[SourceResponse])
def sources(
    library: str | None = Query(default=None, min_length=1, max_length=100),
    version: str | None = Query(default=None, min_length=1, max_length=100),
) -> list[SourceResponse]:
    try:
        items = _source_registry()
        return [
            SourceResponse(
                library=item.library,
                version=item.version,
                content_type=item.content_type,
                sub_libraries=get_sublibraries(item.library),
            )
            for item in items
            if (not library or item.library.lower() == library.strip().lower())
            and (not version or item.version == version.strip())
        ]
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"error": "retrieval_error", "message": str(exc)}) from exc


@router.get("/ingestion/status", response_model=IngestionStatusResponse)
@router.get("/ingest/status", response_model=IngestionStatusResponse, include_in_schema=False)
def ingestion_status() -> IngestionStatusResponse:
    settings = get_settings()
    registry = _source_registry()

    indexed_chunks = 0
    sources_indexed = 0
    manifest_path = settings.data_directory / "processed" / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entries = manifest.get("sources", [])
            sources_indexed = len(entries)
        except json.JSONDecodeError:
            entries = []

    if settings.chroma_persist_directory.exists():
        try:
            client = chromadb.PersistentClient(path=str(settings.chroma_persist_directory))
            collection = client.get_collection("devquery_docs")
            indexed_chunks = collection.count()
        except Exception:  # noqa: BLE001
            indexed_chunks = 0

    source_count = len(registry)
    return IngestionStatusResponse(
        status="ready" if indexed_chunks else "not_indexed",
        indexed_chunks=indexed_chunks,
        sources_configured=source_count,
        sources_indexed=sources_indexed,
        source_count=source_count,
        configured_sources=source_count,
        indexed_sources=sources_indexed,
    )


def _run_ingestion(library: str | None = None) -> None:
    settings = get_settings()
    sources = _source_registry()
    if library:
        sources = [item for item in sources if item.library.lower() == library.lower()]

    pipeline = DocumentationIngestionPipeline(
        raw_directory=settings.data_directory / "raw",
        processed_directory=settings.data_directory / "processed",
    )
    all_chunks = []
    for source in sources:
        all_chunks.extend(pipeline.ingest_source(source))

    if not all_chunks:
        return

    api_key = settings.openrouter_api_key or settings.openai_api_key
    provider = create_embedding_provider(
        provider=settings.embedding_provider,
        model=settings.embedding_model,
        api_key=api_key,
        dimensions=settings.embedding_dimensions,
        base_url=settings.openrouter_base_url,
        retry_attempts=settings.embedding_retry_attempts,
    )
    indexer = ChromaIndexer(
        settings.chroma_persist_directory,
        provider,
        batch_size=settings.indexing_batch_size,
    )
    indexer.index_chunks(all_chunks)


@router.post("/ingest", response_model=IngestResponse)
def ingest(background_tasks: BackgroundTasks, request: IngestRequest | None = None) -> IngestResponse:
    if request and request.library:
        matches = [item for item in _source_registry()
                   if item.library.lower() == request.library.lower()]
        if len(matches) != 1:
            raise HTTPException(
                status_code=404,
                detail={"error": "validation_error", "message": f"Unknown library: {request.library}"},
            )

    if background_tasks is None:
        _run_ingestion(request.library if request else None)
        return IngestResponse(status="completed", library=request.library if request else None,
                              message="Documentation ingestion completed")

    background_tasks.add_task(_run_ingestion, request.library if request else None)
    return IngestResponse(status="accepted", library=request.library if request else None,
                          message="Documentation ingestion started in the background")


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    conversation_id = request.conversation_id or uuid.uuid4().hex
    scope = _scope_key(request)
    previous_scope = _conversation_scopes.get(conversation_id)
    if previous_scope is not None and previous_scope != scope:
        logger.info(
            "Conversation scope changed; starting isolated session previous_scope=%s new_scope=%s",
            previous_scope,
            scope,
        )
        conversation_id = uuid.uuid4().hex

    if conversation_id not in _conversations and len(_conversations) >= _MAX_CONVERSATIONS:
        oldest_id = next(iter(_conversations))
        _conversations.pop(oldest_id, None)
        _conversation_scopes.pop(oldest_id, None)
    history = _conversations.setdefault(conversation_id, [])
    _conversation_scopes[conversation_id] = scope

    is_follow_up = bool(history and _is_follow_up(request.question))
    conversation_history = history[-2:] if is_follow_up else []
    retrieval_query = request.question
    if is_follow_up:
        # Use the previous question only to resolve references for retrieval. The previous
        # answer is kept separate and is never blended into the search query.
        retrieval_query = f"{history[-1]['question']}\nFollow-up: {request.question}"

    query_fingerprint = hashlib.sha256(request.question.encode("utf-8")).hexdigest()[:12]
    logger.info(
        "RAG query received fingerprint=%s session=%s scope=%s follow_up=%s",
        query_fingerprint,
        conversation_id[:8],
        scope,
        is_follow_up,
    )

    try:
        chain = _build_chain()
        answer_kwargs = {
            "library": request.library,
            "version": request.version,
        }
        if request.top_k is not None:
            answer_kwargs["top_k"] = request.top_k
        if request.sub_library:
            answer_kwargs["submodule"] = request.sub_library
        result = chain.answer(
            request.question,
            retrieval_query=retrieval_query,
            conversation_history=conversation_history,
            **answer_kwargs,
        )
        citations = [
            SourceCitation(
                library=chunk.library,
                version=chunk.version,
                section_title=chunk.section_title,
                source_url=chunk.source_url,
                content_type=chunk.content_type,
                chunk_id=chunk.chunk_id,
                distance=chunk.distance,
                bm25_score=getattr(chunk, "bm25_score", None),
                hybrid_score=getattr(chunk, "hybrid_score", None),
            )
            for chunk in result.context
        ]

        history.append({"question": request.question, "answer": result.answer})
        _conversations[conversation_id] = history[-_MAX_CONVERSATION_TURNS:]
        logger.info(
            "RAG query completed fingerprint=%s session=%s chunks=%d error_type=%s",
            query_fingerprint,
            conversation_id[:8],
            len(result.context),
            result.error_type,
        )

        return QueryResponse(
            answer=result.answer,
            sources=result.sources,
            citations=citations,
            context=citations,
            trace=citations,
            library=request.library,
            sub_library=request.sub_library,
            version=request.version,
            conversation_id=conversation_id,
            error_type=result.error_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"error": "validation_error", "message": str(exc)}) from exc
    except (ProviderError, ConfigurationError) as exc:
        raise HTTPException(status_code=502, detail={"error": "provider_error", "message": str(exc)}) from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=503, detail={"error": "retrieval_error", "message": str(exc)}) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"error": "retrieval_error", "message": str(exc)}) from exc
