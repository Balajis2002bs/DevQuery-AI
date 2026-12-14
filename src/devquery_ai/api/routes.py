from fastapi import APIRouter, HTTPException

from devquery_ai.api.schemas import QueryRequest, QueryResponse
from devquery_ai.config.settings import get_settings
from devquery_ai.generation.llm import create_llm
from devquery_ai.generation.rag_chain import RAGChain
from devquery_ai.ingestion.indexer import ChromaIndexer
from devquery_ai.retrieval.embeddings import create_embedding_provider
from devquery_ai.retrieval.reranker import ChunkReranker
from devquery_ai.retrieval.retriever import SemanticRetriever

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    settings = get_settings()
    return {
        "status": "healthy",
        "app_name": settings.app_name,
        "environment": settings.app_env,
    }


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    settings = get_settings()
    api_key = settings.openrouter_api_key or settings.openai_api_key

    try:
        provider = create_embedding_provider(
            provider=settings.embedding_provider,
            model=settings.embedding_model,
            api_key=api_key,
            dimensions=settings.embedding_dimensions,
            base_url=settings.openrouter_base_url,
            retry_attempts=settings.embedding_retry_attempts,
        )
        indexer = ChromaIndexer(settings.chroma_persist_directory, provider)
        retriever = SemanticRetriever(indexer, top_k=settings.rag_top_k)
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

        chain = RAGChain(
            retriever=retriever,
            llm=llm,
            reranker=reranker,
            min_context_chars=settings.min_context_chars,
        )
        result = chain.answer(request.question, library=request.library, version=request.version)
        return QueryResponse(answer=result.answer, sources=result.sources)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
