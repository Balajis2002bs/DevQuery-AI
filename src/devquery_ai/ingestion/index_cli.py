import argparse
from pathlib import Path

from devquery_ai.config.settings import get_settings
from devquery_ai.ingestion.indexer import ChromaIndexer
from devquery_ai.retrieval.embeddings import create_embedding_provider

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Index processed documentation in ChromaDB")
    parser.add_argument("--processed-directory", default="data/processed")
    parser.add_argument("--persist-directory", default=None)
    parser.add_argument("--collection", default="devquery_docs")
    parser.add_argument("--provider", default=None, help="Embedding provider: hash or openai")
    parser.add_argument("--model", default=None, help="Hosted embedding model")
    parser.add_argument("--recreate", action="store_true", help="Delete and rebuild the collection")
    parser.add_argument("--batch-size", type=int, default=None, help="Number of chunks per indexing batch")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()

    processed_directory = Path(args.processed_directory)
    if not processed_directory.is_absolute():
        processed_directory = PROJECT_ROOT / processed_directory

    persist_directory = Path(args.persist_directory) if args.persist_directory else settings.chroma_persist_directory
    if not persist_directory.is_absolute():
        persist_directory = PROJECT_ROOT / persist_directory

    api_key = settings.openrouter_api_key or settings.openai_api_key
    provider = create_embedding_provider(
        provider=args.provider or settings.embedding_provider,
        model=args.model or settings.embedding_model,
        api_key=api_key,
        dimensions=settings.embedding_dimensions,
        base_url=settings.openrouter_base_url,
        retry_attempts=settings.embedding_retry_attempts,
    )
    indexer = ChromaIndexer(
        persist_directory,
        provider,
        collection_name=args.collection,
        batch_size=args.batch_size or settings.indexing_batch_size,
    )

    jsonl_files = sorted(processed_directory.glob("*-chunks.jsonl"))
    if not jsonl_files:
        raise SystemExit(f"No processed chunk files found in {processed_directory}")

    count = indexer.index_jsonl(jsonl_files, recreate=args.recreate)
    print(f"Indexed {count} chunks into {persist_directory} (collection: {args.collection})")
