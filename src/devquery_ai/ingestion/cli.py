import argparse
from pathlib import Path

from devquery_ai.ingestion.pipeline import DocumentationIngestionPipeline
from devquery_ai.ingestion.sources import find_source, load_sources

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest official documentation into processed chunks")
    parser.add_argument("--source", help="Library name from Data_Ingestion/sources.json")
    parser.add_argument("--source-config", default="Data_Ingestion/sources.json")
    parser.add_argument("--raw-directory", default="data/raw")
    parser.add_argument("--processed-directory", default="data/processed")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    source_config = Path(args.source_config)
    raw_directory = Path(args.raw_directory)
    processed_directory = Path(args.processed_directory)

    if not source_config.is_absolute():
        source_config = PROJECT_ROOT / source_config
    if not raw_directory.is_absolute():
        raw_directory = PROJECT_ROOT / raw_directory
    if not processed_directory.is_absolute():
        processed_directory = PROJECT_ROOT / processed_directory

    sources = load_sources(source_config)
    selected = sources
    if args.source:
        selected = [find_source(sources, args.source)]

    pipeline = DocumentationIngestionPipeline(
        raw_directory=raw_directory,
        processed_directory=processed_directory,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    for source in selected:
        chunks = pipeline.ingest_source(source)
        print(
            f"Ingested {len(chunks)} chunks for "
            f"{source.library} {source.version}"
        )
