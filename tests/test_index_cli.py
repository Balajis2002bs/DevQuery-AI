import inspect

from devquery_ai.ingestion.index_cli import build_parser
from devquery_ai.ingestion.indexer import ChromaIndexer


def test_index_cli_accepts_batch_option_without_passing_it_to_index_jsonl() -> None:
    parser = build_parser()
    args = parser.parse_args(["--batch-size", "25"])
    assert args.batch_size == 25

    signature = inspect.signature(ChromaIndexer.index_jsonl)
    assert "batch_size" not in signature.parameters
