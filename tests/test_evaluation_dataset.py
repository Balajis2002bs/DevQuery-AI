import json
from collections import Counter
from pathlib import Path

from devquery_ai.api.taxonomy import LIBRARY_TAXONOMY

DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "retrieval_questions.json"


def test_dataset_has_50_questions_per_registered_library() -> None:
    rows = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    counts = Counter(row["library"] for row in rows)

    assert len(rows) == len(LIBRARY_TAXONOMY) * 50
    assert set(counts) == set(LIBRARY_TAXONOMY)
    assert all(count == 50 for count in counts.values())


def test_questions_are_uniform_across_sublibraries() -> None:
    rows = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    for library, sublibraries in LIBRARY_TAXONOMY.items():
        library_rows = [row for row in rows if row["library"] == library]
        counts = Counter(row["submodule"] for row in library_rows)

        assert set(counts) == set(sublibraries)
        assert max(counts.values()) - min(counts.values()) <= 1
        assert all(row["question"].strip() for row in library_rows)
