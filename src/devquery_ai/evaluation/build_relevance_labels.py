import json
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "retrieval_questions.json"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = PROJECT_ROOT / "data" / "evaluation" / "relevance_labels.json"


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def chunk_score(chunk: dict, library: str, submodule: str) -> int:
    if chunk.get("library") != library:
        return -1

    submodule_normalized = normalize(submodule)
    words = set(submodule_normalized.split())
    score = 0

    if normalize(str(chunk.get("submodule") or "")) == submodule_normalized:
        score += 100
    fully_qualified = normalize(str(chunk.get("fully_qualified_name") or ""))
    if submodule_normalized in fully_qualified:
        score += 30
    section = normalize(str(chunk.get("section_title") or ""))
    if submodule_normalized in section:
        score += 20
    text = normalize(str(chunk.get("text") or ""))
    if submodule_normalized in text:
        score += 10

    haystack = " ".join((str(chunk.get("submodule") or ""), str(chunk.get("fully_qualified_name") or ""),
                         str(chunk.get("section_title") or ""), str(chunk.get("text") or ""))).lower()
    score += sum(2 for word in words if len(word) >= 4 and word in haystack)
    return score


def main() -> None:
    rows = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    chunks_by_library: dict[str, list[dict]] = defaultdict(list)
    for path in PROCESSED_DIR.glob("*-chunks.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            chunk = json.loads(line)
            chunks_by_library[chunk.get("library")].append(chunk)

    rows_by_library: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        rows_by_library[row["library"]].append(row)

    labels: list[dict] = []
    libraries = sorted(rows_by_library)
    extra = 150 - len(libraries) * 6

    for library_index, library in enumerate(libraries):
        library_rows = rows_by_library[library]
        target_count = 7 if library_index < extra else 6
        target_count = min(target_count, len(library_rows))
        selected = []
        if target_count == 1:
            selected = [library_rows[0]]
        else:
            for index in range(target_count):
                row_index = round(index * (len(library_rows) - 1) / (target_count - 1))
                selected.append(library_rows[row_index])

        for row in selected:
            candidates = sorted(
                (
                    (chunk_score(chunk, library, row["submodule"]), chunk)
                    for chunk in chunks_by_library.get(library, [])
                ),
                key=lambda item: item[0],
                reverse=True,
            )
            relevant = [chunk["chunk_id"] for score, chunk in candidates[:5] if score > 0]
            if not relevant:
                relevant = [chunk["chunk_id"] for chunk in chunks_by_library.get(library, [])[:3]]
            labels.append({
                "question": row["question"],
                "library": row["library"],
                "submodule": row["submodule"],
                "expected_section": row.get("expected_section"),
                "relevant_chunk_ids": relevant,
            })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"label_count": len(labels), "library_count": len(libraries), "output": str(OUTPUT_PATH)}))


if __name__ == "__main__":
    main()
