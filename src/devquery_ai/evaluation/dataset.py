import json
from pathlib import Path

from devquery_ai.api.taxonomy import LIBRARY_TAXONOMY

INTENTS = (
    ("What is {area} in {library}, and when should I use it?", "Overview"),
    ("Show a code example for {area} in {library}.", "Code example"),
    ("How do I configure {area} in {library}?", "Configuration"),
    ("What are common best practices for {area} in {library}?", "Best practices"),
    ("How do I troubleshoot or diagnose problems in {area} in {library}?", "Troubleshooting"),
)


def build_evaluation_dataset(output_path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for library, sublibraries in LIBRARY_TAXONOMY.items():
        for index in range(50):
            sublibrary = sublibraries[index % len(sublibraries)]
            question_template, section = INTENTS[index % len(INTENTS)]
            rows.append({
                "question": question_template.format(library=library, area=sublibrary),
                "library": library,
                "submodule": sublibrary,
                "expected_section": section,
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


if __name__ == "__main__":
    build_evaluation_dataset(Path("data/evaluation/retrieval_questions.json"))
