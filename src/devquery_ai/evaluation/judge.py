from __future__ import annotations

import json
import re
from collections.abc import Callable

from devquery_ai.ingestion.models import DocumentChunk


class LLMJudge:
    """LLM-as-a-judge for faithfulness and groundedness scoring."""

    def __init__(self, llm: object, criterion: str = "faithfulness") -> None:
        if criterion not in {"faithfulness", "groundedness"}:
            raise ValueError("criterion must be faithfulness or groundedness")
        self.llm = llm
        self.criterion = criterion

    def __call__(self, answer: str, context_chunks: list[DocumentChunk]) -> float | None:
        if not answer.strip() or not context_chunks:
            return None

        context = "\n\n".join(
            f"[SOURCE {index}] {chunk.section_title}\n{chunk.text}" 
            for index, chunk in enumerate(context_chunks, start=1)
        )
        criterion_description = (
            "all factual claims in the answer are supported by the retrieved context"
            if self.criterion == "faithfulness"
            else "the answer stays focused on and is attributable to the retrieved documentation"
        )
        prompt = (
            f"You are evaluating {self.criterion}. Score whether {criterion_description}.\n"
            "Return only a valid JSON object with keys 'score' and 'reason'. "
            "The score must be a number from 0.0 to 1.0. "
            "Use 1.0 for fully compliant, 0.0 for fully noncompliant, and intermediate values for partial compliance.\n\n"
            f"RETRIEVED CONTEXT:\n{context[:12000]}\n\nANSWER:\n{answer[:5000]}"
        )

        try:
            response = self.llm.invoke(prompt)
            content = getattr(response, "content", response)
            if isinstance(content, list):
                content = "".join(
                    item.get("text", "") if isinstance(item, dict) else str(item)
                    for item in content
                )
            text = str(content).strip()
            try:
                parsed = json.loads(text)
                score = float(parsed["score"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                match = re.search(r"(?:0(?:\.\d+)?|1(?:\.0+)?)", text)
                if not match:
                    return None
                score = float(match.group(0))
            if not 0 <= score <= 1:
                return None
            return score
        except Exception:  # noqa: BLE001 — provider SDK exception types vary
            return None


def create_llm_judges(llm: object | None) -> tuple[Callable | None, Callable | None]:
    if llm is None:
        return None, None
    return LLMJudge(llm, "faithfulness"), LLMJudge(llm, "groundedness")
