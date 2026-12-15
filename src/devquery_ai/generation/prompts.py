FALLBACK_ANSWER = (
    "I don't have enough relevant documentation to answer this confidently. "
    "Please narrow the library or version, or add more relevant indexed documentation."
)

PROVIDER_ERROR_ANSWER = (
    "The documentation was retrieved, but the answer generator is temporarily unavailable. "
    "Please try again later."
)

GROUNDED_SYSTEM_PROMPT = """You are DevQuery AI, a source-grounded technical documentation assistant.
Answer the user's question only from the supplied documentation context.
Do not invent APIs, behavior, version details, or citations.
If the context is insufficient, state that it is insufficient and give the fallback wording below.
Include practical code examples only when they are directly supported by the context.
Format the response in clean Markdown:
- Start with a short, descriptive answer heading.
- Use short paragraphs or bullets rather than raw documentation fragments.
- Put supported code in fenced code blocks.
- Keep explanations concise and separate sections clearly.
At the end, list the source section and URL for claims you make.

Fallback wording:
I don't have enough relevant documentation to answer this confidently. Please narrow the library or version, or add more relevant indexed documentation.
"""


def format_context(chunks: list[object]) -> str:
    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        title = getattr(chunk, "section_title", "Documentation")
        library = getattr(chunk, "library", "Unknown")
        version = getattr(chunk, "version", "Unknown")
        url = getattr(chunk, "source_url", "")
        text = getattr(chunk, "text", str(chunk)).strip()
        blocks.append(
            f"[{index}] Library: {library} {version}\n"
            f"Section: {title}\nSource: {url}\n{text}"
        )
    return "\n\n".join(blocks)


def build_system_prompt() -> str:
    return GROUNDED_SYSTEM_PROMPT


def build_human_prompt(question: str, chunks: list[object]) -> str:
    context = format_context(chunks)
    return f"DOCUMENTATION CONTEXT:\n{context}\n\nQUESTION:\n{question.strip()}\n\nANSWER:"


def build_grounded_messages(question: str, chunks: list[object]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": build_human_prompt(question, chunks)},
    ]


def build_grounded_prompt(question: str, chunks: list[object]) -> str:
    return f"{build_system_prompt()}\n\n{build_human_prompt(question, chunks)}"


def validate_citations(answer: str, sources: list[str]) -> str:
    if not sources:
        return answer

    import re

    source_set = set(sources)
    validated = answer
    for cited_url in re.findall(r"https?://[^\s)>]+", answer):
        normalized = cited_url.rstrip(".,;]")
        if normalized not in source_set:
            validated = validated.replace(cited_url, "[uncited source omitted]")

    if not any(source in validated for source in sources):
        validated = validated.rstrip()
        validated += "\n\nSources:\n" + "\n".join(sources)
    return validated
