import os
import re

import requests
import streamlit as st

API_URL = os.getenv("DEVQUERY_API_URL", "http://127.0.0.1:8000").rstrip("/")


def format_answer(answer: str) -> str:
    """Tidy heading boundaries commonly flattened in retrieved documentation."""
    parts = re.split(r"(```.*?```)", answer, flags=re.DOTALL)
    for index in range(0, len(parts), 2):
        text = parts[index]
        text = re.sub(
            r"(?<!\n)(#{1,6})\s+(#{1,6})\s+",
            lambda match: "\n\n" + "#" * max(len(match.group(1)), len(match.group(2))) + " ",
            text,
        )
        text = re.sub(r"(?<![#\n])(#{1,6}\s+)", r"\n\n\1", text)
        text = re.sub(r"(?m)^\s*#{1,6}\s+(?=`)", "", text)
        text = re.sub(r"(?m)^#{4,6}(?=\s)", "###", text)
        parts[index] = text
    return "".join(parts).strip()


def get_sources() -> list[dict]:
    try:
        response = requests.get(f"{API_URL}/sources", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return []


def render_app() -> None:
    st.set_page_config(page_title="DevQuery AI", page_icon="📚", layout="wide")
    st.markdown(
        """
        <style>
        .block-container { max-width: 1120px; padding-top: 2rem; padding-bottom: 4rem; }
        [data-testid="stChatMessage"] {
            border: 1px solid color-mix(in srgb, var(--text-color) 12%, transparent);
            border-radius: 16px;
            padding: 1rem 1.25rem;
            margin: 0.75rem 0;
        }
        [data-testid="stChatMessage"] h1 { font-size: 1.55rem; line-height: 1.3; margin: 0.35rem 0 0.8rem; }
        [data-testid="stChatMessage"] h2 { font-size: 1.32rem; line-height: 1.35; margin: 1.2rem 0 0.55rem; }
        [data-testid="stChatMessage"] h3 { font-size: 1.12rem; line-height: 1.4; margin: 1rem 0 0.45rem; }
        [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { line-height: 1.7; }
        [data-testid="stChatMessage"] pre { border-radius: 10px; }
        [data-testid="stChatMessage"] a { text-underline-offset: 3px; }
        [data-testid="stSidebar"] { border-right: 1px solid color-mix(in srgb, var(--text-color) 10%, transparent); }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("DevQuery AI")
    st.caption("Source-grounded answers from technical documentation")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = None

    source_items = get_sources()
    libraries = sorted({item["library"] for item in source_items})

    with st.sidebar:
        st.header("Filters")
        library = st.selectbox("Library", ["All"] + libraries)
        selected_library = None if library == "All" else library
        versions = sorted({
            item["version"]
            for item in source_items
            if not selected_library or item["library"] == selected_library
        })
        version = st.selectbox("Version", ["All"] + versions)
        selected_version = None if version == "All" else version

        matching_sources = [
            item for item in source_items
            if not selected_library or item["library"] == selected_library
        ]
        sub_libraries = sorted({
            sub_library
            for item in matching_sources
            for sub_library in item.get("sub_libraries", [])
        })
        sub_library = st.selectbox(
            "Sub-library / focus area",
            ["All"] + sub_libraries,
            help="Narrow retrieval to a package, module, API family, or documentation area.",
        )
        selected_sub_library = None if sub_library == "All" else sub_library

        top_k = st.slider("Retrieved chunks", 1, 20, 5)

        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.session_state.conversation_id = None

    current_scope = (selected_library, selected_version, selected_sub_library)
    previous_scope = st.session_state.get("query_scope")
    if previous_scope is None:
        st.session_state.query_scope = current_scope
    elif previous_scope != current_scope:
        st.session_state.messages = []
        st.session_state.conversation_id = None
        st.session_state.query_scope = current_scope
        st.info("Conversation cleared because the document filters changed.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(format_answer(message["content"]) if message["role"] == "assistant" else message["content"])

    prompt = st.chat_input("Ask about a library, API, or implementation...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        payload = {
            "question": prompt,
            "library": selected_library,
            "sub_library": selected_sub_library,
            "version": selected_version,
            "top_k": top_k,
            "conversation_id": st.session_state.conversation_id,
        }

        with st.chat_message("assistant"):
            with st.spinner("Retrieving documentation and generating a grounded answer..."):
                try:
                    response = requests.post(f"{API_URL}/query", json=payload, timeout=90)
                    response.raise_for_status()
                    data = response.json()
                except requests.Timeout:
                    st.error("The query timed out. Please try again.")
                    data = None
                except requests.RequestException as exc:
                    detail = getattr(exc.response, "json", dict)()
                    message = detail.get("message") if isinstance(detail, dict) else str(exc)
                    st.error(message or "The API is unavailable.")
                    data = None

            if data:
                answer = format_answer(data["answer"])
                st.markdown(answer)
                st.session_state.conversation_id = data.get("conversation_id")

                citations = data.get("citations") or data.get("context") or []
                sources = data.get("sources") or []

                if citations:
                    with st.expander(f"Sources · {len(citations)}", expanded=False):
                        for index, citation in enumerate(citations, start=1):
                            url = citation.get("source_url")
                            section = citation.get("section_title") or "Documentation"
                            library_name = citation.get("library") or "Documentation"
                            version_name = citation.get("version")
                            version_label = f" · {version_name}" if version_name else ""
                            st.markdown(f"**{index}. {library_name}{version_label}** · {section}")
                            if url:
                                st.markdown(f"[Open source ↗]({url})")
                            if citation.get("distance") is not None:
                                st.caption(f"Retrieval distance: {citation['distance']:.4f}")
                            if citation.get("hybrid_score") is not None:
                                st.caption(f"Hybrid relevance: {citation['hybrid_score']:.4f}")
                            if index < len(citations):
                                st.divider()
                elif sources:
                    with st.expander(f"Sources · {len(sources)}", expanded=False):
                        for url in sources:
                            st.markdown(f"- [{url}]({url})")

                if data.get("error_type"):
                    if data["error_type"] == "provider_error":
                        st.info("The answer service was unavailable, so this response is a summary of the retrieved documentation.")
                    elif data["error_type"] == "insufficient_context":
                        st.info("There was not enough indexed documentation to answer confidently.")

                st.session_state.messages.append({"role": "assistant", "content": answer})


def main() -> None:
    render_app()


if __name__ == "__main__":
    render_app()
