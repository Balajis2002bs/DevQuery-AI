import os

import requests
import streamlit as st

API_URL = os.getenv("DEVQUERY_API_URL", "http://127.0.0.1:8000").rstrip("/")


def get_sources() -> list[dict]:
    try:
        response = requests.get(f"{API_URL}/sources", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return []


def render_app() -> None:
    st.set_page_config(page_title="DevQuery AI", page_icon="📚", layout="wide")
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

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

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
                st.markdown(data["answer"])
                st.session_state.conversation_id = data.get("conversation_id")

                citations = data.get("citations") or data.get("context") or []
                sources = data.get("sources") or []

                if citations:
                    with st.expander("Sources and retrieval trace"):
                        for index, citation in enumerate(citations, start=1):
                            url = citation["source_url"]
                            section = citation.get("section_title") or "Documentation"
                            library_name = citation.get("library")
                            version_name = citation.get("version")
                            st.markdown(
                                f"**[{index}] {library_name} {version_name} — {section}**\n\n"
                                f"[{url}]({url})"
                            )
                            if citation.get("distance") is not None:
                                st.caption(f"Distance: {citation['distance']:.4f} · Chunk: {citation['chunk_id']}")
                            if citation.get("hybrid_score") is not None:
                                st.caption(
                                    f"Hybrid: {citation['hybrid_score']:.6f}"
                                    + (f" · BM25: {citation['bm25_score']:.4f}" if citation.get("bm25_score") is not None else "")
                                    + f" · Chunk: {citation['chunk_id']}"
                                )
                elif sources:
                    with st.expander("Source links"):
                        for url in sources:
                            st.markdown(f"- [{url}]({url})")

                if data.get("error_type"):
                    st.caption(f"Trace: {data['error_type']}")

                st.session_state.messages.append({"role": "assistant", "content": data["answer"]})


def main() -> None:
    render_app()


if __name__ == "__main__":
    render_app()
