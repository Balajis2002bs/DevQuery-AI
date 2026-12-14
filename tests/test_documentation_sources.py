from pathlib import Path

from devquery_ai.ingestion.sources import load_sources


SOURCES_PATH = Path(__file__).resolve().parents[1] / "Data_Ingestion" / "sources.json"


def test_source_registry_loads_expected_library_groups() -> None:
    sources = load_sources(SOURCES_PATH)
    libraries = {source.library for source in sources}

    assert len(sources) >= 20
    assert len(libraries) == len(sources)

    required = {
        "Python", "Pandas", "NumPy", "SciPy", "Matplotlib", "Seaborn",
        "Statsmodels", "Scikit-learn", "PyTorch", "TensorFlow", "Transformers",
        "LangChain", "LangGraph", "LangSmith", "ChromaDB", "FAISS", "FastAPI",
        "pytest", "Pydantic", "SQLAlchemy", "Streamlit", "Jupyter",
    }
    assert required.issubset(libraries)


def test_every_source_has_urls_and_version() -> None:
    for source in load_sources(SOURCES_PATH):
        assert source.version.strip()
        assert source.urls
        assert all(str(url).startswith("http") for url in source.urls)
        assert source.version.lower() not in {"latest", "stable", "main", "master"}
        assert not any("/stable/" in str(url) or "/latest/" in str(url) or "/en/latest" in str(url) for url in source.urls)
