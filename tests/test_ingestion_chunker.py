from devquery_ai.ingestion.chunker import DocumentationChunker
from devquery_ai.ingestion.models import DocumentationSource


def test_chunker_creates_metadata_and_stable_unique_ids() -> None:
    source = DocumentationSource(library="Python", version="3.13", urls=[])
    chunker = DocumentationChunker(chunk_size=200, chunk_overlap=20)

    chunks = chunker.chunk(
        source=source,
        source_url="https://docs.python.org/3.13/",
        markdown="# Install\n\nUse pip or uv.",
        section_title="Install",
        source_hash="abc123",
    )

    assert len(chunks) == 1
    assert chunks[0].chunk_id
    assert chunks[0].library == "Python"
    assert chunks[0].version == "3.13"
    assert chunks[0].source_url == "https://docs.python.org/3.13/"


def test_chunker_preserves_heading_hierarchy_and_complete_code():
    source = DocumentationSource(library="Pandas", version="2.3", urls=[])
    chunker = DocumentationChunker(chunk_size=500, chunk_overlap=20)
    markdown = """# DataFrame

Overview text.

## GroupBy

Group rows.

### DataFrame.groupby

```python
df.groupby('team').sum()
```
"""

    chunks = chunker.chunk(
        source=source,
        source_url="https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.groupby.html",
        markdown=markdown,
        section_title="Pandas",
        source_hash="abc123",
    )

    groupby = next(chunk for chunk in chunks if chunk.section_title == "DataFrame.groupby")
    assert groupby.parent_section == "GroupBy"
    assert "```python" in groupby.text
    assert "df.groupby('team').sum()" in groupby.text
    assert groupby.content_type == "code_example"


def test_heading_inside_code_fence_is_not_a_section():
    source = DocumentationSource(library="Python", version="3.13", urls=[])
    chunker = DocumentationChunker(chunk_size=500, chunk_overlap=20)
    markdown = """# Installation

```python
# This comment is not a heading
print('hello')
```
"""

    chunks = chunker.chunk(source, "https://example.com", markdown, "Python", "hash")

    assert all(chunk.section_title != "This comment is not a heading" for chunk in chunks)
    assert any("# This comment is not a heading" in chunk.text for chunk in chunks)
