from pydantic import BaseModel, Field, HttpUrl


class DocumentationSource(BaseModel):
    library: str
    version: str
    urls: list[HttpUrl | str] = Field(default_factory=list)
    local_files: list[str] = Field(default_factory=list)
    content_type: str = "documentation"
    recursive_crawl: bool = False
    max_crawl_pages: int = Field(default=25, ge=1, le=500)


class DocumentChunk(BaseModel):
    chunk_id: str
    text: str
    library: str
    version: str
    source_url: str
    section_title: str
    parent_section: str | None = None
    submodule: str | None = None
    fully_qualified_name: str | None = None
    content_type: str
    source_hash: str
    distance: float | None = None
    bm25_score: float | None = None
    hybrid_score: float | None = None
