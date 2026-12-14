from pydantic import BaseModel, Field, HttpUrl


class DocumentationSource(BaseModel):
    library: str
    version: str
    urls: list[HttpUrl | str] = Field(default_factory=list)
    local_files: list[str] = Field(default_factory=list)
    content_type: str = "documentation"


class DocumentChunk(BaseModel):
    chunk_id: str
    text: str
    library: str
    version: str
    source_url: str
    section_title: str
    parent_section: str | None = None
    content_type: str
    source_hash: str
    distance: float | None = None
