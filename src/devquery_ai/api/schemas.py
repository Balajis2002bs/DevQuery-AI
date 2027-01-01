from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=4000)
    library: str | None = Field(default=None, max_length=100)
    sub_library: str | None = Field(default=None, max_length=150)
    version: str | None = Field(default=None, max_length=100)
    top_k: int | None = Field(default=None, ge=1, le=20)
    conversation_id: str | None = Field(default=None, max_length=200)

    @field_validator("library", "sub_library", "version", "conversation_id")
    @classmethod
    def validate_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class SourceCitation(BaseModel):
    library: str
    version: str
    section_title: str
    source_url: str
    content_type: str
    chunk_id: str
    distance: float | None = None
    bm25_score: float | None = None
    hybrid_score: float | None = None


class SourceResponse(BaseModel):
    library: str
    version: str
    content_type: str = "documentation"
    sub_libraries: list[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
    citations: list[SourceCitation] = Field(default_factory=list)
    context: list[SourceCitation] = Field(default_factory=list)
    trace: list[SourceCitation] = Field(default_factory=list)
    library: str | None = None
    sub_library: str | None = None
    version: str | None = None
    conversation_id: str | None = None
    error_type: str | None = None


class IngestRequest(BaseModel):
    library: str | None = Field(default=None, max_length=100)

    @field_validator("library")
    @classmethod
    def validate_library(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class IngestResponse(BaseModel):
    status: str
    library: str | None = None
    version: str | None = None
    chunk_count: int = 0
    indexed_count: int = 0
    message: str


class IngestionStatusResponse(BaseModel):
    status: str
    indexed_chunks: int
    sources_configured: int
    sources_indexed: int
    source_count: int = 0
    configured_sources: int = 0
    indexed_sources: int = 0
