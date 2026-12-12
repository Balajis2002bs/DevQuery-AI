from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    library: str | None = None
    version: str | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
