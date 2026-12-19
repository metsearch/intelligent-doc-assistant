from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    id: str
    text: str
    source: str
    page: int | None = None
    document_type: str | None = None
    score: float
    metadata: dict[str, object] = Field(default_factory=dict)