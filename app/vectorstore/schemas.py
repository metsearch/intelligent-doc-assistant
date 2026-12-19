from uuid import UUID

from pydantic import BaseModel, Field


class VectorPayload(BaseModel):
    text: str
    source: str

    page: int | None = None
    document_type: str | None = None

    metadata: dict[str, object] = Field(default_factory=dict)

class VectorPoint(BaseModel):
    id: UUID
    dense: list[float]
    colbert: list[list[float]] | None = None
    sparse: dict[int, float] | None = None
    payload: VectorPayload