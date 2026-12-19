
from pydantic import BaseModel, Field

from app.retrieval.schemas import RetrievedChunk


class AssembledContext(BaseModel):
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    context: str
    token_count: int


class GenerationResult(BaseModel):
    question: str
    answer: str
    context: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    token_count: int
