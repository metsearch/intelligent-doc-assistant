from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    APP_NAME: str = "RAG Document Assistant"
    APP_ENV: str = "development"
    DEBUG: bool = True

    LOG_LEVEL: str = "INFO"
    LOG_DIR: Path = Path("logs")

    DATA_DIR: Path = Path("data/documents")

    TOKENIZER_MODEL_NAME: str = "BAAI/bge-m3"

    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str | None = None

    OPENAI_API_KEY: str | None = None
    LLM_MODEL_NAME: str = "gpt-4o-mini"

    COHERE_API_KEY: str | None = None
    RERANK_MODEL_NAME: str = "rerank-v5.0-fast"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()