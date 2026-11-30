"""Application settings, loaded from environment variables or a .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration in one place, with sensible local defaults."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Document RAG API"

    # Vector store
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "document_chunks"

    # Chat memory
    redis_url: str = "redis://localhost:6379/0"
    chat_history_max_turns: int = 10
    chat_history_ttl_seconds: int = 86_400

    # Metadata store
    database_url: str = "sqlite:///./rag.db"

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # Chunking defaults
    chunk_size_words: int = 300
    chunk_overlap_words: int = 50

    # Retrieval
    top_k: int = 4

    # LLM (provider chosen at runtime; no SDK, plain HTTP)
    llm_provider: str = "groq"
    llm_api_key: str = ""
    llm_model: str = "llama-3.3-70b-versatile"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so the .env file is read once."""
    return Settings()
