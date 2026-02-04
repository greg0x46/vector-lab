from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    qdrant_url: str = "http://qdrant:6333"
    collection: str = "docs"
    embed_model: str = "intfloat/multilingual-e5-base"
    rerank_enabled: bool = False
    rerank_model: str = "BAAI/bge-reranker-base"
    chunk_size: int = 600
    chunk_overlap: int = 120
    max_batch: int = 64

    class Config:
        env_prefix = ""
        case_sensitive = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
