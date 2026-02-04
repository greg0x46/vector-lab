from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    collection: str
    embedding_dim: int
    embed_model: str
    rerank_enabled: bool
    rerank_model: str
    chunk_size: int
    chunk_overlap: int


class EmbedRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1)


class EmbedResponse(BaseModel):
    dim: int
    vectors: List[List[float]]


class IngestTextRequest(BaseModel):
    doc_id: str
    text: str
    metadata: Optional[Dict[str, Any]] = None


class IngestResponse(BaseModel):
    doc_id: str
    chunks: int


class SearchRequest(BaseModel):
    query: str
    top_k: int = 10
    filter: Optional[Dict[str, Any]] = None
    rerank: bool = False


class SearchItem(BaseModel):
    id: int
    score: float
    text: str
    metadata: Dict[str, Any]
    rerank_score: Optional[float] = None


class SearchResponse(BaseModel):
    items: List[SearchItem]


class ScrollRequest(BaseModel):
    limit: int = 20
    scroll_id: Optional[int] = None


class ScrollItem(BaseModel):
    id: int
    payload: Dict[str, Any]


class ScrollResponse(BaseModel):
    items: List[ScrollItem]
    next_scroll_id: Optional[int] = None


class DeletePointsRequest(BaseModel):
    ids: List[int]
