import json
import logging
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from qdrant_client.http import models as qmodels

from .chunking import chunk_text
from .embeddings import EmbeddingModel
from .pdf_ingest import extract_pdf_text
from .qdrant_store import QdrantStore
from .rerank import Reranker
from .schemas import (
    DeletePointsRequest,
    EmbedRequest,
    EmbedResponse,
    HealthResponse,
    IngestResponse,
    IngestTextRequest,
    SearchRequest,
    SearchResponse,
    ScrollRequest,
    ScrollResponse,
)
from .settings import get_settings


logger = logging.getLogger("embedding_api")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

settings = get_settings()
app = FastAPI(title="Vector Lab Embedding API", version="1.0")

embedder = EmbeddingModel(settings.embed_model)
store = QdrantStore(settings.qdrant_url, settings.collection)
reranker = Reranker(settings.rerank_enabled, settings.rerank_model)


@app.on_event("startup")
def on_startup() -> None:
    store.ensure_collection(embedder.dim())
    logger.info("Collection '%s' ready", settings.collection)


def _build_filter(filter_dict: Optional[Dict[str, Any]]) -> Optional[qmodels.Filter]:
    if not filter_dict:
        return None
    must = []
    for key, value in filter_dict.items():
        must.append(qmodels.FieldCondition(key=key, match=qmodels.MatchValue(value=value)))
    return qmodels.Filter(must=must)


def _batch_iter(items: List[str], size: int) -> List[List[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _new_point_id() -> int:
    # Qdrant supports 64-bit integers, so clamp UUID to 64-bit range.
    return uuid.uuid4().int >> 64


def _payload_with_metadata(base: Dict[str, Any], metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    payload = dict(base)
    meta = metadata or {}
    payload["metadata"] = meta
    for key, value in meta.items():
        if key not in payload:
            payload[key] = value
    return payload


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        collection=settings.collection,
        embedding_dim=embedder.dim(),
        embed_model=settings.embed_model,
        rerank_enabled=settings.rerank_enabled,
        rerank_model=settings.rerank_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest) -> EmbedResponse:
    texts = [t.strip() for t in req.texts if t.strip()]
    if not texts:
        raise HTTPException(status_code=400, detail="texts must not be empty")
    vectors = embedder.embed(texts)
    return EmbedResponse(dim=embedder.dim(), vectors=vectors)


@app.post("/ingest/text", response_model=IngestResponse)
def ingest_text(req: IngestTextRequest) -> IngestResponse:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text must not be empty")

    chunks = chunk_text(req.text, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise HTTPException(status_code=400, detail="no chunks generated")

    texts = [c["text"] for c in chunks]
    vectors: List[List[float]] = []
    for batch in _batch_iter(texts, settings.max_batch):
        vectors.extend(embedder.embed(batch))

    points = []
    for chunk, vector in zip(chunks, vectors):
        payload = _payload_with_metadata(
            {
                "doc_id": req.doc_id,
                "chunk_id": f"{req.doc_id}-{chunk['chunk_index']}",
                "text": chunk["text"],
                "chunk_index": chunk["chunk_index"],
                "start_offset": chunk["start_offset"],
                "end_offset": chunk["end_offset"],
            },
            req.metadata,
        )
        points.append(
            qmodels.PointStruct(
                id=_new_point_id(),
                vector=vector,
                payload=payload,
            )
        )

    store.upsert_points(points)
    return IngestResponse(doc_id=req.doc_id, chunks=len(points))


@app.post("/ingest/pdf", response_model=IngestResponse)
def ingest_pdf(
    file: UploadFile = File(...),
    doc_id: Optional[str] = Form(default=None),
    metadata: Optional[str] = Form(default=None),
) -> IngestResponse:
    contents = file.file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="empty file")

    parsed_metadata: Optional[Dict[str, Any]] = None
    if metadata:
        try:
            parsed_metadata = json.loads(metadata)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="metadata must be valid JSON")

    pages = extract_pdf_text(contents)
    if not any(p["text"] for p in pages):
        raise HTTPException(status_code=400, detail="PDF has no extractable text")

    doc_id = doc_id or str(uuid.uuid4())

    all_points = []
    for page in pages:
        if not page["text"]:
            continue
        page_meta = dict(parsed_metadata or {})
        page_meta["page_number"] = page["page_number"]

        chunks = chunk_text(page["text"], settings.chunk_size, settings.chunk_overlap)
        texts = [c["text"] for c in chunks]
        vectors: List[List[float]] = []
        for batch in _batch_iter(texts, settings.max_batch):
            vectors.extend(embedder.embed(batch))

        for chunk, vector in zip(chunks, vectors):
            payload = _payload_with_metadata(
                {
                    "doc_id": doc_id,
                    "chunk_id": f"{doc_id}-p{page['page_number']}-{chunk['chunk_index']}",
                    "text": chunk["text"],
                    "chunk_index": chunk["chunk_index"],
                    "start_offset": chunk["start_offset"],
                    "end_offset": chunk["end_offset"],
                    "page_number": page["page_number"],
                },
                page_meta,
            )
            all_points.append(
                qmodels.PointStruct(
                    id=_new_point_id(),
                    vector=vector,
                    payload=payload,
                )
            )

    store.upsert_points(all_points)
    return IngestResponse(doc_id=doc_id, chunks=len(all_points))


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query must not be empty")

    query_vector = embedder.embed([req.query.strip()])[0]
    qfilter = _build_filter(req.filter)
    results = store.search(query_vector, req.top_k, qfilter)

    items = []
    for result in results:
        payload = result.payload or {}
        items.append(
            {
                "id": int(result.id),
                "score": float(result.score),
                "text": payload.get("text", ""),
                "metadata": payload.get("metadata", {}),
            }
        )

    if req.rerank and settings.rerank_enabled:
        items = reranker.rerank(req.query, items)

    return SearchResponse(items=items)


@app.post("/scroll", response_model=ScrollResponse)
def scroll(req: ScrollRequest) -> ScrollResponse:
    records, next_offset = store.scroll(req.limit, req.scroll_id)
    items = []
    for rec in records:
        items.append({"id": int(rec.id), "payload": rec.payload or {}})
    return ScrollResponse(items=items, next_scroll_id=next_offset)


@app.delete("/points")
def delete_points(req: DeletePointsRequest) -> Dict[str, Any]:
    if not req.ids:
        raise HTTPException(status_code=400, detail="ids must not be empty")
    store.delete_points(req.ids)
    return {"status": "ok", "deleted": len(req.ids)}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> Dict[str, Any]:
    qfilter = _build_filter({"doc_id": doc_id})
    if not qfilter:
        raise HTTPException(status_code=400, detail="invalid doc_id")
    store.delete_by_filter(qfilter)
    return {"status": "ok", "doc_id": doc_id}


@app.post("/reset_collection")
def reset_collection() -> Dict[str, Any]:
    store.reset_collection(embedder.dim())
    return {"status": "ok", "collection": settings.collection}
