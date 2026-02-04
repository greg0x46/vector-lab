from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels


class QdrantStore:
    def __init__(self, url: str, collection: str):
        self.url = url
        self.collection = collection
        self.client = QdrantClient(url=url)

    def ensure_collection(self, dim: int) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists:
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=qmodels.VectorParams(size=dim, distance=qmodels.Distance.COSINE),
        )

    def upsert_points(self, points: Iterable[qmodels.PointStruct]) -> None:
        self.client.upsert(collection_name=self.collection, points=list(points))

    def search(
        self,
        query_vector: List[float],
        top_k: int,
        qfilter: Optional[qmodels.Filter] = None,
    ) -> List[qmodels.ScoredPoint]:
        return self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            limit=top_k,
            query_filter=qfilter,
            with_payload=True,
        )

    def scroll(
        self, limit: int, offset: Optional[Union[int, str]] = None
    ) -> Tuple[List[qmodels.Record], Optional[Union[int, str]]]:
        return self.client.scroll(
            collection_name=self.collection,
            limit=limit,
            offset=offset,
            with_payload=True,
        )

    def delete_points(self, ids: List[int]) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=qmodels.PointIdsList(points=ids),
        )

    def delete_by_filter(self, qfilter: qmodels.Filter) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=qmodels.FilterSelector(filter=qfilter),
        )

    def reset_collection(self, dim: int) -> None:
        self.client.recreate_collection(
            collection_name=self.collection,
            vectors_config=qmodels.VectorParams(size=dim, distance=qmodels.Distance.COSINE),
        )
