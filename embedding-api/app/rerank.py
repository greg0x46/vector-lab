from typing import Any, Dict, List

try:
    from sentence_transformers import CrossEncoder
except Exception:  # pragma: no cover - optional dependency path
    CrossEncoder = None


class Reranker:
    def __init__(self, enabled: bool, model_name: str):
        self.enabled = enabled
        self.model_name = model_name
        self.model = None
        if self.enabled:
            if CrossEncoder is None:
                raise RuntimeError("sentence-transformers is required for reranking")
            self.model = CrossEncoder(model_name)

    def rerank(self, query: str, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.enabled or not items:
            return items
        pairs = [(query, item["text"]) for item in items]
        scores = self.model.predict(pairs)
        for item, score in zip(items, scores):
            item["rerank_score"] = float(score)
        items.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
        return items
