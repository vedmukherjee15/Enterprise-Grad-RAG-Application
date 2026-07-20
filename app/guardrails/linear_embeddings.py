import math
from typing import Any, Dict, List, Optional

from nemoguardrails.embeddings.index import EmbeddingsIndex, IndexItem
from nemoguardrails.embeddings.providers import EmbeddingModel, init_embedding_model
from nemoguardrails.rails.llm.config import EmbeddingsCacheConfig


class LinearEmbeddingsIndex(EmbeddingsIndex):
    """
    NeMo embedding search provider that avoids Annoy.

    Annoy is fast, but it is a native extension and currently segfaults in this
    project's macOS/Python 3.12 environment during guardrail intent matching.
    The guardrail index is tiny, so a pure-Python cosine scan is sufficient.
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        embedding_engine: str = "openai",
        embedding_parameters: Optional[Dict[str, Any]] = None,
        search_threshold: float = float("inf"),
        cache_config: Optional[EmbeddingsCacheConfig | Dict[str, Any]] = None,
    ):
        self.embedding_model = embedding_model
        self.embedding_engine = embedding_engine
        self.embedding_parameters = embedding_parameters or {}
        self.search_threshold = search_threshold
        self._items: List[IndexItem] = []
        self._embeddings: List[List[float]] = []
        self._model: EmbeddingModel | None = None

        if isinstance(cache_config, dict):
            self._cache_config = EmbeddingsCacheConfig(**cache_config)
        else:
            self._cache_config = cache_config or EmbeddingsCacheConfig()

    @property
    def embedding_size(self) -> int:
        return len(self._embeddings[0]) if self._embeddings else 0

    @property
    def cache_config(self) -> EmbeddingsCacheConfig:
        return self._cache_config

    def _init_model(self) -> None:
        if self._model is None:
            self._model = init_embedding_model(
                embedding_model=self.embedding_model,
                embedding_engine=self.embedding_engine,
                embedding_params=self.embedding_parameters,
            )

    async def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        self._init_model()
        if self._model is None:
            raise RuntimeError("Embedding model was not initialized.")
        return await self._model.encode_async(texts)

    async def add_item(self, item: IndexItem) -> None:
        await self.add_items([item])

    async def add_items(self, items: List[IndexItem]) -> None:
        self._items.extend(items)
        self._embeddings.extend(await self._get_embeddings([item.text for item in items]))

    async def build(self) -> None:
        return None

    async def search(
        self,
        text: str,
        max_results: int = 20,
        threshold: Optional[float] = None,
    ) -> List[IndexItem]:
        if not self._items:
            return []

        query_embedding = (await self._get_embeddings([text]))[0]
        min_score = self.search_threshold if threshold is None else threshold

        scored = []
        for idx, embedding in enumerate(self._embeddings):
            score = self._cosine_similarity(query_embedding, embedding)
            if min_score == float("inf") or score >= min_score:
                scored.append((score, idx))

        scored.sort(reverse=True)
        return [self._items[idx] for _, idx in scored[:max_results]]

    @staticmethod
    def _cosine_similarity(left: List[float], right: List[float]) -> float:
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(a * a for a in left))
        right_norm = math.sqrt(sum(b * b for b in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot / (left_norm * right_norm)
