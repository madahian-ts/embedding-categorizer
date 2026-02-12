"""OpenAI embedding client with batching and disk caching."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
from openai import OpenAI
from tqdm import tqdm

from categorizer.config import CACHE_DIR, EMBEDDING_BATCH_SIZE, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class EmbeddingClient:
    """Thin wrapper around the OpenAI embeddings API.

    Handles:
    - Automatic batching of large input lists.
    - Transparent disk caching keyed by a content hash so unchanged
      inputs are never re-embedded.
    """

    def __init__(
        self,
        model: str = EMBEDDING_MODEL,
        dimensions: int = EMBEDDING_DIMENSIONS,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        cache_dir: Path = CACHE_DIR,
    ) -> None:
        self._client = OpenAI()
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_texts(
        self,
        texts: list[str],
        *,
        cache_key: str | None = None,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Embed a list of texts, returning an (N, D) float32 array.

        Parameters
        ----------
        texts:
            The input strings to embed.
        cache_key:
            Optional human-readable prefix for the cache file.  A content
            hash is always appended so stale caches are automatically
            invalidated when the inputs change.
        show_progress:
            Show a ``tqdm`` progress bar over batches.
        """
        if cache_key:
            cached = self._load_cache(texts, cache_key)
            if cached is not None:
                logger.info("Loaded %d embeddings from cache (%s)", len(cached), cache_key)
                return cached

        embeddings = self._embed_batched(texts, show_progress=show_progress)

        if cache_key:
            self._save_cache(texts, embeddings, cache_key)

        return embeddings

    # ------------------------------------------------------------------
    # Batching
    # ------------------------------------------------------------------

    def _embed_batched(
        self,
        texts: list[str],
        *,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Call the API in batches and concatenate results."""
        all_embeddings: list[list[float]] = []
        batches = [texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)]
        iterator = tqdm(batches, desc="Embedding", disable=not show_progress)

        for batch in iterator:
            response = self._client.embeddings.create(
                input=batch,
                model=self.model,
                dimensions=self.dimensions,
            )
            # The API returns embeddings in the same order as the input
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)

        return np.array(all_embeddings, dtype=np.float32)

    # ------------------------------------------------------------------
    # Disk cache
    # ------------------------------------------------------------------

    @staticmethod
    def _content_hash(texts: list[str]) -> str:
        """Deterministic hash of the input texts for cache invalidation."""
        h = hashlib.sha256()
        for t in texts:
            h.update(t.encode("utf-8"))
        return h.hexdigest()[:16]

    def _cache_path(self, texts: list[str], cache_key: str) -> Path:
        content_hash = self._content_hash(texts)
        filename = f"{cache_key}_{self.model}_{content_hash}.npy"
        return self.cache_dir / filename

    def _load_cache(self, texts: list[str], cache_key: str) -> np.ndarray | None:
        path = self._cache_path(texts, cache_key)
        if path.exists():
            arr = np.load(path)
            if arr.shape == (len(texts), self.dimensions):
                return arr
            logger.warning("Cache shape mismatch, will re-embed.")
        return None

    def _save_cache(self, texts: list[str], embeddings: np.ndarray, cache_key: str) -> None:
        path = self._cache_path(texts, cache_key)
        np.save(path, embeddings)
        logger.info("Saved %d embeddings to cache: %s", len(embeddings), path.name)
