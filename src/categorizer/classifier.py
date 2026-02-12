"""Embedding similarity classifier for product categorization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from categorizer.config import CATEGORIES_PATH, DEFAULT_TOP_K
from categorizer.data import Category, load_categories, serialize_category, serialize_product
from categorizer.embeddings import EmbeddingClient


@dataclass
class CategoryMatch:
    """A single category prediction with its similarity score."""

    code: int
    path: str
    definition: str
    score: float

    def __repr__(self) -> str:
        return f"CategoryMatch(path={self.path!r}, score={self.score:.4f})"


class EmbeddingSimilarityClassifier:
    """Classify products into categories using embedding cosine similarity.

    Usage
    -----
    >>> classifier = EmbeddingSimilarityClassifier()
    >>> matches = classifier.classify({"name": "Nike Air Max 90", "brand": "Nike"})
    >>> matches[0].path
    'Footwear'
    """

    def __init__(
        self,
        categories_path: Path = CATEGORIES_PATH,
        embedding_client: EmbeddingClient | None = None,
        serializer: callable = serialize_product,
    ) -> None:
        self.categories: list[Category] = load_categories(categories_path)
        self._client = embedding_client or EmbeddingClient()
        self._serializer = serializer

        # Pre-compute and cache category embeddings
        cat_texts = [serialize_category(c) for c in self.categories]
        self._category_embeddings = self._client.embed_texts(
            cat_texts,
            cache_key="categories",
        )

    # ------------------------------------------------------------------
    # Single-product classification
    # ------------------------------------------------------------------

    def classify(
        self,
        product: dict[str, Any] | pd.Series,
        *,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[CategoryMatch]:
        """Classify a single product and return the top-K category matches.

        Parameters
        ----------
        product:
            A dict or pandas Series with at least a ``name`` key.
        top_k:
            Number of top matches to return.
        """
        text = self._serializer(product)
        product_emb = self._client.embed_texts([text])  # (1, D)
        return self._rank(product_emb, top_k=top_k)[0]

    # ------------------------------------------------------------------
    # Batch classification
    # ------------------------------------------------------------------

    def classify_batch(
        self,
        products: list[dict[str, Any]] | pd.DataFrame,
        *,
        top_k: int = DEFAULT_TOP_K,
        cache_key: str | None = None,
        show_progress: bool = False,
    ) -> list[list[CategoryMatch]]:
        """Classify a batch of products.

        Parameters
        ----------
        products:
            A list of dicts or a DataFrame.  Each row must have at least
            a ``name`` field.
        top_k:
            Number of top matches per product.
        cache_key:
            If provided, product embeddings will be cached under this key.
        show_progress:
            Show a progress bar during embedding.
        """
        if isinstance(products, pd.DataFrame):
            product_list = [row.to_dict() for _, row in products.iterrows()]
        else:
            product_list = products

        texts = [self._serializer(p) for p in product_list]
        product_embs = self._client.embed_texts(
            texts,
            cache_key=cache_key,
            show_progress=show_progress,
        )
        return self._rank(product_embs, top_k=top_k)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _rank(
        self,
        product_embeddings: np.ndarray,
        *,
        top_k: int,
    ) -> list[list[CategoryMatch]]:
        """Rank categories for each product embedding by cosine similarity."""
        # (N_products, N_categories)
        sim_matrix = cosine_similarity(product_embeddings, self._category_embeddings)

        results: list[list[CategoryMatch]] = []
        for sim_scores in sim_matrix:
            top_indices = np.argsort(sim_scores)[::-1][:top_k]
            matches = [
                CategoryMatch(
                    code=self.categories[idx]["code"],
                    path=self.categories[idx]["path"],
                    definition=self.categories[idx]["definition"],
                    score=float(sim_scores[idx]),
                )
                for idx in top_indices
            ]
            results.append(matches)

        return results
