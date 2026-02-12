"""Product categorizer using embedding similarity."""

from categorizer.classifier import EmbeddingSimilarityClassifier
from categorizer.data import load_categories, load_products, serialize_category, serialize_product

__all__ = [
    "EmbeddingSimilarityClassifier",
    "load_categories",
    "load_products",
    "serialize_category",
    "serialize_product",
]
