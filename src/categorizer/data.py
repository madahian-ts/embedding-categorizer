"""Data loading and text serialization for products and categories."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd

from categorizer.config import CATEGORIES_PATH, PRODUCTS_PATH

# ---------------------------------------------------------------------------
# Category helpers
# ---------------------------------------------------------------------------

Category = dict[str, Any]  # {"code": int, "path": str, "definition": str}


def load_categories(path: Path = CATEGORIES_PATH) -> list[Category]:
    """Load the category taxonomy from a JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def serialize_category(category: Category) -> str:
    """Convert a category dict into a text string suitable for embedding.

    Combines the human-readable path with the full definition so the
    embedding captures both the label and the semantic boundary of the
    category (what it includes *and* excludes).
    """
    return f"Product category: {category['path']}. {category['definition']}"


# ---------------------------------------------------------------------------
# Product helpers
# ---------------------------------------------------------------------------

Product = dict[str, Any]


def load_products(path: Path = PRODUCTS_PATH) -> pd.DataFrame:
    """Load the product catalogue from a CSV file."""
    df = pd.read_csv(path, dtype=str)
    # Normalize NaN / empty strings to None for consistent checks
    df = df.where(df.notna(), None)
    df = df.where(df != "", None)
    return df


def _extract_url_context(url: str | None) -> str | None:
    """Extract human-readable contextual tokens from a product URL.

    Strategy:
    - Take the domain name (strip common prefixes like www/shop).
    - Take meaningful path segments (skip IDs, hashes, short tokens).

    Examples
    --------
    >>> _extract_url_context("https://shop.privatesportshop.fr/nutrition-sportive/123.html")
    'privatesportshop, nutrition-sportive'
    >>> _extract_url_context("https://www.atp-autoteile.de/de/product/3685867-elring")
    'atp-autoteile, product, elring'
    """
    if not url:
        return None

    try:
        parsed = urlparse(url)
    except Exception:
        return None

    tokens: list[str] = []

    # --- Domain ---
    domain = parsed.hostname or ""
    # Remove common prefixes and TLD, keep the meaningful part
    domain_parts = domain.split(".")
    meaningful_domain = [
        p
        for p in domain_parts
        if p not in ("www", "shop", "com", "de", "fr", "nl", "es", "pl", "co", "uk", "eu", "org", "net", "io")
    ]
    if meaningful_domain:
        tokens.append(meaningful_domain[0])

    # --- Path segments ---
    path_segments = [seg for seg in parsed.path.strip("/").split("/") if seg]
    for seg in path_segments:
        # Remove file extensions
        seg = re.sub(r"\.\w{2,4}$", "", seg)
        # Skip purely numeric or very short segments (likely IDs)
        if re.fullmatch(r"[\d\-]+", seg) or len(seg) <= 2:
            continue
        # Skip segments that look like product IDs / hashes
        if re.fullmatch(r"[a-f0-9\-]{20,}", seg):
            continue
        # Skip common URL boilerplate
        if seg.lower() in ("products", "product", "p", "article", "item", "a"):
            continue
        tokens.append(seg)

    if not tokens:
        return None

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for t in tokens:
        t_lower = t.lower()
        if t_lower not in seen:
            seen.add(t_lower)
            unique.append(t)

    return ", ".join(unique[:4])  # cap at 4 tokens to avoid noise


def serialize_product(product: dict[str, Any] | pd.Series) -> str:
    """Convert product metadata into a text string suitable for embedding.

    Gracefully handles missing fields — only includes what is available.
    The serialization order is intentional: name carries the most signal,
    followed by brand, then URL-derived context.  GTIN is included as-is
    since the embedding model may have seen barcode-to-product mappings in
    its training data.
    """
    parts: list[str] = []

    name = product.get("name")
    if name:
        parts.append(f"Product: {name}")

    brand = product.get("brand")
    if brand:
        parts.append(f"Brand: {brand}")

    gtin = product.get("gtin")
    if gtin:
        parts.append(f"GTIN: {gtin}")

    url_context = _extract_url_context(product.get("url"))
    if url_context:
        parts.append(f"Source: {url_context}")

    return ". ".join(parts) if parts else ""
