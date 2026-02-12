"""Central configuration for the product categorizer."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT
CACHE_DIR = PROJECT_ROOT / "cache"

CATEGORIES_PATH = DATA_DIR / "categories.json"
PRODUCTS_PATH = DATA_DIR / "product.csv"

# ---------------------------------------------------------------------------
# OpenAI Embedding Model
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "text-embedding-3-large"
EMBEDDING_DIMENSIONS = 3072  # default for text-embedding-3-large (small is 1536)
EMBEDDING_BATCH_SIZE = 2048  # max inputs per API call (OpenAI limit)

# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------
DEFAULT_TOP_K = 3
