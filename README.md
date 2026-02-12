# Product Categorizer

A **product categorizer** that uses OpenAI embeddings and cosine similarity to map products to the best-matching category. No labeled data or training is required.

## Overview

Products and categories are serialized into descriptive text, embedded into the same vector space using OpenAI's `text-embedding-3-large` (can be replaced by the small variant) model, then categories are ranked by cosine similarity. The classifier uses product metadata (name, brand, URL context, GTIN) and a fixed category taxonomy to assign top-K category matches with confidence scores.

## Prerequisites

- **Python 3.10+**
- **OpenAI API key** (for embeddings)

## Installation

1. **Clone or navigate to the project.**
2. **Create and activate a virtual environment (recommended):**

   ```bash
   python -m venv venv
   source venv/bin/activate   # macOS/Linux
   # or: venv\Scripts\activate  # Windows
   ```
3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```
4. **Configure environment:**

   Copy the example env file and add your OpenAI API key:

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set:

   ```
   OPENAI_API_KEY=sk-your-api-key-here
   ```

   The library uses `python-dotenv`; when running the notebook from `notebooks/`, it loads `.env` from the project root.

## Project Structure

```
categorizer/
├── README.md
├── requirements.txt
├── .env.example
├── .env                    # your API key (create from .env.example)
├── categories.json  	    # category taxonomy (code, path, definition)
├── product.csv             # product catalogue (name, brand, url, gtin, …)
├── cache/                  # cached embeddings (.npy), created at runtime
├── notebooks/
│   └── 01_embedding_classifier.ipynb   # main experiment & evaluation notebook
└── src/
    └── categorizer/
        ├── __init__.py
        ├── config.py       # paths, model name, dimensions, batch size, top-K
        ├── data.py         # load categories/products, serialize to text
        ├── embeddings.py   # OpenAI embedding client, batching, disk cache
        └── classifier.py   # EmbeddingSimilarityClassifier
```

## Data Files

- **`categories.json`** — List of category objects with `code`, `path`, and `definition`. Used to build category embeddings (cached after first run).
- **`product.csv`** — Product catalogue. Must include at least a `name` column; `brand`, `url`, and `gtin` are optional but improve classification. Other columns are ignored by the classifier.

## How to Run

### Option 1: Jupyter Notebook (recommended for exploration)

1. Start Jupyter from the project root so that `notebooks/` is the working directory when you open the notebook:

   ```bash
   cd /path/to/categorizer
   jupyter lab
   ```

   Or run the notebook directly:

   ```bash
   jupyter lab notebooks/01_embedding_classifier.ipynb
   ```
2. Run the cells in order. The first cell adds `src/` to `sys.path` and loads `.env` from the project root. Sections cover:

   - Setup and imports
   - Data exploration (categories and products)
   - Category embedding and optional 2D visualization
   - Single-product classification (qualitative)
   - Batch classification and score distribution
   - Ablation experiments (e.g. name-only vs full metadata)
   - Manual product testing

### Option 2: Use the library in your own code

From the **project root** (so that `src` is on the path, or install the package in development mode):

```python
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parent / ".env")  # if not using notebook

from categorizer import EmbeddingSimilarityClassifier

classifier = EmbeddingSimilarityClassifier()

# Single product
product = {"name": "Nike Air Max 90", "brand": "Nike"}
matches = classifier.classify(product, top_k=3)
for m in matches:
    print(m.path, m.score)

# Batch (e.g. from a DataFrame)
import pandas as pd
from categorizer.data import load_products

df = load_products()
results = classifier.classify_batch(
    df,
    top_k=3,
    cache_key="products_name_only",
    show_progress=True,
)
```

Ensure the process runs with the project root as the current working directory (or that `src` is on `PYTHONPATH`), and that `.env` is loaded so `OPENAI_API_KEY` is set.

## Configuration

Edit `src/categorizer/config.py` to change:

| Setting                  | Default                    | Description                             |
| ------------------------ | -------------------------- | --------------------------------------- |
| `EMBEDDING_MODEL`      | `text-embedding-3-large` | OpenAI embedding model                  |
| `EMBEDDING_DIMENSIONS` | `3072`                   | Output dimension (must match model)     |
| `EMBEDDING_BATCH_SIZE` | `2048`                   | Max inputs per API call                 |
| `DEFAULT_TOP_K`        | `3`                      | Number of top category matches returned |
| `CATEGORIES_PATH`      | `categories.json`        | Path to category JSON                   |
| `PRODUCTS_PATH`        | `product.csv`            | Path to product CSV                     |
| `CACHE_DIR`            | `cache/`                 | Directory for embedding cache files     |

## Caching

- **Category embeddings** are computed once and cached under `cache/` (keyed by content hash). Changing the category file or model invalidates the cache.
- **Product embeddings** can be cached per batch by passing `cache_key` to `classify_batch()`. Same inputs reuse the same cache file.

Cache files are `.npy` arrays. You can delete the `cache/` folder to force recomputation.
