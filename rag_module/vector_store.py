"""
ChromaDB vector store for the incident log.
Each CSV row becomes one sentence, embedded for semantic search.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions

# A writable folder: /tmp on Hugging Face Spaces, the system temp folder elsewhere.
CHROMA_PATH = os.getenv("CHROMA_PATH", os.path.join(tempfile.gettempdir(), "chroma_db"))
COLLECTION_NAME = "parking_incidents"
EMBED_MODEL = "all-MiniLM-L6-v2"  # small local embedding model
CSV_PATH = "data/incidents.csv"

_collection = None


def _get_collection():
    global _collection
    if _collection is None:
        os.makedirs(CHROMA_PATH, exist_ok=True)
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
        _collection = client.get_or_create_collection(name=COLLECTION_NAME, embedding_function=ef)
    return _collection


def row_to_text(row: dict | pd.Series) -> str:
    """One incident as a plain sentence for embedding."""
    notes = row.get("notes", "")
    notes = "" if pd.isna(notes) else notes
    return (f"At {row['timestamp']}, a {row['vehicle_class']} with plate {row['plate']} "
            f"was detected at zone {row['zone']}. Status: {row['status']}. Notes: {notes or 'none'}.")


def _meta(row) -> dict:
    return {k: ("" if pd.isna(v) else str(v)) for k, v in dict(row).items()}


def ingest_incident(row: dict):
    """Add (or update) one incident."""
    _get_collection().upsert(documents=[row_to_text(row)], ids=[str(row["id"])], metadatas=[_meta(row)])


def rebuild_from_csv(csv_path: str = CSV_PATH) -> int:
    """Re-embed the whole CSV. Returns the number of incidents indexed."""
    if not Path(csv_path).exists():
        return 0
    df = pd.read_csv(csv_path)
    if df.empty:
        return 0
    col = _get_collection()
    existing = col.get()
    if existing["ids"]:
        col.delete(ids=existing["ids"])
    col.add(documents=[row_to_text(r) for _, r in df.iterrows()],
            ids=[str(i) for i in df["id"]],
            metadatas=[_meta(r) for _, r in df.iterrows()])
    return len(df)


def ensure_index(csv_path: str = CSV_PATH) -> int:
    """Build the index on first start (the store lives in a temp folder)."""
    n_csv = len(pd.read_csv(csv_path)) if Path(csv_path).exists() else 0
    if _get_collection().count() != n_csv:
        return rebuild_from_csv(csv_path)
    return n_csv


def count() -> int:
    return _get_collection().count()


def query_store(query: str, n_results: int = 5) -> list[dict]:
    """Semantic search: metadata of the top-n matching incidents."""
    col = _get_collection()
    count = col.count()
    if count == 0:
        return []
    results = col.query(query_texts=[query], n_results=min(n_results, count))
    return results["metadatas"][0] if results["metadatas"] else []
