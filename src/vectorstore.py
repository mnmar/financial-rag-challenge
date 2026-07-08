"""Build and query the treasury_baseline and treasury_engineered ChromaDB collections."""
import os

# Must be set before torch is imported (transitively, via chromadb -> sentence-transformers).
# Uncapped, torch spins up one BLAS thread per logical core; on a high-core-count
# machine that causes thread contention that makes embedding SLOWER, not faster --
# an uncapped run was still not done embedding ~18K chunks after 20+ minutes and had
# to be killed, versus ~10 minutes capped at 4 threads.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path
from typing import Iterable, Optional

import chromadb
import torch
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

torch.set_num_threads(4)

from src.chunking import EMBEDDING_MODEL, Chunk

PERSIST_DIR = Path(__file__).resolve().parent.parent / ".chroma"

_embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)


def get_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(PERSIST_DIR))


def _chunk_metadata(chunk: Chunk) -> dict:
    meta = {"source_file": chunk.source_file, "chunk_index": chunk.chunk_index}
    if chunk.year is not None:
        meta["year"] = chunk.year
    if chunk.month is not None:
        meta["month"] = chunk.month
    return meta


def build_collection(client: chromadb.ClientAPI, name: str, chunks: list[Chunk], batch_size: int = 256):
    """(Re)build a collection from scratch with the given chunks."""
    try:
        client.delete_collection(name)
    except Exception:
        pass
    collection = client.create_collection(name=name, embedding_function=_embedding_fn)

    ids = [f"{c.source_file}::{c.chunk_index}" for c in chunks]
    documents = [c.text for c in chunks]
    metadatas = [_chunk_metadata(c) for c in chunks]

    for i in range(0, len(ids), batch_size):
        collection.add(
            ids=ids[i:i + batch_size],
            documents=documents[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size],
        )
    return collection


def _format_results(res) -> list[dict]:
    if not res["ids"][0]:
        return []
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "text": doc,
            "source_file": meta.get("source_file"),
            "year": meta.get("year"),
            "month": meta.get("month"),
            "distance": dist,
        })
    return hits


def query_baseline(collection, question: str, top_k: int = 5) -> list[dict]:
    """Plain top-k similarity search, no metadata filter."""
    res = collection.query(query_texts=[question], n_results=top_k)
    return _format_results(res)


def query_engineered(collection, question: str, years: Optional[Iterable[int]] = None, top_k: int = 5) -> list[dict]:
    """Top-k similarity search filtered to the given years; falls back to unfiltered
    search if no years were extracted from the question, or if the filter matches
    nothing (e.g. the question cites a year outside our ingested corpus) -- an
    empty-result filter should never make Engineered worse than Baseline."""
    years = list(years) if years else []
    if years:
        where = {"year": {"$in": years}} if len(years) > 1 else {"year": years[0]}
        res = collection.query(query_texts=[question], n_results=top_k, where=where)
        if res["ids"][0]:
            return _format_results(res)

    res = collection.query(query_texts=[question], n_results=top_k)
    return _format_results(res)
