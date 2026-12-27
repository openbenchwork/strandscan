"""Read-only graph readers for supported HNSW engines."""

from __future__ import annotations

from pathlib import Path

from ..graph import GraphFormatError, HnswGraph
from .faiss_reader import read_faiss_file, read_faiss_index
from .hnsw_reader import (
    chroma_is_settled,
    find_chroma_segment_dirs,
    read_chroma_dir,
    read_chroma_store,
    read_hnswlib_bytes,
    read_hnswlib_file,
)
from .pgvector_reader import read_pgvector_bytes, read_pgvector_file

__all__ = [
    "GraphFormatError",
    "HnswGraph",
    "chroma_is_settled",
    "find_chroma_segment_dirs",
    "read_chroma_dir",
    "read_chroma_store",
    "read_faiss_file",
    "read_faiss_index",
    "read_hnswlib_bytes",
    "read_hnswlib_file",
    "read_pgvector_bytes",
    "read_pgvector_file",
    "read_index",
]


def read_index(engine: str, path: str | Path) -> HnswGraph:
    """Dispatch to the reader for ``engine`` (faiss, hnswlib, chroma, pgvector)."""
    key = engine.lower()
    if key == "faiss":
        return read_faiss_file(path)
    if key == "hnswlib":
        return read_hnswlib_file(path)
    if key == "chroma":
        p = Path(path)
        if (p / "header.bin").is_file():
            return read_chroma_dir(p)
        return read_chroma_store(p)
    if key == "pgvector":
        return read_pgvector_file(path)
    raise GraphFormatError(f"unsupported engine {engine!r}")
