"""Live tests building and reading small real FAISS, hnswlib and Chroma indexes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from strandscan import analyze_graph, strongly_connected
from strandscan.readers import read_chroma_store, read_faiss_index, read_hnswlib_file
from strandscan.stores import (
    build_faiss,
    build_hnswlib,
    open_chroma_store,
    save_hnswlib,
)

pytestmark = pytest.mark.live


def test_faiss_build_read_audit() -> None:
    rng = np.random.default_rng(1)
    embs = rng.normal(size=(24, 8)).astype(np.float32)
    graph = read_faiss_index(build_faiss(embs, M=8, ef_construction=64))
    audit = analyze_graph(graph)
    assert audit.n_live_rows == 24
    assert audit.finding_count == 0
    assert strongly_connected(graph) is True


def test_hnswlib_build_save_read_audit(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    embs = rng.normal(size=(28, 8)).astype(np.float32)
    lib = build_hnswlib(embs, M=8, ef_construction=64, random_seed=5, num_threads=1)
    path = tmp_path / "index.bin"
    save_hnswlib(lib, path)
    graph = read_hnswlib_file(path)
    audit = analyze_graph(graph)
    assert audit.n_live_rows == 28
    assert audit.finding_count == 0
    assert strongly_connected(graph) is True


def test_chroma_build_read_audit(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    embs = rng.normal(size=(24, 8)).astype(np.float32)
    store = tmp_path / "chroma"
    metadata = {
        "hnsw:space": "l2",
        "hnsw:M": 8,
        "hnsw:construction_ef": 64,
        "hnsw:sync_threshold": 10,
        "hnsw:batch_size": 10,
        "hnsw:num_threads": 1,
    }
    with open_chroma_store(store, metadata=metadata, create=True) as (_, col):
        col.add(ids=[str(j) for j in range(len(embs))], embeddings=embs)
    graph = read_chroma_store(store)
    audit = analyze_graph(graph)
    assert audit.n_live_rows == 24
    assert audit.finding_count == 0
    assert strongly_connected(graph) is True
