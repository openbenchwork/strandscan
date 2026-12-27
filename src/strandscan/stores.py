"""Small real-engine adapters used by tests and reproducible experiments.

All vector data is synthetic and generated locally.  No network services are
started except an ephemeral pgvector container bound to loopback on an
OS-assigned port.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Iterator

import faiss
import hnswlib
import numpy as np

PGVECTOR_TAG = "pgvector/pgvector:0.8.7-pg18-trixie"
PGVECTOR_DIGEST = (
    "sha256:ab49524d18df7200b74ac9a475e1db6297fc1eb57da4c214c63d10ecc4b754fa"
)
PGVECTOR_IMAGE = f"{PGVECTOR_TAG}@{PGVECTOR_DIGEST}"
CHROMADB_VERSION = "1.5.9"
FAISS_VERSION = "1.16.1"
HNSWLIB_VERSION = "0.8.0"


def versions() -> dict:
    import chromadb
    import psycopg

    return {
        "python": __import__("sys").version.split()[0],
        "faiss_cpu": faiss.__version__,
        "hnswlib": HNSWLIB_VERSION,
        "chromadb": chromadb.__version__,
        "psycopg": psycopg.__version__,
        "numpy": np.__version__,
        "pgvector_image": PGVECTOR_TAG,
        "pgvector_image_digest": PGVECTOR_DIGEST,
        "pgvector_extension": "0.8.7",
        "postgres": "18.7",
    }


# ---------------------------------------------------------------------------
# FAISS


def build_faiss(
    vectors: np.ndarray,
    *,
    M: int = 16,
    ef_construction: int = 64,
) -> faiss.IndexHNSWFlat:
    vecs = np.ascontiguousarray(vectors, dtype=np.float32)
    idx = faiss.IndexHNSWFlat(int(vecs.shape[1]), int(M), faiss.METRIC_L2)
    idx.hnsw.efConstruction = int(ef_construction)
    idx.add(vecs)
    return idx


def faiss_self_search(
    index: faiss.IndexHNSWFlat,
    queries: np.ndarray,
    *,
    k: int,
    ef: int | None = None,
) -> np.ndarray:
    """Return the (n_queries, k) array of returned labels (-1 for empty slots)."""
    q = np.ascontiguousarray(queries, dtype=np.float32)
    index.hnsw.efSearch = int(ef if ef is not None else max(k, 16))
    _, labels = index.search(q, int(k))
    return labels


# ---------------------------------------------------------------------------
# hnswlib


def build_hnswlib(
    vectors: np.ndarray,
    *,
    ids: list[int] | None = None,
    M: int = 16,
    ef_construction: int = 100,
    random_seed: int = 1,
    num_threads: int = 1,
) -> hnswlib.Index:
    vecs = np.ascontiguousarray(vectors, dtype=np.float32)
    idx = hnswlib.Index(space="l2", dim=int(vecs.shape[1]))
    idx.init_index(
        max_elements=len(vecs),
        M=int(M),
        ef_construction=int(ef_construction),
        random_seed=int(random_seed),
    )
    if ids is None:
        ids = list(range(len(vecs)))
    idx.add_items(
        vecs, ids=np.asarray(ids, dtype=np.int64), num_threads=int(num_threads)
    )
    return idx


def hnswlib_self_search(
    index: hnswlib.Index,
    queries: np.ndarray,
    *,
    k: int,
    ef: int,
) -> list[set[int]]:
    """Return returned-label sets at exhaustive width, tolerating ragged results.

    hnswlib's Python binding raises when a query has fewer than ``k`` reachable
    live results.  In that case we find each query's largest feasible k by
    binary search, which yields that query's full reachable result set.
    """
    q = np.ascontiguousarray(queries, dtype=np.float32)
    index.set_ef(int(ef))
    k = int(k)
    try:
        labels, _ = index.knn_query(q, k=k)
        if labels.ndim == 1:
            labels = labels.reshape(1, -1)
        return [{int(x) for x in row if int(x) >= 0} for row in labels]
    except RuntimeError:
        out: list[set[int]] = []
        for row in q:
            lo, hi = 1, k
            best: set[int] = set()
            while lo <= hi:
                mid = (lo + hi) // 2
                try:
                    labels, _ = index.knn_query(row.reshape(1, -1), k=mid)
                    best = {int(x) for x in labels[0] if int(x) >= 0}
                    lo = mid + 1
                except RuntimeError:
                    hi = mid - 1
            out.append(best)
        return out


def save_hnswlib(index: hnswlib.Index, path: str | Path) -> None:
    index.save_index(str(path))


# ---------------------------------------------------------------------------
# Chroma


@contextlib.contextmanager
def open_chroma_store(
    root: str | Path,
    *,
    collection_name: str = "coll",
    metadata: dict | None = None,
    create: bool = False,
) -> Iterator[tuple[object, object]]:
    """Open a real Chroma 1.5.9 PersistentClient and close it cleanly."""
    from chromadb import PersistentClient

    path = str(root)
    with PersistentClient(path=path) as client:
        if create:
            collection = client.get_or_create_collection(
                collection_name, metadata=metadata or {}
            )
        else:
            collection = client.get_collection(collection_name)
        try:
            yield client, collection
        finally:
            pass


def chroma_self_search(
    collection,
    live_ids: list[str],
    embeddings: np.ndarray,
    *,
    n_results: int | None = None,
    batch_size: int = 200,
) -> list[set[str]]:
    """Run own-vector self-search for every live row; returns returned ID sets."""
    embs = np.ascontiguousarray(embeddings, dtype=np.float32)
    k = int(n_results if n_results is not None else len(live_ids))
    returned: list[set[str]] = []
    for start in range(0, len(live_ids), batch_size):
        chunk = embs[start : start + batch_size]
        res = collection.query(query_embeddings=chunk, n_results=k, include=[])
        for ids in res["ids"]:
            returned.append(set(ids))
    return returned


# ---------------------------------------------------------------------------
# pgvector via ephemeral loopback container


class PgVectorContainer:
    """Ephemeral pgvector container, pinned by digest, loopback-only."""

    def __init__(self, *, image: str = PGVECTOR_IMAGE) -> None:
        self.image = image
        stamp = int(time.time() * 1000) % 10_000_000
        self.name = f"strandscan-pg-{stamp}-{os.getpid()}"
        self.port: int | None = None
        self._started = False

    def start(self) -> "PgVectorContainer":
        subprocess.run(
            ["docker", "rm", "-f", self.name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        cmd = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            self.name,
            "--memory",
            "1g",
            "--shm-size",
            "256m",
            "--publish",
            "127.0.0.1::5432",
            "-e",
            "POSTGRES_HOST_AUTH_METHOD=trust",
            "-e",
            "POSTGRES_DB=strandscan",
            self.image,
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
        self._started = True
        # Wait for readiness via pg_isready inside the container.
        deadline = time.time() + 60
        while time.time() < deadline:
            probe = subprocess.run(
                [
                    "docker",
                    "exec",
                    self.name,
                    "pg_isready",
                    "-U",
                    "postgres",
                    "-d",
                    "strandscan",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if probe.returncode == 0:
                break
            time.sleep(0.25)
        else:
            self.stop()
            raise RuntimeError("pgvector container did not become ready")
        port_output = subprocess.run(
            ["docker", "port", self.name, "5432/tcp"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        # Output like 127.0.0.1:32768
        host, port = port_output.rsplit(":", 1)
        if host not in ("127.0.0.1", "0.0.0.0", "[::]"):
            raise RuntimeError(f"unexpected published host {host!r}")
        if host != "127.0.0.1":
            # Docker prints 0.0.0.0 only if bound broadly; we always bind loopback.
            raise RuntimeError(f"container published on non-loopback address {host}")
        self.port = int(port)
        try:
            self._init_extension()
        except Exception:
            self.stop()
            raise
        return self

    def _init_extension(self) -> None:
        import psycopg

        deadline = time.time() + 45
        last_error: Exception | None = None
        while time.time() < deadline:
            try:
                with psycopg.connect(
                    host="127.0.0.1",
                    port=self.port,
                    user="postgres",
                    dbname="strandscan",
                    autocommit=True,
                    connect_timeout=3,
                ) as conn:
                    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                    ext = conn.execute(
                        "SELECT extversion FROM pg_extension WHERE extname='vector'"
                    ).fetchone()[0]
                    if ext != "0.8.7":
                        raise RuntimeError(f"expected pgvector 0.8.7, got {ext}")
                    return
            except Exception as exc:  # container init server may still be cycling
                last_error = exc
                time.sleep(0.4)
        raise RuntimeError(f"pgvector container not ready: {last_error}")

    def connect(self):
        import psycopg

        return psycopg.connect(
            host="127.0.0.1",
            port=self.port,
            user="postgres",
            dbname="strandscan",
            autocommit=True,
        )

    def stop(self) -> None:
        if self._started:
            subprocess.run(
                ["docker", "rm", "-f", self.name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=60,
            )
            self._started = False

    def __enter__(self) -> "PgVectorContainer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def pg_checkpoint(conn) -> None:
    conn.execute("CHECKPOINT")


def pg_read_index_bytes(conn, index_name: str) -> bytes:
    """Read the main-fork image of an index after the caller has checkpointed."""
    row = conn.execute(
        "SELECT pg_relation_filepath(%s)", (index_name,)
    ).fetchone()
    path = row[0]
    data = conn.execute("SELECT pg_read_binary_file(%s)", (path,)).fetchone()[0]
    return bytes(data)


def pg_index_versions(conn) -> dict:
    ext = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname='vector'"
    ).fetchone()[0]
    pg = conn.execute("SELECT version()").fetchone()[0]
    return {"pgvector": ext, "postgres": pg}


def write_json(path: str | Path, obj: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)


def copy_tree(src: str | Path, dst: str | Path) -> None:
    dst = Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
