"""Read-only graph reader for FAISS HNSW indexes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..graph import GraphFormatError, HnswGraph


def read_faiss_index(index: Any) -> HnswGraph:
    """Extract the HNSW topology from an in-memory FAISS index without mutation."""
    import faiss
    from faiss import vector_to_array

    if not isinstance(index, faiss.IndexHNSW):
        raise GraphFormatError(
            f"expected a FAISS IndexHNSW, got {type(index).__name__}"
        )
    n = int(index.ntotal)
    if n < 0:
        raise GraphFormatError("negative FAISS ntotal")
    if n == 0:
        return HnswGraph(
            engine="faiss",
            n_nodes=0,
            entry=0,
            max_level=-1,
            level0=[],
            deleted=[],
            node_tokens=[],
            meta={"index_type": type(index).__name__, "ntotal": 0},
        )

    h = index.hnsw
    levels_raw = vector_to_array(h.levels).astype("int64")
    offsets = vector_to_array(h.offsets).astype("int64")
    neighbors = vector_to_array(h.neighbors).astype("int64")
    cum = vector_to_array(h.cum_nneighbor_per_level).astype("int64")
    entry = int(h.entry_point)
    max_level = int(h.max_level)

    if len(levels_raw) < n or len(offsets) < n + 1:
        raise GraphFormatError("FAISS levels/offsets arrays shorter than ntotal")
    if len(cum) < 2:
        raise GraphFormatError("FAISS cum_nneighbor_per_level is unexpectedly short")
    if not (0 <= entry < n):
        raise GraphFormatError(f"FAISS entry_point {entry} out of range")
    if max_level < 0:
        raise GraphFormatError("FAISS max_level is negative")

    level0_width = int(cum[1] - cum[0])
    if level0_width <= 0:
        raise GraphFormatError("FAISS level-0 width is not positive")

    level0: list[list[int]] = []
    upper: dict[int, dict[int, list[int]]] = {}
    max_seen_level = 0
    for i in range(n):
        n_levels = int(levels_raw[i])  # FAISS stores level+1
        if n_levels < 1 or n_levels > len(cum) - 1:
            raise GraphFormatError(f"FAISS node {i} has invalid level count {n_levels}")
        actual_level = n_levels - 1
        max_seen_level = max(max_seen_level, actual_level)
        start = int(offsets[i])
        end = int(offsets[i + 1])
        expected_slots = int(cum[n_levels] - cum[0])
        if end - start != expected_slots:
            raise GraphFormatError(
                f"FAISS node {i} has {end - start} slots, expected {expected_slots}"
            )
        layer0_raw = neighbors[start : start + level0_width]
        level0.append([int(x) for x in layer0_raw if 0 <= int(x) < n])
        for lvl in range(1, actual_level + 1):
            lo = start + int(cum[lvl] - cum[0])
            hi = start + int(cum[lvl + 1] - cum[0])
            row = neighbors[lo:hi]
            adj = [int(x) for x in row if 0 <= int(x) < n]
            if adj:
                upper.setdefault(lvl, {})[i] = adj

    if max_seen_level > max_level:
        raise GraphFormatError(
            f"FAISS node level {max_seen_level} exceeds max_level {max_level}"
        )
    if int(levels_raw[entry]) - 1 != max_level:
        # FAISS normally stores entry at max_level; fail closed if inconsistent.
        raise GraphFormatError(
            f"FAISS entry level {int(levels_raw[entry]) - 1} != max_level {max_level}"
        )

    return HnswGraph(
        engine="faiss",
        n_nodes=n,
        entry=entry,
        max_level=max_level,
        level0=level0,
        upper=upper,
        deleted=[False] * n,
        node_tokens=[[str(i)] for i in range(n)],
        meta={
            "index_type": type(index).__name__,
            "ntotal": n,
            "M": int(h.nb_neighbors(1)) if hasattr(h, "nb_neighbors") else None,
            "level0_width": level0_width,
        },
    )


def read_faiss_file(path: str | Path) -> HnswGraph:
    """Read a serialized FAISS index from disk (read-only)."""
    import faiss

    index = faiss.read_index(str(path))
    return read_faiss_index(index)
