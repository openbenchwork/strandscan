"""S5 evidence: zero structural findings on >=50 fully connected controls.

Controls are built in two families:

* synthetic complete directed graphs (every node links to every other node,
  including some with upper layers and tombstoned non-live nodes);
* real small FAISS, hnswlib and Chroma indexes verified to be fully reachable
  and strongly connected.

Every control must have zero ``never_reachable`` and ``partially_reachable``
findings and pass the strong-connectivity check.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNTIME, ensure_dirs, env_info, write_report  # noqa: E402

from strandscan import analyze_graph, strongly_connected  # noqa: E402
from strandscan.graph import HnswGraph  # noqa: E402
from strandscan.readers import (  # noqa: E402
    read_chroma_store,
    read_faiss_index,
    read_hnswlib_file,
)
from strandscan.stores import (  # noqa: E402
    build_faiss,
    build_hnswlib,
    open_chroma_store,
    save_hnswlib,
)


def _row(control_id: str, kind: str, engine: str, graph: HnswGraph, meta: dict) -> dict:
    audit = analyze_graph(graph)
    strong = strongly_connected(graph)
    return {
        "id": control_id,
        "kind": kind,
        "engine": engine,
        "n_nodes": graph.n_nodes,
        "n_live_rows": audit.n_live_rows,
        "strongly_connected": bool(strong),
        "never_reachable_rows": audit.never_count,
        "partially_reachable_rows": audit.partial_count,
        "finding_count": audit.finding_count,
        "zero_findings": audit.finding_count == 0,
        **meta,
    }


def build_synthetic_controls() -> list[dict]:
    out = []
    for i in range(20):
        n = 4 + i * 2
        complete = [j for j in range(n) if j != i % n]
        level0 = [[j for j in range(n) if j != u] for u in range(n)]
        upper = {}
        max_level = 0
        if i % 2 == 1:
            max_level = 1
            upper = {1: {u: [v for v in range(n) if v != u] for u in range(n)}}
        deleted = [False] * n
        node_tokens = [[str(u)] for u in range(n)]
        if i % 4 == 3 and n >= 6:
            # Tombstoned non-live node is still a connector in some engines.
            deleted[0] = True
            node_tokens[0] = []
        graph = HnswGraph(
            engine="synthetic_complete",
            n_nodes=n,
            entry=i % n,
            max_level=max_level,
            level0=level0,
            upper=upper,
            deleted=deleted,
            node_tokens=node_tokens,
            meta={"complete": True, "entry_neighbor_count": len(complete)},
        )
        row = _row(
            f"control-synth-{i:02d}",
            "synthetic_complete",
            "synthetic_complete",
            graph,
            {"n": n},
        )
        if not row["zero_findings"] or not row["strongly_connected"]:
            raise AssertionError(f"synthetic control {i} not fully connected: {row}")
        out.append(row)
    return out


def build_real_controls() -> list[dict]:
    ensure_dirs()
    root = RUNTIME / "controls"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    out: list[dict] = []
    idx = 0
    # 14 FAISS controls
    for i in range(14):
        n = 24 + 4 * i
        rng = np.random.default_rng(9000 + idx)
        embs = rng.normal(size=(n, 8)).astype(np.float32)
        graph = read_faiss_index(build_faiss(embs, M=8, ef_construction=64))
        row = _row(f"control-faiss-{i:02d}", "real_engine", "faiss", graph, {"M": 8, "n": n})
        if not row["zero_findings"] or not row["strongly_connected"]:
            raise AssertionError(f"FAISS control {i} not fully connected: {row}")
        out.append(row)
        idx += 1
    # 14 hnswlib controls
    for i in range(14):
        n = 24 + 4 * i
        rng = np.random.default_rng(9000 + idx)
        embs = rng.normal(size=(n, 8)).astype(np.float32)
        lib = build_hnswlib(embs, M=8, ef_construction=64, random_seed=50 + i)
        path = root / f"hnsw-{i:02d}.bin"
        save_hnswlib(lib, path)
        graph = read_hnswlib_file(path)
        path.unlink()
        row = _row(f"control-hnswlib-{i:02d}", "real_engine", "hnswlib", graph, {"M": 8, "n": n})
        if not row["zero_findings"] or not row["strongly_connected"]:
            raise AssertionError(f"hnswlib control {i} not fully connected: {row}")
        out.append(row)
        idx += 1
    # 12 Chroma controls
    for i in range(12):
        n = 24 + 4 * i
        rng = np.random.default_rng(9000 + idx)
        embs = rng.normal(size=(n, 8)).astype(np.float32)
        path = root / f"chroma-{i:02d}"
        metadata = {
            "hnsw:space": "l2",
            "hnsw:M": 8,
            "hnsw:construction_ef": 64,
            "hnsw:sync_threshold": 10,
            "hnsw:batch_size": 10,
            "hnsw:num_threads": 1,
        }
        with open_chroma_store(path, metadata=metadata, create=True) as (_, col):
            col.add(ids=[str(j) for j in range(n)], embeddings=embs)
        graph = read_chroma_store(path)
        shutil.rmtree(path)
        row = _row(f"control-chroma-{i:02d}", "real_engine", "chroma", graph, {"M": 8, "n": n})
        if not row["zero_findings"] or not row["strongly_connected"]:
            raise AssertionError(f"Chroma control {i} not fully connected: {row}")
        out.append(row)
        idx += 1
    shutil.rmtree(root, ignore_errors=True)
    return out


def main() -> None:
    ensure_dirs()
    synthetic = build_synthetic_controls()
    real = build_real_controls()
    controls = synthetic + real
    total = len(controls)
    zero = sum(1 for c in controls if c["zero_findings"])
    strong = sum(1 for c in controls if c["strongly_connected"])
    findings = sum(c["finding_count"] for c in controls)
    report = {
        "criterion": "S5",
        "environment": env_info(),
        "definition": (
            "fully connected controls: every live row is fully reachable structurally "
            "(zero never/partial findings) and the live layer-0 graph is strongly connected"
        ),
        "total_controls": total,
        "synthetic_complete_controls": len(synthetic),
        "real_engine_controls": len(real),
        "real_engine_counts": {
            "faiss": sum(1 for c in real if c["engine"] == "faiss"),
            "hnswlib": sum(1 for c in real if c["engine"] == "hnswlib"),
            "chroma": sum(1 for c in real if c["engine"] == "chroma"),
        },
        "zero_finding_controls": zero,
        "strongly_connected_controls": strong,
        "all_fully_connected": zero == total and strong == total,
        "total_findings": findings,
        "controls": controls,
    }
    path = write_report("controls.json", report)
    print(
        json.dumps(
            {
                "total_controls": total,
                "zero_finding_controls": zero,
                "strongly_connected_controls": strong,
                "total_findings": findings,
            }
        )
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
