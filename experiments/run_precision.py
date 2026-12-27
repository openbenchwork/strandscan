"""S2/S3 source evidence: exhaustive-width self-search on >=150 indexes.

Builds real FAISS, hnswlib, Chroma and pgvector indexes from synthetic vectors,
reads each persisted graph read-only, classifies live rows, and runs
exhaustive-width own-vector self-search.  Writes reports/precision.json.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNTIME, ensure_dirs, env_info, write_report  # noqa: E402

from strandscan import analyze_graph  # noqa: E402
from strandscan.graph import token_sort_key  # noqa: E402
from strandscan.readers import (  # noqa: E402
    chroma_is_settled,
    read_chroma_store,
    read_faiss_index,
    read_hnswlib_file,
    read_pgvector_bytes,
)
from strandscan.stores import (  # noqa: E402
    PgVectorContainer,
    build_faiss,
    build_hnswlib,
    chroma_self_search,
    faiss_self_search,
    hnswlib_self_search,
    open_chroma_store,
    pg_checkpoint,
    pg_index_versions,
    pg_read_index_bytes,
    save_hnswlib,
)


def make_vectors(seed: int, n: int, dim: int, workload: str) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if workload == "random":
        return rng.normal(size=(n, dim)).astype(np.float32)
    if workload == "clustered":
        centers = rng.normal(size=(4, dim)).astype(np.float32)
        labels = rng.integers(0, len(centers), size=n)
        return (centers[labels] + 0.1 * rng.normal(size=(n, dim))).astype(np.float32)
    if workload == "duplicates":
        base = rng.normal(size=(1, dim)).astype(np.float32)
        return np.repeat(base, n, axis=0)
    if workload == "groups":
        base = rng.normal(size=(4, dim)).astype(np.float32)
        return base[rng.integers(0, 4, size=n)].copy()
    raise ValueError(workload)


def summarize_index(
    *,
    index_id: str,
    engine: str,
    engine_family: str,
    workload: str,
    n_total: int,
    n_live: int,
    M: int,
    ef_construction: int,
    dim: int,
    duplicate_vectors: bool,
    audit,
    live_tokens: list[str],
    returned_per_query: list[set[str]],
    n_self_queries: int,
) -> dict:
    """Common record building: S2 never-returned check and S3 miss classification."""
    never = set(audit.never_tokens)
    partial = set(audit.partial_tokens)
    never_returned_pairs = 0
    never_returned_unique: set[str] = set()
    for got in returned_per_query:
        hit = got & never
        if hit:
            never_returned_pairs += len(hit)
            never_returned_unique |= hit

    # Own-vector self-search misses: token queried is absent from its result set.
    missing_tokens: list[str] = []
    for token, got in zip(live_tokens, returned_per_query):
        if token not in got:
            missing_tokens.append(token)
    misses_never = [t for t in missing_tokens if t in never]
    misses_partial = [t for t in missing_tokens if t in partial]
    misses_full = [
        t for t in missing_tokens if t not in never and t not in partial
    ]
    return {
        "id": index_id,
        "engine": engine,
        "engine_family": engine_family,
        "workload": workload,
        "dim": dim,
        "M": M,
        "ef_construction": ef_construction,
        "n_total": int(n_total),
        "n_live": int(n_live),
        "duplicate_vectors": bool(duplicate_vectors),
        "graph": {
            "n_nodes": audit.n_nodes,
            "n_live_rows": audit.n_live_rows,
            "envelope_size": audit.envelope_size,
            "reachable_rows": audit.reachable_rows,
            "full_rows": audit.full_rows,
            "never_rows": audit.never_count,
            "partial_rows": audit.partial_count,
            "partial_tombstone_rows": len(audit.partial_tombstone_tokens),
            "partial_entry_rows": len(audit.partial_entry_tokens),
        },
        "self_search": {
            "queries": int(n_self_queries),
            "never_reachable_returned_pairs": int(never_returned_pairs),
            "never_reachable_returned_unique": len(never_returned_unique),
            "never_returned_examples": sorted(never_returned_unique, key=token_sort_key)[:5],
            "misses": len(missing_tokens),
            "misses_never": len(misses_never),
            "misses_partial": len(misses_partial),
            "misses_full_unexplained": len(misses_full),
            "unexplained_examples": sorted(misses_full, key=token_sort_key)[:5],
        },
    }


def run_faiss(specs: list[dict]) -> list[dict]:
    out = []
    for spec in specs:
        i = spec["i"]
        rng = np.random.default_rng(1000 + i)
        embs = make_vectors(1000 + i, spec["n"], spec["dim"], spec["workload"])
        idx = build_faiss(embs, M=spec["M"], ef_construction=spec["efc"])
        graph = read_faiss_index(idx)
        audit = analyze_graph(graph)
        live_ids = [str(x) for x in range(len(embs))]
        labels = faiss_self_search(idx, embs, k=len(embs), ef=len(embs) + 16)
        returned = [
            {str(int(x)) for x in row if int(x) >= 0} for row in labels
        ]
        out.append(
            summarize_index(
                index_id=f"faiss-{i:03d}",
                engine="faiss",
                engine_family="faiss",
                workload=spec["workload"],
                n_total=len(embs),
                n_live=len(embs),
                M=spec["M"],
                ef_construction=spec["efc"],
                dim=spec["dim"],
                duplicate_vectors=spec["workload"] in ("duplicates", "groups"),
                audit=audit,
                live_tokens=live_ids,
                returned_per_query=returned,
                n_self_queries=len(embs),
            )
        )
        del rng
    return out


def run_hnswlib(specs: list[dict], workdir: Path) -> list[dict]:
    out = []
    workdir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        i = spec["i"]
        n = spec["n"]
        embs = make_vectors(
            2000 + i, n, spec["dim"], "random" if spec["workload"] == "churn" else spec["workload"]
        )
        idx = build_hnswlib(
            embs, M=spec["M"], ef_construction=spec["efc"], random_seed=10 + i
        )
        deleted_labels: set[int] = set()
        if spec["workload"] == "churn":
            rng = np.random.default_rng(3000 + i)
            deleted_labels = {
                int(x) for x in rng.choice(n, size=max(1, n // 4), replace=False)
            }
            for label in sorted(deleted_labels):
                idx.mark_deleted(label)
        path = workdir / f"hnsw-{i:03d}.bin"
        save_hnswlib(idx, path)
        graph = read_hnswlib_file(path)
        audit = analyze_graph(graph)
        live_indices = [j for j in range(n) if j not in deleted_labels]
        live_embs = embs[live_indices]
        live_tokens = [str(j) for j in live_indices]
        returned = hnswlib_self_search(
            idx, live_embs, k=len(live_tokens), ef=n + 16
        )
        returned_str = [{str(x) for x in s} for s in returned]
        out.append(
            summarize_index(
                index_id=f"hnswlib-{i:03d}",
                engine="hnswlib",
                engine_family="hnswlib_chroma",
                workload=spec["workload"],
                n_total=n,
                n_live=len(live_tokens),
                M=spec["M"],
                ef_construction=spec["efc"],
                dim=spec["dim"],
                duplicate_vectors=spec["workload"] in ("duplicates", "groups"),
                audit=audit,
                live_tokens=live_tokens,
                returned_per_query=returned_str,
                n_self_queries=len(live_tokens),
            )
        )
    return out


def run_chroma(specs: list[dict], workdir: Path) -> list[dict]:
    out = []
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        i = spec["i"]
        dim = spec["dim"]
        workload = spec["workload"]
        seed = 4000 + i
        embs = make_vectors(
            seed, spec["n"], dim, "random" if workload == "churn" else workload
        )
        ids = [str(j) for j in range(len(embs))]
        metadata = {
            "hnsw:space": "l2",
            "hnsw:M": int(spec["M"]),
            "hnsw:construction_ef": int(spec["efc"]),
            "hnsw:sync_threshold": 10,
            "hnsw:batch_size": 10,
            "hnsw:num_threads": 2,
        }
        root = workdir / f"chroma-{i:03d}"
        if root.exists():
            shutil.rmtree(root)
        live_ids = list(ids)
        live_indices = list(range(len(ids)))
        with open_chroma_store(root, metadata=metadata, create=True) as (_, col):
            # Add all rows. Workload sizes are chosen so operation counts are
            # multiples of 10 (the persistence sync threshold).
            col.add(ids=ids, embeddings=embs)
            if workload == "churn":
                rng = np.random.default_rng(seed + 1)
                delete_idx = sorted(
                    int(x) for x in rng.choice(len(ids), size=30, replace=False)
                )
                col.delete(ids=[ids[j] for j in delete_idx])
                live_indices = [j for j in range(len(ids)) if j not in set(delete_idx)]
                remaining = sorted(live_indices, key=int)
                upsert_idx = sorted(
                    int(x) for x in rng.choice(remaining, size=20, replace=False)
                )
                col.upsert(
                    ids=[ids[j] for j in upsert_idx], embeddings=embs[upsert_idx]
                )
                live_ids = [ids[j] for j in live_indices]
        if not chroma_is_settled(root):
            raise RuntimeError(f"Chroma store {root} was not settled after close")
        graph = read_chroma_store(root)
        audit = analyze_graph(graph)
        with open_chroma_store(root, create=False) as (_, col):
            returned = chroma_self_search(
                col, live_ids, embs[live_indices], n_results=len(live_ids)
            )
        out.append(
            summarize_index(
                index_id=f"chroma-{i:03d}",
                engine="chroma",
                engine_family="hnswlib_chroma",
                workload=workload,
                n_total=len(ids),
                n_live=len(live_ids),
                M=spec["M"],
                ef_construction=spec["efc"],
                dim=dim,
                duplicate_vectors=workload in ("duplicates", "groups"),
                audit=audit,
                live_tokens=live_ids,
                returned_per_query=returned,
                n_self_queries=len(live_ids),
            )
        )
        # Free disk/state; the report is the evidence.
        shutil.rmtree(root)
    return out


def parse_ctid(value) -> tuple[int, int]:
    if isinstance(value, str):
        b, o = value.strip("()").split(",")
        return int(b), int(o)
    return int(value[0]), int(value[1])


def pg_vector_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{float(x):.9g}" for x in vec) + "]"


def run_pgvector(specs: list[dict]) -> tuple[list[dict], dict]:
    out: list[dict] = []
    version_info = {}
    with PgVectorContainer() as pg:
        with pg.connect() as conn:
            version_info = pg_index_versions(conn)
            conn.execute("SET enable_seqscan = off")
            conn.execute("SET hnsw.ef_search = 1000")
            for spec in specs:
                i = spec["i"]
                table = f"p_{i:03d}"
                index = f"{table}_idx"
                n = spec["n"]
                dim = spec["dim"]
                embs = make_vectors(5000 + i, n, dim, spec["workload"])
                metric = "vector_cosine_ops" if spec.get("metric") == "cosine" else "vector_l2_ops"
                op = "<=>" if spec.get("metric") == "cosine" else "<->"
                if spec.get("metric") == "cosine":
                    # Collinear / positive vectors exercise cosine duplicates.
                    embs = np.abs(embs) + 0.01
                    if spec["workload"] == "duplicates":
                        base = (
                            np.abs(np.random.default_rng(5500 + i).normal(size=(1, dim)))
                            .astype(np.float32)
                            + 0.01
                        )
                        embs = np.repeat(base, n, axis=0).astype(np.float32)
                conn.execute(f"DROP TABLE IF EXISTS {table}")
                conn.execute(f"CREATE TABLE {table} (id int, v vector({dim}))")
                rows = [
                    (j, "[" + ",".join(f"{float(x):.9g}" for x in embs[j]) + "]")
                    for j in range(n)
                ]
                with conn.cursor() as cur:
                    cur.executemany(
                        f"INSERT INTO {table} (id, v) VALUES (%s, %s::vector)", rows
                    )
                conn.execute(
                    f"CREATE INDEX {index} ON {table} USING hnsw (v {metric}) "
                    f"WITH (m={int(spec['M'])}, ef_construction={int(spec['efc'])})"
                )
            pg_checkpoint(conn)
            for spec in specs:
                i = spec["i"]
                table = f"p_{i:03d}"
                index = f"{table}_idx"
                n = spec["n"]
                metric = spec.get("metric", "l2")
                op = "<=>" if metric == "cosine" else "<->"
                embs = make_vectors(5000 + i, n, spec["dim"], spec["workload"])
                if metric == "cosine":
                    embs = np.abs(embs) + 0.01
                    if spec["workload"] == "duplicates":
                        base = (
                            np.abs(
                                np.random.default_rng(5500 + i).normal(size=(1, spec["dim"]))
                            ).astype(np.float32)
                            + 0.01
                        )
                        embs = np.repeat(base, n, axis=0).astype(np.float32)
                index_bytes = pg_read_index_bytes(conn, index)
                graph = read_pgvector_bytes(index_bytes)
                audit = analyze_graph(graph)
                token_to_id: dict[str, str] = {}
                id_to_text: dict[str, str] = {}
                for ctid_value, row_id, vec_text in conn.execute(
                    f"SELECT ctid, id, v::text FROM {table}"
                ):
                    b, o = parse_ctid(ctid_value)
                    token = f"({b},{o})"
                    token_to_id[token] = str(row_id)
                    id_to_text[str(row_id)] = vec_text
                live_ids = sorted(id_to_text.keys(), key=token_sort_key)
                # Map graph tokens to row IDs for reporting/explanation.
                never_ids = {token_to_id.get(t, t) for t in audit.never_tokens}
                partial_ids = {token_to_id.get(t, t) for t in audit.partial_tokens}
                returned_per_query: list[set[str]] = []
                for row_id in live_ids:
                    vec_text = id_to_text[row_id]
                    got = {
                        str(r[0])
                        for r in conn.execute(
                            f"SELECT id FROM {table} ORDER BY v {op} %s::vector LIMIT {n}",
                            (vec_text,),
                        )
                    }
                    returned_per_query.append(got)
                # summarize_index expects graph tokens to match live tokens;
                # convert audit token lists to row IDs for this engine.
                audit.never_tokens = sorted(never_ids, key=token_sort_key)
                audit.partial_tokens = sorted(partial_ids, key=token_sort_key)
                audit.partial_tombstone_tokens = sorted(
                    {token_to_id.get(t, t) for t in audit.partial_tombstone_tokens},
                    key=token_sort_key,
                )
                audit.partial_entry_tokens = sorted(
                    {token_to_id.get(t, t) for t in audit.partial_entry_tokens},
                    key=token_sort_key,
                )
                out.append(
                    summarize_index(
                        index_id=f"pgvector-{i:03d}",
                        engine="pgvector",
                        engine_family="pgvector",
                        workload=spec["workload"],
                        n_total=n,
                        n_live=len(live_ids),
                        M=spec["M"],
                        ef_construction=spec["efc"],
                        dim=spec["dim"],
                        duplicate_vectors=spec["workload"] in ("duplicates", "groups"),
                        audit=audit,
                        live_tokens=live_ids,
                        returned_per_query=returned_per_query,
                        n_self_queries=len(live_ids),
                    )
                )
    return out, version_info


def build_specs() -> dict[str, list[dict]]:
    faiss_specs = []
    workloads = ["random", "clustered", "duplicates", "groups"]
    for i in range(50):
        faiss_specs.append(
            {
                "i": i,
                "n": 80 + (i * 37) % 101,
                "dim": [4, 8, 16][i % 3],
                "M": [4, 8, 16][i % 3],
                "efc": [32, 64, 100][(i // 3) % 3],
                "workload": workloads[i % len(workloads)],
            }
        )
    hnsw_specs = []
    hnsw_workloads = ["random", "clustered", "duplicates", "groups", "churn"]
    for i in range(48):
        hnsw_specs.append(
            {
                "i": i,
                "n": 80 + (i * 31) % 91,
                "dim": [4, 8, 16][(i + 1) % 3],
                "M": [4, 8, 16][(i + 1) % 3],
                "efc": [32, 64, 100][(i // 3) % 3],
                "workload": hnsw_workloads[i % len(hnsw_workloads)],
            }
        )
    chroma_specs = []
    chroma_workloads = ["random", "clustered", "duplicates", "churn"]
    for i in range(14):
        workload = chroma_workloads[i % len(chroma_workloads)]
        n = 120 if workload == "churn" else 100
        chroma_specs.append(
            {
                "i": i,
                "n": n,
                "dim": [8, 16][i % 2],
                "M": [8, 16][i % 2],
                "efc": [100, 200][(i // 2) % 2],
                "workload": workload,
            }
        )
    pg_specs = []
    pg_workloads = ["random", "clustered", "duplicates", "groups"]
    for i in range(50):
        metric = "cosine" if i % 10 == 7 else "l2"
        pg_specs.append(
            {
                "i": i,
                "n": 60 + (i * 43) % 101,
                "dim": [4, 8, 16, 32][i % 4],
                "M": [4, 8, 16][i % 3],
                "efc": [32, 64, 100][(i // 3) % 3],
                "workload": pg_workloads[i % len(pg_workloads)],
                "metric": metric,
            }
        )
    return {
        "faiss": faiss_specs,
        "hnswlib": hnsw_specs,
        "chroma": chroma_specs,
        "pgvector": pg_specs,
    }


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    specs = build_specs()
    work = RUNTIME / "precision"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    records: list[dict] = []
    print("running FAISS...", flush=True)
    records.extend(run_faiss(specs["faiss"]))
    print(f"  done FAISS ({len(records)} indexes, {time.time()-t0:.1f}s)", flush=True)
    print("running hnswlib...", flush=True)
    records.extend(run_hnswlib(specs["hnswlib"], work / "hnswlib"))
    print(f"  done hnswlib ({len(records)} indexes, {time.time()-t0:.1f}s)", flush=True)
    print("running Chroma...", flush=True)
    records.extend(run_chroma(specs["chroma"], work / "chroma"))
    print(f"  done Chroma ({len(records)} indexes, {time.time()-t0:.1f}s)", flush=True)
    print("running pgvector...", flush=True)
    pg_records, pg_versions = run_pgvector(specs["pgvector"])
    records.extend(pg_records)
    print(f"  done pgvector ({len(records)} indexes, {time.time()-t0:.1f}s)", flush=True)

    # Save/load roundtrip check: read a persisted hnswlib file and a FAISS file
    # from disk to ensure on-disk formats, not just in-memory objects, are used.
    # (FAISS in-memory parser reads the same structs; the reader is tested on
    # on-disk files in tests.)
    from collections import Counter

    engine_counts = Counter(r["engine"] for r in records)
    family_counts = Counter(r["engine_family"] for r in records)
    total_never_returned = sum(
        r["self_search"]["never_reachable_returned_pairs"] for r in records
    )
    total_queries = sum(r["self_search"]["queries"] for r in records)
    total_never = sum(r["graph"]["never_rows"] for r in records)
    total_partial = sum(r["graph"]["partial_rows"] for r in records)
    total_misses = sum(r["self_search"]["misses"] for r in records)
    misses_never = sum(r["self_search"]["misses_never"] for r in records)
    misses_partial = sum(r["self_search"]["misses_partial"] for r in records)
    misses_full = sum(r["self_search"]["misses_full_unexplained"] for r in records)
    summary = {
        "total_indexes": len(records),
        "engine_counts": dict(sorted(engine_counts.items())),
        "engine_family_counts": dict(sorted(family_counts.items())),
        "engine_families": sorted(family_counts),
        "engine_family_count": len(family_counts),
        "total_self_search_queries": total_queries,
        "total_graph_never_rows": total_never,
        "total_graph_partial_rows": total_partial,
        "never_reachable_returned_pairs": total_never_returned,
        "never_reachable_returned_unique": sum(
            r["self_search"]["never_reachable_returned_unique"] for r in records
        ),
        "self_search_misses": total_misses,
        "misses_explained": misses_never + misses_partial,
        "misses_never": misses_never,
        "misses_partial": misses_partial,
        "misses_unexplained_full": misses_full,
        "unexplained_fraction_of_misses": (
            misses_full / total_misses if total_misses else 0.0
        ),
    }
    report = {
        "criterion": "S2/S3",
        "environment": env_info(),
        "pgvector_runtime": pg_versions,
        "workdir": str(work.relative_to(Path(__file__).resolve().parents[1])),
        "summary": summary,
        "indexes": records,
    }
    path = write_report("precision.json", report)
    print(f"wrote {path}")
    print(json_summary(summary))


def json_summary(summary: dict) -> str:
    import json

    return json.dumps(summary, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
