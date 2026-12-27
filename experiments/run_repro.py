"""S1: reproduce pgvector #1094 and Chroma #7758 on pinned versions, >=5 seeds each.

Real pinned engines, synthetic vectors, CPU-only, local/loopback only.
Writes reports/repro.json.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chromadb import PersistentClient  # noqa: E402
from common import RUNTIME, ensure_dirs, env_info, write_report  # noqa: E402

from strandscan import analyze_graph  # noqa: E402
from strandscan.readers import read_chroma_store, read_pgvector_bytes  # noqa: E402
from strandscan.stores import (  # noqa: E402
    PgVectorContainer,
    chroma_self_search,
    pg_checkpoint,
    pg_index_versions,
    pg_read_index_bytes,
)


def shuffled_ids(seed: int, n: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return [int(x) for x in rng.permutation(np.arange(1, n + 1))]


def run_pgvector() -> dict:
    small_seeds = list(range(5))
    large_seeds = list(range(5))
    small_results = []
    large_results = []
    pg_version_info = {}
    with PgVectorContainer() as pg:
        with pg.connect() as conn:
            pg_version_info = pg_index_versions(conn)
        for seed in small_seeds:
            table = f"t_small_s{seed}"
            index = f"{table}_idx"
            ids = shuffled_ids(seed, 100)
            with pg.connect() as conn:
                conn.execute("DROP TABLE IF EXISTS " + table)
                conn.execute(f"CREATE TABLE {table} (id int, v vector(3))")
                with conn.cursor() as cur:
                    cur.executemany(
                        f"INSERT INTO {table} (id, v) VALUES (%s, '[1,2,3]'::vector)",
                        [(i,) for i in ids],
                    )
                conn.execute(
                    f"CREATE INDEX {index} ON {table} USING hnsw (v vector_l2_ops) "
                    "WITH (m=4, ef_construction=32)"
                )
                conn.execute("SET enable_seqscan = off")
                conn.execute("SET hnsw.ef_search = 1000")
                returned = conn.execute(
                    f"SELECT count(*) FROM (SELECT id FROM {table} "
                    "ORDER BY v <-> '[1,2,3]' LIMIT 100) s"
                ).fetchone()[0]
                total = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                pg_checkpoint(conn)
                graph = read_pgvector_bytes(pg_read_index_bytes(conn, index))
                audit = analyze_graph(graph)
                rows = [
                    int(r[0])
                    for r in conn.execute(
                        f"SELECT id FROM {table} ORDER BY v <-> '[1,2,3]' LIMIT 100"
                    ).fetchall()
                ]
                assert len(rows) == returned
            small_results.append(
                {
                    "seed": seed,
                    "total_rows": int(total),
                    "returned_rows": int(returned),
                    "missing_rows": int(total - returned),
                    "graph_never_rows": audit.never_count,
                    "graph_partial_rows": audit.partial_count,
                    "graph_full_rows": audit.full_rows,
                    "reproduced": bool(returned < total),
                }
            )

        for seed in large_seeds:
            table = f"t_large_s{seed}"
            index = f"{table}_idx"
            ids = shuffled_ids(seed, 5000)
            with pg.connect() as conn:
                conn.execute("DROP TABLE IF EXISTS " + table)
                conn.execute(f"CREATE TABLE {table} (id int, v vector(3))")
                with conn.cursor() as cur:
                    cur.executemany(
                        f"INSERT INTO {table} (id, v) VALUES (%s, '[1,2,3]'::vector)",
                        [(i,) for i in ids],
                    )
                conn.execute(
                    f"CREATE INDEX {index} ON {table} USING hnsw (v vector_l2_ops)"
                )
                conn.execute("SET enable_seqscan = off")
                conn.execute("SET hnsw.ef_search = 1000")
                returned = conn.execute(
                    f"SELECT count(*) FROM (SELECT id FROM {table} "
                    "ORDER BY v <-> '[1,2,3]' LIMIT 5000) s"
                ).fetchone()[0]
                total = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                returned_ids = {
                    int(r[0])
                    for r in conn.execute(
                        f"SELECT id FROM {table} ORDER BY v <-> '[1,2,3]' LIMIT 5000"
                    ).fetchall()
                }
                ctid_to_id = {}
                for ctid, row_id in conn.execute(f"SELECT ctid, id FROM {table}"):
                    if isinstance(ctid, str):
                        b, o = (int(x) for x in ctid.strip("()").split(","))
                    else:
                        b, o = (int(x) for x in ctid)
                    ctid_to_id[f"({b},{o})"] = int(row_id)
                pg_checkpoint(conn)
                graph = read_pgvector_bytes(pg_read_index_bytes(conn, index))
                audit = analyze_graph(graph)
                never_ids = {ctid_to_id.get(t, t) for t in audit.never_tokens}
                never_returned = len(returned_ids & never_ids)
            large_results.append(
                {
                    "seed": seed,
                    "total_rows": int(total),
                    "returned_rows": int(returned),
                    "missing_rows": int(total - returned),
                    "graph_never_rows": audit.never_count,
                    "graph_partial_rows": audit.partial_count,
                    "graph_full_rows": audit.full_rows,
                    "never_reachable_returned": never_returned,
                    "reproduced": bool(returned < total and never_returned == 0),
                }
            )

    return {
        "issue": "pgvector/pgvector#1094",
        "pinned": {
            "image": "pgvector/pgvector:0.8.7-pg18-trixie",
            "digest": env_info()["versions"]["pgvector_image_digest"],
            "extension_version": pg_version_info.get("pgvector"),
            "postgres_version": pg_version_info.get("postgres", "").split(" ")[:2],
        },
        "small_case": {
            "recipe": "100 identical [1,2,3] vectors, m=4, ef_construction=32, "
            "ef_search=1000, LIMIT 100; row insertion order shuffled per seed",
            "seeds": small_results,
            "reproduced_seeds": sum(r["reproduced"] for r in small_results),
        },
        "large_case": {
            "recipe": "5000 identical [1,2,3] vectors, default m=16, "
            "ef_search=1000, LIMIT 5000; row insertion order shuffled per seed",
            "seeds": large_results,
            "reproduced_seeds": sum(r["reproduced"] for r in large_results),
        },
        "reproduced_seeds": sum(r["reproduced"] for r in large_results),
    }


def chroma_issue_workload(root: Path, seed: int) -> dict:
    """Exact shape of #7758 on Chroma 1.5.9 default HNSW settings."""
    from chromadb import PersistentClient as PC

    rng = np.random.default_rng(seed)
    n = 4000
    dim = 32
    embs = rng.normal(size=(n, dim)).astype(np.float32)
    ids = [str(i) for i in range(n)]
    if root.exists():
        shutil.rmtree(root)
    # Default HNSW settings, same as the issue report (only hnsw:space set).
    with PC(path=str(root)) as client:
        col = client.get_or_create_collection("coll", metadata={"hnsw:space": "l2"})
        for start in range(0, n, 500):
            col.add(ids=ids[start : start + 500], embeddings=embs[start : start + 500])
        live = set(ids)
        deleted = [ids[i] for i in rng.permutation(n)[:2000]]
        col.delete(ids=deleted)
        live -= set(deleted)
        remaining = sorted(live, key=int)
        upsert_ids = list(rng.choice(remaining, size=600, replace=False))
        col.upsert(
            ids=upsert_ids, embeddings=embs[[int(x) for x in upsert_ids]]
        )

    # Reopen in a fresh Chroma system instance and query with each live row's
    # own embedding, as in the issue report.
    live_ids = sorted(live, key=int)
    live_embs = embs[[int(x) for x in live_ids]]
    with PC(path=str(root)) as client:
        col = client.get_collection("coll")
        count = int(col.count())
        returned = chroma_self_search(col, live_ids, live_embs, n_results=1000)
        missing = [
            row_id
            for row_id, got in zip(live_ids, returned)
            if row_id not in got
        ]
        get_found = col.get(ids=missing)["ids"] if missing else []
    return {
        "seed": seed,
        "live_count": count,
        "queried_live_rows": len(live_ids),
        "n_results": 1000,
        "missing_count": len(missing),
        "missing_ids": sorted(missing, key=lambda x: int(x)),
        "get_returns_all_missing": len(get_found) == len(missing),
        "reproduced": bool(missing and len(get_found) == len(missing)),
    }


def chroma_settled_graph_for_seed(root: Path, seed: int) -> dict:
    """Build the same workload with sync_threshold=100 so persisted files are settled."""
    rng = np.random.default_rng(seed)
    n, dim = 4000, 32
    embs = rng.normal(size=(n, dim)).astype(np.float32)
    ids = [str(i) for i in range(n)]
    if root.exists():
        shutil.rmtree(root)
    metadata = {
        "hnsw:space": "l2",
        "hnsw:sync_threshold": 100,
        "hnsw:batch_size": 100,
    }
    with PersistentClient(path=str(root)) as client:
        col = client.get_or_create_collection("coll", metadata=metadata)
        for start in range(0, n, 500):
            col.add(ids=ids[start : start + 500], embeddings=embs[start : start + 500])
        live = set(ids)
        deleted = [ids[i] for i in rng.permutation(n)[:2000]]
        col.delete(ids=deleted)
        live -= set(deleted)
        remaining = sorted(live, key=int)
        upsert_ids = list(rng.choice(remaining, size=600, replace=False))
        col.upsert(ids=upsert_ids, embeddings=embs[[int(x) for x in upsert_ids]])
    from strandscan.readers import chroma_is_settled

    settled = chroma_is_settled(root)
    graph = read_chroma_store(root)
    audit = analyze_graph(graph)
    live_ids = sorted(live, key=int)
    live_embs = embs[[int(x) for x in live_ids]]
    with PersistentClient(path=str(root)) as client:
        col = client.get_collection("coll")
        returned = chroma_self_search(col, live_ids, live_embs, n_results=1000)
        missing = [row_id for row_id, got in zip(live_ids, returned) if row_id not in got]
    never = set(audit.never_tokens)
    partial = set(audit.partial_tokens)
    explained = sum(1 for x in missing if x in never or x in partial)
    return {
        "seed": seed,
        "settled": bool(settled),
        "graph_live_rows": audit.n_live_rows,
        "graph_never_rows": audit.never_count,
        "graph_partial_rows": audit.partial_count,
        "missing_count": len(missing),
        "missing_ids": sorted(missing, key=lambda x: int(x)),
        "missing_explained_by_graph": explained,
        "reproduced": bool(missing and settled and explained == len(missing)),
    }


def run_chroma() -> dict:
    seeds = list(range(10))
    api_results = []
    settled_results = []
    for seed in seeds:
        api_results.append(
            chroma_issue_workload(RUNTIME / "repro" / f"chroma_api_seed{seed}", seed)
        )
        print(
            f"chroma seed {seed}: missing={api_results[-1]['missing_count']} "
            f"get_ok={api_results[-1]['get_returns_all_missing']}",
            flush=True,
        )
    for seed in range(5):
        settled_results.append(
            chroma_settled_graph_for_seed(
                RUNTIME / "repro" / f"chroma_settled_seed{seed}", seed
            )
        )
        print(
            f"chroma settled seed {seed}: settled={settled_results[-1]['settled']} "
            f"missing={settled_results[-1]['missing_count']} "
            f"never={settled_results[-1]['graph_never_rows']} "
            f"partial={settled_results[-1]['graph_partial_rows']}",
            flush=True,
        )
    return {
        "issue": "chroma-core/chroma#7758",
        "pinned": {"chromadb": "1.5.9", "python": "3.12"},
        "default_settings": {
            "recipe": "4000 random 32-d vectors, delete 50%, upsert 30% of remaining; "
            "fresh client; each live row queried with its own embedding at n_results=1000",
            "seeds": api_results,
            "reproduced_seeds": sum(r["reproduced"] for r in api_results),
        },
        "settled_graph_check": {
            "recipe": "same workload with hnsw:sync_threshold=100 so files are settled; "
            "query misses checked against read-only graph classifier",
            "seeds": settled_results,
            "reproduced_seeds": sum(r["reproduced"] for r in settled_results),
        },
        "reproduced_seeds": sum(r["reproduced"] for r in api_results),
    }


def main() -> None:
    ensure_dirs()
    pg = run_pgvector()
    chroma = run_chroma()
    report = {
        "criterion": "S1",
        "environment": env_info(),
        "pgvector": pg,
        "chroma": chroma,
        "pgvector_reproduced_seeds": pg["reproduced_seeds"],
        "chroma_reproduced_seeds": chroma["reproduced_seeds"],
        "notes": {
            "pgvector_small_and_large": "both exact issue recipes run for 5 seeds; "
            "large-case reproduced_seeds is the gate count",
            "chroma_default": "default settings reproduce the API symptom; a "
            "settled sync_threshold=100 variant is also checked by the graph reader",
        },
    }
    path = write_report("repro.json", report)
    print(
        f"wrote {path}: pgvector_reproduced_seeds={report['pgvector_reproduced_seeds']} "
        f"chroma_reproduced_seeds={report['chroma_reproduced_seeds']}"
    )


if __name__ == "__main__":
    main()
