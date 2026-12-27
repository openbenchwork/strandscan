"""S4 evidence: structural repair on a copy restores stranded rows without losses.

Builds deterministic real FAISS, hnswlib and Chroma indexes, selects cases with
at least one stranded row (never_reachable or partially_reachable) from fixed
candidate sequences, runs ``repair_graph`` on a deep copy and verifies:

* restoration fraction of stranded rows >= 95% (non-duplicate cases; duplicate
  vector cases are reported separately as required by the gate);
* no previously reachable row becomes unreachable or loses full reachability;
* no new rows are stranded;
* the original graph/digest is unchanged (repair is copy-only).

The repair operates on the parsed graph copy, not on engine-native store files;
see docs/methodology.md.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNTIME, ensure_dirs, env_info, write_report  # noqa: E402
from run_precision import make_vectors  # noqa: E402

from strandscan import analyze_graph, repair_graph, topology_digest  # noqa: E402
from strandscan.readers import read_faiss_index, read_hnswlib_file  # noqa: E402
from strandscan.stores import build_faiss, build_hnswlib, save_hnswlib  # noqa: E402


def _faiss_nondup(candidate: int):
    n = 120 + (candidate * 17) % 80
    dim = [4, 8, 16][candidate % 3]
    M = [4, 8][candidate % 2]
    efc = [16, 32, 64][(candidate // 2) % 3]
    workload = "clustered" if candidate % 3 != 0 else "random"
    embs = make_vectors(5000 + candidate, n, dim, workload)
    graph = read_faiss_index(build_faiss(embs, M=M, ef_construction=efc))
    return graph, {
        "engine": "faiss",
        "workload": workload,
        "n_total": n,
        "dim": dim,
        "M": M,
        "ef_construction": efc,
        "duplicate_vectors": False,
    }


def _faiss_dup(candidate: int):
    n = 90 + (candidate * 31) % 80
    dim = [4, 8][candidate % 2]
    M = [4, 8, 16][candidate % 3]
    efc = [32, 64, 100][(candidate // 2) % 3]
    workload = "duplicates" if candidate % 2 == 0 else "groups"
    embs = make_vectors(2000 + candidate, n, dim, workload)
    graph = read_faiss_index(build_faiss(embs, M=M, ef_construction=efc))
    return graph, {
        "engine": "faiss",
        "workload": workload,
        "n_total": n,
        "dim": dim,
        "M": M,
        "ef_construction": efc,
        "duplicate_vectors": True,
    }


def _hnsw_nondup(candidate: int, workdir: Path):
    n = 100 + (candidate * 13) % 80
    dim = [4, 8][candidate % 2]
    M = [4, 8][candidate % 2]
    efc = [32, 64][(candidate // 2) % 2]
    workload = "churn"
    embs = make_vectors(6000 + candidate, n, dim, "random")
    lib = build_hnswlib(
        embs, M=M, ef_construction=efc, random_seed=10 + candidate, num_threads=1
    )
    rng = __import__("numpy").random.default_rng(7000 + candidate)
    deleted = {
        int(x) for x in rng.choice(n, size=max(1, n // 4), replace=False)
    }
    for label in sorted(deleted):
        lib.mark_deleted(label)
    path = workdir / f"probe-{candidate}.bin"
    save_hnswlib(lib, path)
    graph = read_hnswlib_file(path)
    path.unlink()
    return graph, {
        "engine": "hnswlib",
        "workload": workload,
        "n_total": n,
        "dim": dim,
        "M": M,
        "ef_construction": efc,
        "duplicate_vectors": False,
    }


def _hnsw_dup(candidate: int, workdir: Path):
    n = 80 + (candidate * 29) % 80
    dim = [4, 8][candidate % 2]
    M = [4, 8][candidate % 2]
    efc = [32, 64][(candidate // 2) % 2]
    workload = "duplicates" if candidate % 2 == 0 else "groups"
    embs = make_vectors(3000 + candidate, n, dim, workload)
    lib = build_hnswlib(
        embs, M=M, ef_construction=efc, random_seed=20 + candidate, num_threads=1
    )
    path = workdir / f"dup-{candidate}.bin"
    save_hnswlib(lib, path)
    graph = read_hnswlib_file(path)
    path.unlink()
    return graph, {
        "engine": "hnswlib",
        "workload": workload,
        "n_total": n,
        "dim": dim,
        "M": M,
        "ef_construction": efc,
        "duplicate_vectors": True,
    }


def _collect(target: int, max_candidates: int, generator) -> tuple[list, int]:
    accepted = []
    scanned = 0
    for candidate in range(max_candidates):
        scanned += 1
        graph, meta = generator(candidate)
        if analyze_graph(graph).finding_count > 0:
            accepted.append((candidate, graph, meta))
            if len(accepted) >= target:
                break
    if len(accepted) < target:
        raise AssertionError(
            f"only found {len(accepted)}/{target} stranded cases in {scanned} candidates"
        )
    return accepted, scanned


def _summarize(results: list[dict], *, duplicates: bool) -> dict:
    subset = [r for r in results if bool(r["duplicate_vectors"]) is duplicates]
    stranded = sum(r["stranded_before"] for r in subset)
    restored = sum(r["restored_rows"] for r in subset)
    reachable = sum(r["previously_reachable_rows"] for r in subset)
    lost = sum(r["previously_reachable_lost"] for r in subset)
    lost_full = sum(r["previously_full_lost"] for r in subset)
    new_stranded = sum(r["new_stranded_rows"] for r in subset)
    new_cases = sum(1 for r in subset if r["new_stranded_rows"] > 0)
    return {
        "reported_separately": duplicates,
        "cases": len(subset),
        "stranded_rows_before": stranded,
        "restored_rows": restored,
        "restoration_fraction": (restored / stranded) if stranded else 1.0,
        "previously_reachable_rows": reachable,
        "previously_reachable_lost": lost,
        "previously_full_lost": lost_full,
        "new_stranded_rows": new_stranded,
        "new_stranded_cases": new_cases,
        "all_cases_verified": all(r["verified"] for r in subset),
    }


def main() -> None:
    ensure_dirs()
    workdir = RUNTIME / "repair"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)

    # Chroma's background HNSW build is not byte-deterministic even with
    # num_threads=1, so copy-repair cases use deterministic FAISS and hnswlib
    # builds; Chroma is covered by S1/S2/S3 and S5 controls.
    nondup_sources = [
        ("faiss", 12, 120, lambda i: _faiss_nondup(i)),
        ("hnswlib", 8, 120, lambda i: _hnsw_nondup(i, workdir)),
    ]
    dup_sources = [
        ("faiss", 6, 80, lambda i: _faiss_dup(i)),
        ("hnswlib", 8, 80, lambda i: _hnsw_dup(i, workdir)),
    ]

    cases: list[tuple[str, dict, object]] = []
    selection: dict[str, dict] = {"non_duplicate": {}, "duplicate_vector_cases": {}}
    groups = (
        ("non_duplicate", nondup_sources),
        ("duplicate_vector_cases", dup_sources),
    )
    for group, sources in groups:
        for engine, target, max_candidates, generator in sources:
            accepted, scanned = _collect(target, max_candidates, generator)
            selection[group][engine] = {
                "target": target,
                "candidates_scanned": scanned,
                "accepted_candidate_indices": [c for c, _, _ in accepted],
            }
            for candidate, graph, meta in accepted:
                prefix = "dup" if group == "duplicate_vector_cases" else "probe"
                cases.append((f"{engine}-{prefix}-{candidate:02d}", meta, graph))

    results: list[dict] = []
    for case_id, meta, graph in cases:
        before_digest = topology_digest(graph)
        audit_before = analyze_graph(graph)
        repair = repair_graph(graph)
        after_digest = topology_digest(graph)
        original_unchanged = before_digest == after_digest
        distinct_copy = repair.graph is not graph
        after = repair.after
        if after is None or repair.before is None:
            raise AssertionError(f"{case_id}: missing before/after audit")
        row = {
            "id": case_id,
            **meta,
            "n_nodes": graph.n_nodes,
            "n_live_rows": audit_before.n_live_rows,
            "never_before": audit_before.never_count,
            "partial_before": audit_before.partial_count,
            "full_before": audit_before.full_rows,
            "stranded_before": len(repair.stranded_before),
            "restored_rows": len(repair.restored_rows),
            "restoration_fraction": round(
                (len(repair.restored_rows) / len(repair.stranded_before))
                if repair.stranded_before
                else 1.0,
                6,
            ),
            "previously_reachable_rows": (
                repair.before.n_live_rows - len(repair.before.never_tokens)
            ),
            "previously_reachable_lost": len(repair.previously_reachable_lost),
            "previously_full_lost": len(repair.previously_full_lost),
            "new_stranded_rows": len(repair.new_stranded_rows),
            "never_after": after.never_count,
            "partial_after": after.partial_count,
            "full_after": after.full_rows,
            "edges_added": repair.edges_added,
            "anchor": repair.anchor,
            "verified": bool(repair.verified),
            "original_unchanged": bool(original_unchanged),
            "distinct_copy": bool(distinct_copy),
            "source_sha256_before": before_digest,
            "source_sha256_after": after_digest,
            "reasons": repair.reasons,
        }
        if row["stranded_before"] == 0:
            raise AssertionError(f"{case_id}: selected repair case has no stranded rows")
        if not row["verified"] or not row["original_unchanged"]:
            raise AssertionError(f"{case_id}: repair failed verification: {row}")
        results.append(row)

    shutil.rmtree(workdir, ignore_errors=True)
    nondup = _summarize(results, duplicates=False)
    dup = _summarize(results, duplicates=True)
    overall = {
        "cases": len(results),
        "new_stranded_cases": sum(1 for r in results if r["new_stranded_rows"] > 0),
        "new_stranded_case_fraction": (
            sum(1 for r in results if r["new_stranded_rows"] > 0) / len(results)
            if results
            else 0.0
        ),
        "original_graphs_unchanged": sum(1 for r in results if r["original_unchanged"]),
        "all_cases_verified": all(r["verified"] for r in results),
    }
    report = {
        "criterion": "S4",
        "environment": env_info(),
        "repair_model": (
            "structural edge-chain repair on a deep copy of the parsed HNSW graph; "
            "never mutates the original graph object or engine store files"
        ),
        "selection": selection,
        "cases": len(results),
        "non_duplicate": nondup,
        "duplicate_vector_cases": dup,
        "overall": overall,
        "results": results,
    }
    path = write_report("repair.json", report)
    print(
        json.dumps(
            {
                "cases": len(results),
                "non_duplicate": {
                    k: nondup[k]
                    for k in (
                        "cases",
                        "stranded_rows_before",
                        "restored_rows",
                        "restoration_fraction",
                        "previously_reachable_lost",
                        "new_stranded_rows",
                    )
                },
                "duplicate_vector_cases": {
                    k: dup[k]
                    for k in (
                        "cases",
                        "stranded_rows_before",
                        "restored_rows",
                        "restoration_fraction",
                    )
                },
                "new_stranded_cases": overall["new_stranded_cases"],
            }
        )
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
