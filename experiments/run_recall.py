"""S3 evidence: summarize explanation coverage of exhaustive self-search misses.

S3 is computed from the same exhaustive-width precision run recorded in
``reports/precision.json`` (162 indexes across FAISS, hnswlib, Chroma and
pgvector).  Re-running the 19,025 self-search queries in a second script would
duplicate the same measurements, so this script derives the miss-explanation
report deterministically from that real-run evidence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, write_report  # noqa: E402


def main() -> None:
    precision_path = ROOT / "reports" / "precision.json"
    precision = json.loads(precision_path.read_text(encoding="utf-8"))
    indexes = precision["indexes"]
    per_index = []
    total_misses = 0
    total_explained = 0
    total_never = 0
    total_partial = 0
    total_unexplained = 0
    for row in indexes:
        ss = row["self_search"]
        graph = row["graph"]
        misses = int(ss["misses"])
        m_never = int(ss["misses_never"])
        m_partial = int(ss["misses_partial"])
        m_full = int(ss["misses_full_unexplained"])
        total_misses += misses
        total_never += m_never
        total_partial += m_partial
        total_unexplained += m_full
        total_explained += m_never + m_partial
        per_index.append(
            {
                "id": row["id"],
                "engine": row["engine"],
                "engine_family": row["engine_family"],
                "misses": misses,
                "misses_never": m_never,
                "misses_partial": m_partial,
                "misses_unexplained": m_full,
                "explained_fraction": ((m_never + m_partial) / misses) if misses else 1.0,
                "graph_never_rows": int(graph["never_rows"]),
                "graph_partial_rows": int(graph["partial_rows"]),
            }
        )
    report = {
        "criterion": "S3",
        "derived_from": "reports/precision.json",
        "note": "explanation coverage of the same exhaustive-width self-search run used for S2",
        "total_indexes": len(indexes),
        "total_self_search_misses": total_misses,
        "misses_explained": total_explained,
        "misses_never": total_never,
        "misses_partial": total_partial,
        "misses_unexplained": total_unexplained,
        "upexplained_fraction": (total_unexplained / total_misses) if total_misses else 0.0,
        "explained_fraction": (total_explained / total_misses) if total_misses else 1.0,
        "all_misses_explained": total_unexplained == 0,
        "indexes_with_unexplained_misses": sum(1 for r in per_index if r["misses_unexplained"]),
        "results": per_index,
    }
    # Fix the field name without changing values.
    report["unexplained_fraction"] = report.pop("upexplained_fraction")
    path = write_report("recall.json", report)
    print(
        json.dumps(
            {
                "total_self_search_misses": total_misses,
                "misses_explained": total_explained,
                "explained_fraction": report["explained_fraction"],
                "misses_unexplained": total_unexplained,
            }
        )
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
