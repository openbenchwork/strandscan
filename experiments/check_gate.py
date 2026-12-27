#!/usr/bin/env python3
"""Evaluate the pre-registered strandscan gate from checked-in real-run reports.

Usage:
  uv run python experiments/check_gate.py            # write reports/gate.json
  uv run python experiments/check_gate.py --check    # verify freshness + gate passed

Exit codes: 0 gate passed (or --check matched and passed), 1 --check mismatch or
failed gate, 2 gate failed while writing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _load(name: str) -> dict[str, Any] | None:
    path = REPORTS / name
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def build_gate() -> dict[str, Any]:
    repro = _load("repro.json")
    precision = _load("precision.json")
    recall = _load("recall.json")
    repair = _load("repair.json")
    controls = _load("controls.json")

    criteria: list[dict[str, Any]] = []
    kills: list[dict[str, Any]] = []

    # S1: reproduce pgvector #1094 and Chroma #7758, >=5 seeds each.
    if repro is None:
        s1_obs: Any = {"missing": "reports/repro.json"}
        s1_pass = False
        pg_seeds = chroma_seeds = None
    else:
        pg_seeds = repro.get("pgvector_reproduced_seeds")
        chroma_seeds = repro.get("chroma_reproduced_seeds")
        s1_obs = {
            "pgvector_reproduced_seeds": pg_seeds,
            "chroma_reproduced_seeds": chroma_seeds,
            "pgvector_issue": (repro.get("pgvector") or {}).get("issue"),
            "chroma_issue": (repro.get("chroma") or {}).get("issue"),
            "chromadb_pinned": (repro.get("chroma") or {})
            .get("pinned", {})
            .get("chromadb"),
            "pgvector_pinned_extension": (repro.get("pgvector") or {})
            .get("pinned", {})
            .get("extension_version"),
        }
        s1_pass = (
            isinstance(pg_seeds, int)
            and pg_seeds >= 5
            and isinstance(chroma_seeds, int)
            and chroma_seeds >= 5
        )
    criteria.append(
        {
            "id": "S1",
            "description": (
                "Reproduce pgvector #1094 and Chroma #7758 on pinned versions, >=5 seeds each"
            ),
            "threshold": {"pgvector_reproduced_seeds": ">=5", "chroma_reproduced_seeds": ">=5"},
            "observed": s1_obs,
            "passed": bool(s1_pass),
        }
    )

    # S2: >=150 indexes across 3 engines; no never-reachable row returned by self-search.
    if precision is None:
        s2_obs: Any = {"missing": "reports/precision.json"}
        s2_pass = False
        never_returned = None
        total_indexes = None
    else:
        summary = precision.get("summary") or {}
        total_indexes = summary.get("total_indexes")
        never_returned = summary.get("never_reachable_returned_unique")
        s2_obs = {
            "total_indexes": total_indexes,
            "engine_family_count": summary.get("engine_family_count"),
            "engine_families": summary.get("engine_families"),
            "engine_counts": summary.get("engine_counts"),
            "never_reachable_returned_unique": never_returned,
            "never_reachable_returned_pairs": summary.get("never_reachable_returned_pairs"),
            "total_self_search_queries": summary.get("total_self_search_queries"),
            "total_graph_never_rows": summary.get("total_graph_never_rows"),
            "total_graph_partial_rows": summary.get("total_graph_partial_rows"),
        }
        s2_pass = (
            isinstance(total_indexes, int)
            and total_indexes >= 150
            and isinstance(summary.get("engine_family_count"), int)
            and summary.get("engine_family_count") >= 3
            and isinstance(never_returned, int)
            and never_returned == 0
            and summary.get("never_reachable_returned_pairs") == 0
        )
    criteria.append(
        {
            "id": "S2",
            "description": (
                ">=150 indexes across 3 engines; no never-reachable row returned by "
                "exhaustive-width self-search"
            ),
            "threshold": {
                "total_indexes": ">=150",
                "engine_family_count": ">=3",
                "never_reachable_returned_unique": 0,
            },
            "observed": s2_obs,
            "passed": bool(s2_pass),
        }
    )

    # S3: explain >=99% of exhaustive self-search misses.
    if recall is None:
        s3_obs: Any = {"missing": "reports/recall.json"}
        s3_pass = False
    else:
        misses = recall.get("total_self_search_misses")
        explained = recall.get("misses_explained")
        frac = recall.get("explained_fraction")
        s3_obs = {
            "total_self_search_misses": misses,
            "misses_explained": explained,
            "misses_never": recall.get("misses_never"),
            "misses_partial": recall.get("misses_partial"),
            "misses_unexplained": recall.get("misses_unexplained"),
            "explained_fraction": frac,
        }
        s3_pass = (
            isinstance(misses, int)
            and misses > 0
            and isinstance(explained, int)
            and isinstance(frac, (int, float))
            and frac >= 0.99
            and recall.get("misses_unexplained", 0) <= int(misses * 0.01)
        )
    criteria.append(
        {
            "id": "S3",
            "description": "Explain >=99% of exhaustive-width self-search misses",
            "threshold": {"explained_fraction": ">=0.99"},
            "observed": s3_obs,
            "passed": bool(s3_pass),
        }
    )

    # S4: repair restores >=95% stranded rows, loses no previously reachable row;
    # duplicate-vector cases reported separately.
    if repair is None:
        s4_obs: Any = {"missing": "reports/repair.json"}
        s4_pass = False
        repair_new_cases = None
        repair_total_cases = None
    else:
        nondup = repair.get("non_duplicate") or {}
        dup = repair.get("duplicate_vector_cases") or {}
        overall = repair.get("overall") or {}
        repair_new_cases = overall.get("new_stranded_cases")
        repair_total_cases = overall.get("cases")
        s4_obs = {
            "non_duplicate_cases": nondup.get("cases"),
            "non_duplicate_stranded_before": nondup.get("stranded_rows_before"),
            "non_duplicate_restored": nondup.get("restored_rows"),
            "non_duplicate_restoration_fraction": nondup.get("restoration_fraction"),
            "non_duplicate_previously_reachable_lost": nondup.get("previously_reachable_lost"),
            "non_duplicate_new_stranded_rows": nondup.get("new_stranded_rows"),
            "duplicate_vector_cases": dup.get("cases"),
            "duplicate_vector_stranded_before": dup.get("stranded_rows_before"),
            "duplicate_vector_restored": dup.get("restored_rows"),
            "duplicate_vector_restoration_fraction": dup.get("restoration_fraction"),
            "duplicate_vector_reported_separately": dup.get("reported_separately"),
            "overall_cases": overall.get("cases"),
            "overall_new_stranded_cases": repair_new_cases,
            "overall_new_stranded_case_fraction": overall.get("new_stranded_case_fraction"),
            "original_graphs_unchanged": overall.get("original_graphs_unchanged"),
        }
        s4_pass = (
            isinstance(nondup.get("cases"), int)
            and nondup.get("cases", 0) > 0
            and isinstance(nondup.get("stranded_rows_before"), int)
            and nondup.get("stranded_rows_before", 0) > 0
            and isinstance(nondup.get("restoration_fraction"), (int, float))
            and nondup.get("restoration_fraction", 0.0) >= 0.95
            and nondup.get("previously_reachable_lost") == 0
            and nondup.get("new_stranded_rows") == 0
            and bool(nondup.get("all_cases_verified"))
            and dup.get("reported_separately") is True
            and isinstance(dup.get("cases"), int)
            and dup.get("cases", 0) > 0
            and overall.get("original_graphs_unchanged") == overall.get("cases")
        )
    criteria.append(
        {
            "id": "S4",
            "description": (
                "Repair restores >=95% stranded rows and loses no previously reachable "
                "row (duplicate-vector cases reported separately)"
            ),
            "threshold": {
                "restoration_fraction": ">=0.95",
                "previously_reachable_lost": 0,
                "duplicate_vector_cases": "reported separately",
            },
            "observed": s4_obs,
            "passed": bool(s4_pass),
        }
    )

    # S5: zero findings on >=50 fully connected controls.
    if controls is None:
        s5_obs: Any = {"missing": "reports/controls.json"}
        s5_pass = False
    else:
        total = controls.get("total_controls")
        zero = controls.get("zero_finding_controls")
        strong = controls.get("strongly_connected_controls")
        findings = controls.get("total_findings")
        s5_obs = {
            "total_controls": total,
            "zero_finding_controls": zero,
            "strongly_connected_controls": strong,
            "total_findings": findings,
            "synthetic_complete_controls": controls.get("synthetic_complete_controls"),
            "real_engine_controls": controls.get("real_engine_controls"),
        }
        s5_pass = (
            isinstance(total, int)
            and total >= 50
            and zero == total
            and strong == total
            and findings == 0
        )
    criteria.append(
        {
            "id": "S5",
            "description": "Zero findings on >=50 fully connected controls",
            "threshold": {"total_controls": ">=50", "total_findings": 0},
            "observed": s5_obs,
            "passed": bool(s5_pass),
        }
    )

    # Kill criteria
    k1_triggered = not (
        isinstance(pg_seeds, int)
        and pg_seeds >= 5
        and isinstance(chroma_seeds, int)
        and chroma_seeds >= 5
    )
    kills.append(
        {
            "id": "K1",
            "description": "Either cited failure does not reproduce (>=5 seeds each)",
            "observed": {
                "pgvector_reproduced_seeds": pg_seeds,
                "chroma_reproduced_seeds": chroma_seeds,
            },
            "triggered": bool(k1_triggered),
        }
    )
    if (
        isinstance(repair_new_cases, int)
        and isinstance(repair_total_cases, int)
        and repair_total_cases > 0
    ):
        strand_case_fraction = repair_new_cases / repair_total_cases
    else:
        strand_case_fraction = None
    k2_triggered = bool(
        strand_case_fraction is None or strand_case_fraction > 0.01
    )
    kills.append(
        {
            "id": "K2",
            "description": "Repair strands new rows in >1% of cases",
            "observed": {
                "new_stranded_cases": repair_new_cases,
                "total_cases": repair_total_cases,
                "new_stranded_case_fraction": (
                    round(strand_case_fraction, 6) if strand_case_fraction is not None else None
                ),
            },
            "triggered": bool(k2_triggered),
        }
    )

    all_success_passed = all(c["passed"] for c in criteria)
    kill_triggered = any(k["triggered"] for k in kills)
    return {
        "format": "strandscan.gate/v1",
        "criteria": criteria,
        "kill_criteria": kills,
        "all_success_passed": bool(all_success_passed),
        "kill_triggered": bool(kill_triggered),
        "gate_passed": bool(all_success_passed and not kill_triggered),
    }


def render(gate: dict[str, Any]) -> str:
    return json.dumps(gate, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    gate = build_gate()
    out = REPORTS / "gate.json"
    text = render(gate)
    if args.check:
        if not out.is_file():
            print("reports/gate.json missing", file=sys.stderr)
            return 1
        if out.read_text(encoding="utf-8") != text:
            print("reports/gate.json is stale relative to reports", file=sys.stderr)
            return 1
        if not gate["gate_passed"]:
            print("gate is fresh but gate_passed=false", file=sys.stderr)
            return 1
        print(json.dumps({"fresh": True, "gate_passed": True}))
        return 0
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "gate_passed": gate["gate_passed"],
                "all_success_passed": gate["all_success_passed"],
                "kill_triggered": gate["kill_triggered"],
            }
        )
    )
    for c in gate["criteria"]:
        observed = json.dumps(c["observed"], sort_keys=True)
        print(f"  {c['id']}: passed={c['passed']} observed={observed}")
    for k in gate["kill_criteria"]:
        observed = json.dumps(k["observed"], sort_keys=True)
        print(f"  {k['id']}: triggered={k['triggered']} observed={observed}")
    return 0 if gate["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
