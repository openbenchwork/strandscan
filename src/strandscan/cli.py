"""Command-line interface for strandscan."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import __version__
from .graph import analyze_graph, strongly_connected
from .readers import read_index
from .repair import repair_graph, topology_digest


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _cmd_audit(args: argparse.Namespace) -> int:
    try:
        graph = read_index(args.engine, args.path)
    except (OSError, ValueError) as exc:
        print(f"strandscan: error: {exc}", file=sys.stderr)
        return 2
    audit = analyze_graph(graph)
    payload = {
        "engine": args.engine,
        "path": args.path,
        "async_note": "read-only audit; store/index file was not modified",
        "strongly_connected": bool(strongly_connected(graph)),
        "finding_count": audit.finding_count,
        "summary": audit.summary(),
    }
    if args.json:
        _print_json(payload)
    else:
        s = payload["summary"]
        print(f"engine: {args.engine}")
        print(f"nodes: {s['n_nodes']}  live_rows: {s['n_live_rows']}")
        print(
            f"fully_reachable: {s['full_reachable_rows']}  "
            f"never_reachable: {s['never_reachable_rows']}  "
            f"partially_reachable: {s['partially_reachable_rows']}"
        )
        print(f"strongly_connected: {payload['strongly_connected']}")
        if audit.never_tokens:
            sample = ", ".join(audit.never_tokens[:10])
            suffix = " ..." if len(audit.never_tokens) > 10 else ""
            print(f"never_reachable sample: {sample}{suffix}")
        if audit.partial_tokens:
            sample = ", ".join(audit.partial_tokens[:10])
            suffix = " ..." if len(audit.partial_tokens) > 10 else ""
            print(f"partially_reachable sample: {sample}{suffix}")
    if args.fail_on_findings and audit.finding_count > 0:
        return 1
    return 0


def _cmd_repair_plan(args: argparse.Namespace) -> int:
    try:
        graph = read_index(args.engine, args.path)
    except (OSError, ValueError) as exc:
        print(f"strandscan: error: {exc}", file=sys.stderr)
        return 2
    before_digest = topology_digest(graph)
    result = repair_graph(graph)
    after_digest = topology_digest(graph)
    summary = result.summary()
    payload = {
        "engine": args.engine,
        "path": args.path,
        "mode": "copy-only structural repair plan; original store/index not modified",
        "original_unchanged": before_digest == after_digest,
        "source_digest": before_digest,
        "summary": summary,
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"engine: {args.engine}")
        print(f"verified: {summary['verified']}")
        print(f"original_unchanged: {payload['original_unchanged']}")
        print(
            f"stranded_before: {summary['stranded_before']}  "
            f"restored_rows: {summary['restored_rows']}  "
            f"restoration_fraction: {summary['restoration_fraction']:.6f}"
        )
        print(
            f"previously_reachable_lost: {summary['previously_reachable_lost']}  "
            f"new_stranded_rows: {summary['new_stranded_rows']}  "
            f"edges_added: {summary['edges_added']}"
        )
        if summary["reasons"]:
            print("reasons: " + "; ".join(summary["reasons"]))
    if args.fail_if_not_restored and not (
        summary["verified"]
        and payload["original_unchanged"]
        and summary["previously_reachable_lost"] == 0
        and summary["new_stranded_rows"] == 0
    ):
        return 1
    return 0


def _cmd_versions(_args: argparse.Namespace) -> int:
    from .stores import versions

    payload = {
        "package": "strandscan",
        "version": __version__,
        **versions(),
    }
    _print_json(payload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strandscan",
        description=(
            "Read-only HNSW reachability auditor: list rows that can never be returned "
            "and verify copy-only structural repairs."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="read and audit an HNSW index/store")
    audit.add_argument(
        "--engine",
        required=True,
        choices=["faiss", "hnswlib", "chroma", "pgvector"],
    )
    audit.add_argument("--path", required=True, help="index file or Chroma/store path")
    audit.add_argument("--json", action="store_true")
    audit.add_argument("--fail-on-findings", action="store_true")
    audit.set_defaults(func=_cmd_audit)

    repair = sub.add_parser(
        "repair-plan",
        help="compute and verify a copy-only structural repair plan",
    )
    repair.add_argument(
        "--engine",
        required=True,
        choices=["faiss", "hnswlib", "chroma", "pgvector"],
    )
    repair.add_argument("--path", required=True)
    repair.add_argument("--json", action="store_true")
    repair.add_argument("--fail-if-not-restored", action="store_true")
    repair.set_defaults(func=_cmd_repair_plan)

    versions = sub.add_parser("versions", help="print pinned engine versions")
    versions.set_defaults(func=_cmd_versions)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
