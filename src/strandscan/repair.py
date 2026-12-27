"""Structural, copy-only repair for HNSW reachability findings.

Repair operates on a deep copy of a parsed :class:`~strandscan.graph.HnswGraph`.
It never mutates the input graph or the underlying store/index files.  The
repair strategy is deliberately minimal and reproducible:

* choose a fully reachable live anchor (prefer the graph entry point when it is
  a live fully reachable node, otherwise the lowest-index fully reachable node);
* chain edges from that anchor through every live node owning stranded rows
  (rows classified ``never_reachable`` or ``partially_reachable``), skipping
  edges that already exist.

Adding only edges cannot remove reachability from any previously reachable row.
Every stranded row's owning node becomes reachable from both the canonical entry
point and the entry envelope, and because all chained nodes are live the robust
(live-only expansion) closure includes them as well, so the rows become
``fully_reachable``.

This is a graph-level repair plan/verification, not an engine-native reindexer;
see ``docs/methodology.md`` for limitations.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from .graph import AuditResult, HnswGraph, analyze_graph


def copy_graph(graph: HnswGraph) -> HnswGraph:
    """Return a deep copy of ``graph`` with mutable nested structures copied."""
    return HnswGraph(
        engine=graph.engine,
        n_nodes=graph.n_nodes,
        entry=graph.entry,
        max_level=graph.max_level,
        level0=[list(nbrs) for nbrs in graph.level0],
        upper={
            lvl: {node: list(nbrs) for node, nbrs in adj.items()}
            for lvl, adj in graph.upper.items()
        },
        deleted=list(graph.deleted),
        node_tokens=[list(tokens) for tokens in graph.node_tokens],
        meta=json.loads(json.dumps(graph.meta, sort_keys=True, default=str)),
    )


def topology_digest(graph: HnswGraph) -> str:
    """Stable SHA-256 of the analysis-relevant topology and live-row ownership."""
    payload = {
        "engine": graph.engine,
        "n_nodes": graph.n_nodes,
        "entry": graph.entry,
        "max_level": graph.max_level,
        "level0": graph.level0,
        "upper": {str(k): graph.upper[k] for k in sorted(graph.upper)},
        "deleted": graph.deleted,
        "node_tokens": graph.node_tokens,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class RepairResult:
    graph: HnswGraph
    verified: bool
    reasons: list[str] = field(default_factory=list)
    anchor: int | None = None
    edges_added: int = 0
    before: AuditResult | None = None
    after: AuditResult | None = None
    stranded_before: list[str] = field(default_factory=list)
    stranded_after: list[str] = field(default_factory=list)
    restored_rows: list[str] = field(default_factory=list)
    previously_reachable_lost: list[str] = field(default_factory=list)
    previously_full_lost: list[str] = field(default_factory=list)
    new_stranded_rows: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        before = self.before
        after = self.after
        stranded_before = len(self.stranded_before)
        restored = len(self.restored_rows)
        return {
            "verified": bool(self.verified),
            "reasons": list(self.reasons),
            "engine": self.graph.engine,
            "n_nodes": self.graph.n_nodes,
            "n_live_rows": sum(len(t) for t in self.graph.node_tokens),
            "anchor": self.anchor,
            "edges_added": int(self.edges_added),
            "stranded_before": stranded_before,
            "stranded_before_never": len(before.never_tokens) if before else None,
            "stranded_before_partial": len(before.partial_tokens) if before else None,
            "stranded_after": len(self.stranded_after),
            "restored_rows": restored,
            "restoration_fraction": (restored / stranded_before) if stranded_before else 0.0,
            "previously_reachable_rows": (
                (before.n_live_rows - len(before.never_tokens)) if before else None
            ),
            "previously_reachable_lost": len(self.previously_reachable_lost),
            "previously_full_lost": len(self.previously_full_lost),
            "new_stranded_rows": len(self.new_stranded_rows),
            "findings_after": after.finding_count if after else None,
        }


def _all_live_tokens(graph: HnswGraph) -> set[str]:
    return {
        token
        for node, tokens in enumerate(graph.node_tokens)
        if not graph.deleted[node]
        for token in tokens
    }


def repair_graph(graph: HnswGraph) -> RepairResult:
    """Return a repaired deep copy of ``graph`` and before/after diagnostics."""
    before = analyze_graph(graph)
    repaired = copy_graph(graph)
    all_live = _all_live_tokens(graph)
    before_stranded = set(before.never_tokens) | set(before.partial_tokens)
    before_reachable = all_live - set(before.never_tokens)
    before_full = all_live - before_stranded

    if not before_stranded:
        after = analyze_graph(repaired)
        return RepairResult(
            graph=repaired,
            verified=True,
            reasons=[],
            before=before,
            after=after,
            stranded_before=[],
            stranded_after=[],
        )

    live_nodes = sorted(graph.live_nodes())
    token_to_node: dict[str, int] = {}
    for node in live_nodes:
        for token in graph.node_tokens[node]:
            token_to_node[token] = node

    stranded_nodes = sorted(
        {token_to_node[t] for t in before_stranded if t in token_to_node}
    )
    stranded_node_set = set(stranded_nodes)
    full_nodes = [node for node in live_nodes if node not in stranded_node_set]

    anchor: int | None = None
    if graph.entry in full_nodes:
        anchor = graph.entry
    elif full_nodes:
        anchor = full_nodes[0]
    elif graph.entry in live_nodes:
        anchor = graph.entry

    if anchor is None:
        after = analyze_graph(repaired)
        return RepairResult(
            graph=repaired,
            verified=False,
            reasons=["no reachable live anchor to repair from (entry tombstoned and no full node)"],
            before=before,
            after=after,
            stranded_before=sorted(before_stranded),
            stranded_after=sorted(set(after.never_tokens) | set(after.partial_tokens)),
        )

    edges_added = 0
    prev = anchor
    for node in stranded_nodes:
        if node == anchor:
            continue
        if node not in repaired.level0[prev]:
            repaired.level0[prev].append(node)
            edges_added += 1
        prev = node

    after = analyze_graph(repaired)
    after_stranded = set(after.never_tokens) | set(after.partial_tokens)
    after_reachable = all_live - set(after.never_tokens)
    after_full = all_live - after_stranded

    restored = sorted(before_stranded - after_stranded)
    lost_reachable = sorted(before_reachable - after_reachable)
    lost_full = sorted(before_full - after_full)
    new_stranded = sorted(after_stranded - before_stranded)

    reasons: list[str] = []
    if lost_reachable:
        reasons.append(f"{len(lost_reachable)} previously reachable rows became unreachable")
    if lost_full:
        reasons.append(
            f"{len(lost_full)} previously fully reachable rows stopped being fully reachable"
        )
    if new_stranded:
        reasons.append(f"{len(new_stranded)} rows newly stranded")
    verified = not reasons and stranded_nodes == sorted(token_to_node[t] for t in before_stranded)

    return RepairResult(
        graph=repaired,
        verified=verified,
        reasons=reasons,
        anchor=anchor,
        edges_added=edges_added,
        before=before,
        after=after,
        stranded_before=sorted(before_stranded),
        stranded_after=sorted(after_stranded),
        restored_rows=restored,
        previously_reachable_lost=lost_reachable,
        previously_full_lost=lost_full,
        new_stranded_rows=new_stranded,
    )
