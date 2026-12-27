"""Core graph model and reachability classification for HNSW indexes.

The analysis is read-only: it operates on a parsed graph and never mutates the
index or store it came from.  The search model is the standard HNSW traversal:

1. Start at the global entry point at ``max_level``.
2. Greedy descent through the upper layers can end at any node reachable from
   the entry point by following upper-layer edges in descending layer order.
   Our *entry envelope* takes the forward closure on each layer, ignoring the
   "strictly closer" rule, so it is a sound over-approximation of every
   possible layer-0 entry node.
3. At layer 0, search only visits neighbours of nodes it expands.  Expanding a
   tombstoned (deleted) node is engine-dependent, so we compute two closures:
   one that expands every node and one that expands only live nodes.

Classes for live rows (rows can be owned by one or more nodes, e.g. pgvector
elements hold up to 10 heap TIDs):

* ``never_reachable``: no layer-0 search from any possible entry node can visit
  the owning node, even when tombstoned nodes are traversed.
* ``partially_reachable``: visitable from some entry path, but not
  unconditionally: either it is only reachable from a proper subset of possible
  layer-0 entry nodes (not from the canonical entry point), or it depends on
  traversing tombstoned nodes.
* ``fully_reachable``: reachable from the canonical entry point and from the
  entry envelope without relying on tombstoned connectors.

There is no distance computation here, so these are structural statements about
the persisted graph, not a claim about any particular query's result.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable


class GraphFormatError(ValueError):
    """Raised when persisted graph bytes do not match a supported format."""


@dataclass
class HnswGraph:
    """Directed HNSW graph with row tokens attached to nodes.

    ``level0[u]`` is the layer-0 out-neighbour list for internal node ``u``.
    ``upper[lvl][u]`` is the out-neighbour list at 1-based layer ``lvl``.
    ``deleted[u]`` marks a tombstoned node (still a valid connector in some
    engines).  ``node_tokens[u]`` contains the live row identifiers owned by
    node ``u``; tombstoned or uncommitted nodes own no tokens.
    """

    engine: str
    n_nodes: int
    entry: int
    max_level: int
    level0: list[list[int]]
    upper: dict[int, dict[int, list[int]]] = field(default_factory=dict)
    deleted: list[bool] = field(default_factory=list)
    node_tokens: list[list[str]] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = self.n_nodes
        if self.n_nodes < 0:
            raise GraphFormatError("negative node count")
        if len(self.level0) != n:
            raise GraphFormatError("level0 length does not match n_nodes")
        if len(self.deleted) != n:
            raise GraphFormatError("deleted length does not match n_nodes")
        if len(self.node_tokens) != n:
            raise GraphFormatError("node_tokens length does not match n_nodes")
        if n:
            if not (0 <= self.entry < n):
                raise GraphFormatError(f"entry point {self.entry} out of range for {n} nodes")
            if self.max_level < 0:
                raise GraphFormatError("negative max_level")
            for u, neighbours in enumerate(self.level0):
                for v in neighbours:
                    if not (0 <= v < n):
                        raise GraphFormatError(f"layer-0 edge {u}->{v} out of range")
            for lvl, adj in self.upper.items():
                if lvl < 1 or lvl > self.max_level:
                    raise GraphFormatError(f"upper layer {lvl} outside 1..{self.max_level}")
                for u, neighbours in adj.items():
                    if not (0 <= u < n):
                        raise GraphFormatError(f"upper-layer node {u} out of range")
                    for v in neighbours:
                        if not (0 <= v < n):
                            raise GraphFormatError(f"layer-{lvl} edge {u}->{v} out of range")

    @property
    def n_live_rows(self) -> int:
        return sum(len(tokens) for tokens in self.node_tokens)

    def live_nodes(self) -> set[int]:
        return {
            i
            for i, tokens in enumerate(self.node_tokens)
            if tokens and not self.deleted[i]
        }


@dataclass
class AuditResult:
    engine: str
    n_nodes: int
    n_live_rows: int
    envelope_size: int
    reachable_rows: int
    never_tokens: list[str]
    partial_tokens: list[str]
    partial_tombstone_tokens: list[str]
    partial_entry_tokens: list[str]
    full_rows: int
    in_degree_zero_tokens: list[str]
    meta: dict = field(default_factory=dict)

    @property
    def never_count(self) -> int:
        return len(self.never_tokens)

    @property
    def partial_count(self) -> int:
        return len(self.partial_tokens)

    @property
    def finding_count(self) -> int:
        return self.never_count + self.partial_count

    def findings(self) -> dict:
        return {
            "never_reachable": list(self.never_tokens),
            "partially_reachable": list(self.partial_tokens),
        }

    def summary(self) -> dict:
        return {
            "engine": self.engine,
            "n_nodes": self.n_nodes,
            "n_live_rows": self.n_live_rows,
            "envelope_size": self.envelope_size,
            "reachable_rows": self.reachable_rows,
            "full_reachable_rows": self.full_rows,
            "never_reachable_rows": self.never_count,
            "partially_reachable_rows": self.partial_count,
            "partial_tombstone_dependent_rows": len(self.partial_tombstone_tokens),
            "partial_entry_dependent_rows": len(self.partial_entry_tokens),
            "finding_rows": self.finding_count,
            "in_degree_zero_rows": len(self.in_degree_zero_tokens),
            "never_reachable": list(self.never_tokens),
            "partially_reachable": list(self.partial_tokens),
            "partial_tombstone_dependent": list(self.partial_tombstone_tokens),
            "partial_entry_dependent": list(self.partial_entry_tokens),
            "in_degree_zero": list(self.in_degree_zero_tokens),
        }


def token_sort_key(token: str) -> tuple:
    """Sort numeric IDs numerically, everything else lexicographically."""
    try:
        return (0, int(token), token)
    except (TypeError, ValueError):
        return (1, 0, str(token))


def sorted_tokens(tokens: Iterable[str]) -> list[str]:
    return sorted(tokens, key=token_sort_key)


def _closure(
    level0: list[list[int]],
    seeds: Iterable[int],
    expand: Callable[[int], bool] | None = None,
) -> set[int]:
    """Forward closure from seeds; nodes are visited, and expanded if allowed."""
    seen: set[int] = set(seeds)
    queue: deque[int] = deque(u for u in seen if expand is None or expand(u))
    while queue:
        u = queue.popleft()
        for v in level0[u]:
            if v not in seen:
                seen.add(v)
                if expand is None or expand(v):
                    queue.append(v)
    return seen


def compute_envelope(graph: HnswGraph) -> set[int]:
    """Over-approximate possible layer-0 start nodes from greedy upper descent."""
    if graph.n_nodes == 0:
        return set()
    seeds: set[int] = {graph.entry}
    for lvl in range(graph.max_level, 0, -1):
        adj = graph.upper.get(lvl, {})
        seen: set[int] = set(seeds)
        queue: deque[int] = deque(seeds)
        while queue:
            u = queue.popleft()
            for v in adj.get(u, ()):
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
        seeds = seen
    return seeds


def analyze_graph(graph: HnswGraph) -> AuditResult:
    """Classify every live row of a parsed graph as never/partial/fully reachable."""
    if graph.n_nodes == 0:
        return AuditResult(
            engine=graph.engine,
            n_nodes=0,
            n_live_rows=0,
            envelope_size=0,
            reachable_rows=0,
            never_tokens=[],
            partial_tokens=[],
            partial_tombstone_tokens=[],
            partial_entry_tokens=[],
            full_rows=0,
            in_degree_zero_tokens=[],
            meta=dict(graph.meta),
        )

    live = graph.live_nodes()
    is_live = lambda u: u in live  # noqa: E731
    envelope = compute_envelope(graph)
    reach_union = _closure(graph.level0, envelope)
    robust = _closure(graph.level0, envelope, expand=is_live)
    canonical = _closure(graph.level0, {graph.entry})

    never_nodes = live - reach_union
    partial_tombstone_nodes = (live & reach_union) - robust
    partial_entry_nodes = (live & reach_union) - canonical
    partial_nodes = (live & reach_union) - (robust & canonical)
    full_nodes = (live & reach_union) & robust & canonical

    def tokens(nodes: set[int]) -> list[str]:
        out: list[str] = []
        for node in nodes:
            out.extend(graph.node_tokens[node])
        return sorted_tokens(out)

    indeg = [0] * graph.n_nodes
    for neighbours in graph.level0:
        for v in neighbours:
            indeg[v] += 1
    in_degree_zero = sorted_tokens(
        token for node in live if indeg[node] == 0 for token in graph.node_tokens[node]
    )

    never_tokens = tokens(never_nodes)
    partial_tokens = tokens(partial_nodes)
    partial_tombstone_tokens = tokens(partial_tombstone_nodes)
    partial_entry_tokens = tokens(partial_entry_nodes)
    full_rows = sum(len(graph.node_tokens[node]) for node in full_nodes)
    reachable_rows = sum(len(graph.node_tokens[node]) for node in live & reach_union)

    return AuditResult(
        engine=graph.engine,
        n_nodes=graph.n_nodes,
        n_live_rows=graph.n_live_rows,
        envelope_size=len(envelope),
        reachable_rows=reachable_rows,
        never_tokens=never_tokens,
        partial_tokens=partial_tokens,
        partial_tombstone_tokens=partial_tombstone_tokens,
        partial_entry_tokens=partial_entry_tokens,
        full_rows=full_rows,
        in_degree_zero_tokens=in_degree_zero,
        meta=dict(graph.meta),
    )


def reachable_tokens(graph: HnswGraph) -> set[str]:
    """All live row tokens structurally reachable from the entry envelope."""
    if graph.n_nodes == 0:
        return set()
    live = graph.live_nodes()
    reach = _closure(graph.level0, compute_envelope(graph)) & live
    return {token for node in reach for token in graph.node_tokens[node]}


def classify_tokens(graph: HnswGraph) -> dict[str, str]:
    """Map every live token to one of never/partial/full."""
    result = analyze_graph(graph)
    classes: dict[str, str] = {}
    for token in result.never_tokens:
        classes[token] = "never_reachable"
    for token in result.partial_tokens:
        classes[token] = "partially_reachable"
    # Everything else that is live is fully reachable.
    never_set = set(result.never_tokens)
    partial_set = set(result.partial_tokens)
    for tokens in graph.node_tokens:
        for token in tokens:
            if token not in never_set and token not in partial_set:
                classes[token] = "fully_reachable"
    return classes


def strongly_connected(graph: HnswGraph) -> bool:
    """True if every live node can reach every other live node in layer 0."""
    live = graph.live_nodes()
    if not live:
        return True
    # Quick complete-ish check is avoided; run BFS from each live node.
    for start in live:
        seen = {start}
        queue: deque[int] = deque([start])
        while queue:
            u = queue.popleft()
            for v in graph.level0[u]:
                if v in live and v not in seen:
                    seen.add(v)
                    queue.append(v)
        if seen != live:
            return False
    return True
