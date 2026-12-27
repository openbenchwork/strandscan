"""Offline tests for graph classification and copy-only structural repair."""

from __future__ import annotations

import pytest

from strandscan import (
    GraphFormatError,
    HnswGraph,
    analyze_graph,
    classify_tokens,
    compute_envelope,
    copy_graph,
    reachable_tokens,
    repair_graph,
    strongly_connected,
    topology_digest,
)


def _graph(level0, *, entry=0, upper=None, deleted=None, tokens=None, max_level=0):
    n = len(level0)
    return HnswGraph(
        engine="test",
        n_nodes=n,
        entry=entry,
        max_level=max_level,
        level0=level0,
        upper=upper or {},
        deleted=deleted if deleted is not None else [False] * n,
        node_tokens=tokens if tokens is not None else [[str(i)] for i in range(n)],
    )


def test_graph_validation_fails_closed() -> None:
    with pytest.raises(GraphFormatError):
        HnswGraph(
            engine="test",
            n_nodes=2,
            entry=0,
            max_level=0,
            level0=[[1]],
            deleted=[False, False],
            node_tokens=[["0"], ["1"]],
        )
    with pytest.raises(GraphFormatError):
        HnswGraph(
            engine="test",
            n_nodes=2,
            entry=0,
            max_level=0,
            level0=[[2], [0]],
            deleted=[False, False],
            node_tokens=[["0"], ["1"]],
        )
    with pytest.raises(GraphFormatError):
        HnswGraph(
            engine="test",
            n_nodes=2,
            entry=5,
            max_level=0,
            level0=[[], []],
            deleted=[False, False],
            node_tokens=[["0"], ["1"]],
        )


def test_complete_graph_is_safe_and_strongly_connected() -> None:
    graph = _graph([[1, 2], [0, 2], [0, 1]])
    audit = analyze_graph(graph)
    assert audit.finding_count == 0
    assert audit.full_rows == 3
    assert strongly_connected(graph) is True
    assert compute_envelope(graph) == {0}
    assert reachable_tokens(graph) == {"0", "1", "2"}
    assert set(classify_tokens(graph).values()) == {"fully_reachable"}


def test_never_reachable_detection_and_repair_on_copy() -> None:
    graph = _graph([[1], [0], [3], [2], [0]])
    audit = analyze_graph(graph)
    assert sorted(audit.never_tokens) == ["2", "3", "4"]
    assert audit.partial_tokens == []
    assert strongly_connected(graph) is False
    before_digest = topology_digest(graph)
    original_level0 = [list(x) for x in graph.level0]

    result = repair_graph(graph)
    assert result.verified is True
    assert result.anchor == 0
    assert result.restored_rows == ["2", "3", "4"]
    assert result.previously_reachable_lost == []
    assert result.new_stranded_rows == []
    assert result.after is not None and result.after.finding_count == 0
    assert result.after.full_rows == 5
    assert result.graph is not graph
    assert graph.level0 == original_level0
    assert topology_digest(graph) == before_digest
    assert result.graph.level0 != original_level0


def test_partial_entry_rows_repaired() -> None:
    # Node 3 is in the upper-layer envelope (entry 0 -> 3 on layer 1), so it is
    # reachable from the envelope but not from the canonical entry point alone.
    graph = _graph(
        [[1], [0, 2], [1], [2]],
        entry=0,
        max_level=1,
        upper={1: {0: [3]}},
    )
    audit = analyze_graph(graph)
    assert audit.never_count == 0
    assert sorted(audit.partial_tokens) == ["3"]
    result = repair_graph(graph)
    assert result.verified is True
    assert result.restored_rows == ["3"]
    assert result.after is not None
    assert result.after.finding_count == 0
    assert result.previously_reachable_lost == []


def test_repair_noop_on_clean_graph_and_copy_is_independent() -> None:
    graph = _graph([[1], [0]])
    result = repair_graph(graph)
    assert result.verified is True
    assert result.stranded_before == []
    assert result.edges_added == 0
    clone = copy_graph(graph)
    clone.level0[0].append(99 if False else 1)  # modifying copy must not touch original
    assert clone is not graph
    assert clone.level0 is not graph.level0
    assert graph.level0 == [[1], [0]]


def test_repair_reports_unrepairable_without_live_anchor() -> None:
    # Entry node is tombstoned and there is no live edge from any reachable node.
    graph = _graph(
        [[], [], []],
        entry=0,
        deleted=[True, False, False],
        tokens=[[], ["1"], ["2"]],
    )
    audit = analyze_graph(graph)
    assert sorted(audit.never_tokens) == ["1", "2"]
    result = repair_graph(graph)
    assert result.verified is False
    assert result.anchor is None
    assert result.reasons


def test_tombstoned_connector_partial_classification() -> None:
    # Live nodes 0 and 2 connect only through tombstoned node 1; node 2 is
    # reachable from the entry union but not robustly without tombstone expansion.
    graph = _graph(
        [[1], [2], []],
        entry=0,
        deleted=[False, True, False],
        tokens=[["0"], [], ["2"]],
    )
    audit = analyze_graph(graph)
    assert audit.never_count == 0
    assert "2" in audit.partial_tokens
    result = repair_graph(graph)
    assert result.verified is True
    assert result.after is not None and result.after.finding_count == 0
