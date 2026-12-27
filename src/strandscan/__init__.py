"""strandscan: read-only HNSW reachability audit with copy-repair."""

from .graph import (
    AuditResult,
    GraphFormatError,
    HnswGraph,
    analyze_graph,
    classify_tokens,
    compute_envelope,
    reachable_tokens,
    strongly_connected,
)
from .repair import RepairResult, copy_graph, repair_graph, topology_digest

__version__ = "0.1.0"

__all__ = [
    "AuditResult",
    "GraphFormatError",
    "HnswGraph",
    "analyze_graph",
    "classify_tokens",
    "compute_envelope",
    "reachable_tokens",
    "strongly_connected",
    "RepairResult",
    "copy_graph",
    "repair_graph",
    "topology_digest",
    "__version__",
]
