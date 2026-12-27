# Changelog

## [0.1.0] - 2026-12-27

Initial public release.

### Added

- Read-only HNSW graph readers for FAISS (`IndexHNSW` in memory/file), hnswlib
  persisted files, Chroma 1.5.9 persisted segments and pgvector 0.8.7 on-disk pages,
  with strict format validation and tombstone/label handling.
- Reachability classifier: entry-envelope upper-layer closure; union, robust
  (live-only) and canonical layer-0 closures; `never_reachable` /
  `partially_reachable` (entry/tombstone split) / `fully_reachable` classes and
  strong-connectivity checks.
- Copy-only structural repair (`repair.py`): deep-copy graph, edge chain from a full
  live anchor through stranded nodes, before/after audit, loss/new-strand checks, and
  topology digest confirmation that originals are unchanged.
- CLI `strandscan audit|repair-plan|versions`.
- Pre-registered gate and checked-in real-run evidence: 5 pgvector + 10 Chroma
  reproductions; 162 indexes / 3 families with 0 never-reachable rows returned across
  19,025 self-search queries; 2,063/2,063 misses explained; repair restored 33/33
  non-duplicate stranded rows (0 losses/new strands) and 966/966 duplicate-vector rows
  reported separately; 60/60 fully connected controls zero findings.
- 19 tests (16 offline + 3 live engine tests), CI offline + live jobs with
  deterministic S3/S4/S5 report regeneration, README and methodology docs.
