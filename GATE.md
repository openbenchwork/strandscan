# strandscan — pre-registered gate

Copied verbatim from `proposals/batch-09-selected.md` (batch 09, #85 strandscan)
before building. No criterion is weakened. All criteria are locally decidable
from pinned artifacts under ignored `.runtime/` and checked-in generated
reports. No success/kill criterion depends on external humans, maintainer
acceptance, upstream PRs/issues, stars, downloads, or third-party adoption.

## Success criteria

- S1: reproduce pgvector #1094 and Chroma #7758 on pinned versions, >=5 seeds each.
- S2: >=150 indexes across 3 engines; no "never reachable" row is returned by exhaustive-width self-search.
- S3: explain >=99% of exhaustive self-search misses.
- S4: repair restores >=95% stranded rows and loses no previously reachable row (duplicate-vector cases reported separately).
- S5: zero findings on >=50 fully connected controls.
- Kill: either cited failure does not reproduce; repair strands new rows in >1% cases.
- Read-only graph readers + repair on copy; local stores; no model weights (synthetic vectors).

## Exact check commands

Run from the project root with pinned dependencies installed by `uv sync`.
Evidence reports are generated from real runs by the `experiments/` scripts;
`experiments/check_gate.py` recomputes the gate booleans from those checked-in
reports and emits `reports/gate.json`.

| Criterion | Command | Evidence |
|---|---|---|
| S1 | `uv run python experiments/run_repro.py` | `reports/repro.json` |
| S2 | `uv run python experiments/run_precision.py` | `reports/precision.json` |
| S3 | `uv run python experiments/run_recall.py` | `reports/recall.json` |
| S4 | `uv run python experiments/run_repair.py` | `reports/repair.json` |
| S5 | `uv run python experiments/run_controls.py` | `reports/controls.json` |
| S1–S5, Kill | `uv run python experiments/check_gate.py` | `reports/gate.json` |

## Gate decision rule

`gate_passed` is true only if all of S1–S5 pass and the kill criterion does not
trigger. If `gate_passed` is false: no public repo, no push, no tag, no release.
Distribution/adoption is post-release only and is not part of this gate.

## Bounded environment

- CPU-only, synthetic vectors only, no model weights, no paid APIs.
- Local stores only: FAISS, hnswlib/Chroma (in-process), pgvector
  (`pgvector/pgvector:0.8.7-pg18-trixie` pinned by digest, loopback only).
- Containers/processes cleaned up after each experiment; bounded time, memory
  and disk; low-priority batch runs.
