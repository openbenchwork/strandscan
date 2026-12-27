# strandscan

**Read-only HNSW reachability audit for FAISS, hnswlib/Chroma and pgvector: list live rows the graph can never return, classify partially reachable rows, and verify a copy-only structural repair.**

`strandscan` parses persisted HNSW graphs directly from real engines (FAISS, hnswlib, Chroma, pgvector) without running queries or mutating the store. It computes the entry envelope reachable by greedy upper-layer descent, classifies every live row as `fully_reachable`, `partially_reachable` (entry- or tombstone-dependent) or `never_reachable`, and produces a minimal structural repair plan on a deep copy of the graph.

## Gate result — PASS

Pre-registered criteria in [`GATE.md`](GATE.md) were copied from `proposals/batch-09-selected.md` before implementation. Evidence is checked in under [`reports/`](reports/gate.json); `experiments/check_gate.py` computes `gate_passed=true`, `all_success_passed=true`, `kill_triggered=false`.

| Criterion | Requirement | Observed |
|---|---|---|
| S1 | Reproduce pgvector #1094 and Chroma #7758 on pinned versions, >=5 seeds each | **5** pgvector seeds (large 5,000 identical vectors, m=16) and **10** Chroma seeds (4,000 vectors, delete 50%, upsert 30%, n_results=1000); pinned Chroma 1.5.9, pgvector 0.8.7 (pg18 image digest pinned), PostgreSQL 18.7 |
| S2 | >=150 indexes across 3 engines; no never-reachable row returned by exhaustive-width self-search | **162** indexes (FAISS 50, hnswlib 48, Chroma 14, pgvector 50) across **3** engine families; **19,025** self-search queries; graph totals 1,247 never / 1,226 partial rows; never-reachable rows returned = **0** |
| S3 | Explain >=99% of exhaustive self-search misses | **2,063/2,063** misses explained (1,247 never + 816 partial), unexplained fraction **0.0** |
| S4 | Repair restores >=95% stranded rows and loses no previously reachable row (duplicate-vector cases reported separately) | 20 non-duplicate cases (FAISS + hnswlib): **33/33** stranded rows restored (**100%**), 0 previously reachable lost, 0 new stranded; **14 duplicate-vector cases reported separately**: 966/966 restored; original graphs unchanged 34/34 |
| S5 | Zero findings on >=50 fully connected controls | **60** controls (20 synthetic complete + 40 real-engine: 14 FAISS, 14 hnswlib, 12 Chroma), all strongly connected, **0** findings |
| Kill | either cited failure does not reproduce; repair strands new rows in >1% of cases | neither triggered (new-stranded case fraction **0.0**) |

Environment: Python 3.12, CPU-only, synthetic vectors only, no model weights/APIs. Pinned engines: `faiss-cpu==1.16.1`, `hnswlib==0.8.0`, `chromadb==1.5.9`, `psycopg[binary]==3.3.11`, `numpy==2.5.5`, pgvector `0.8.7` (`pgvector/pgvector:0.8.7-pg18-trixie@sha256:ab4952…`).

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked --extra dev
```

## CLI

```bash
# Show pinned engine versions
uv run strandscan versions

# Audit a persisted index/store read-only (human or JSON)
uv run strandscan audit --engine hnswlib --path ./index.bin
uv run strandscan audit --engine chroma --path ./chroma-store --json
uv run strandscan audit --engine faiss --path ./faiss.index --fail-on-findings

# Compute and verify a copy-only structural repair plan (never modifies the file)
uv run strandscan repair-plan --engine hnswlib --path ./index.bin
uv run strandscan repair-plan --engine hnswlib --path ./index.bin --json --fail-if-not-restored
```

`audit` reads the graph, prints node/live-row counts, fully/never/partially reachable
counts, strong connectivity, and sample findings; `--json` includes the complete token
lists. `repair-plan` reports before/after stranded counts, edges added, anchor node,
restoration fraction, losses/new strands, and confirms the original graph digest is
unchanged.

## Python API

```python
from strandscan import analyze_graph, repair_graph
from strandscan.readers import read_index

graph = read_index("hnswlib", "index.bin")   # read-only; no mutation
audit = analyze_graph(graph)
print(audit.summary())

result = repair_graph(graph)                 # repairs a deep copy only
print(result.summary())
print(result.graph.level0[result.anchor])    # repaired copy, original untouched
```

`HnswGraph(engine, n_nodes, entry, max_level, level0, upper, deleted, node_tokens)`
supports direct synthetic graphs. `analyze_graph` returns `AuditResult` with
`never_tokens`, `partial_tokens`, `never_count`, `partial_count`, `summary()`;
`classify_tokens`, `reachable_tokens`, `compute_envelope` and `strongly_connected`
are also public.

## How classification works

1. **Entry envelope**: greedy descent through upper layers can only end in nodes
   reachable in the upper-layer graph from the entry point; `compute_envelope` takes
   the forward closure per layer as a sound over-approximation of possible layer-0
   entry nodes.
2. **Layer-0 closures**: `union` reaches through all nodes (including tombstoned
   connectors); `robust` expands only live nodes; `canonical` starts at the entry point.
3. **Classes**: `never_reachable` = live nodes outside the union closure;
   `partially_reachable` = reachable from the union but missing from the robust or
   canonical closure (tombstone/entry dependent); `fully_reachable` = in all three.
4. **Repair plan**: on a deep copy, chains edges from a fully reachable live anchor
   (entry if live/full, else lowest full node) through every stranded node. Adding
   edges cannot remove reachability; every stranded row's node becomes reachable from
   canonical, envelope and live-only closures, so rows become fully reachable.

## Key findings (pinned snapshot)

- **pgvector #1094**: identical `[1,2,3]` vectors return fewer rows than inserted for
  all 5 large-case seeds (5,000 rows, default m=16, ef_search=1000) and all 5
  small-case seeds (100 rows, m=4); never-reachable rows were not returned in the
  same query pattern. **Chroma #7758**: default-settings delete/upsert workload missed
  live rows on all 10 seeds while `get()` found them; a settled `sync_threshold=100`
  variant confirmed missing rows are explained by the read-only graph classifier.
- **Precision matrix**: 162 indexes across 4 engines and 3 families; 48 indexes had at
  least one structural finding (1,247 never / 1,226 partial rows in total), yet
  exhaustive-width own-vector self-search returned **zero** never-reachable rows and
  every one of 2,063 misses was structurally explained.
- **Repair**: 20 non-duplicate cases with 33 stranded rows (FAISS 1–2 per index;
  hnswlib churn 1–2) all restored (100%), no reachable row lost; 14 duplicate-vector
  cases with 966 stranded rows also all restored, reported separately per gate.
- **Controls**: 60 fully connected graphs (20 synthetic complete, 40 real small
  FAISS/hnswlib/Chroma indexes) produced zero findings and were strongly connected.

## Scope, prior art and limitations

- **Prior art:** pgvector #1094 and Chroma #7758 issue reports, FalkorDB #3886,
  Knowhere #2005; `hnswprobe` samples query health and suggests reindexing without a
  row list or per-row repair; the MN-RU paper changes update algorithms rather than
  auditing existing graphs. Bounded search found no row-level read-only reachability
  auditor + copy repair plan; novelty is bounded and not maintainer-confirmed.
- **Structural only:** classification is over the persisted graph, not distances or a
  particular query. Real search uses greedy distance descent, so a structurally
  reachable row may still be missed in practice; `partial` means entry/tombstone
  dependence, not a measured query failure rate.
- **Repair is graph-level on a copy:** `repair_graph` edits a deep-copied parsed graph
  (edge chain from a full anchor) and verifies structural restoration; it does not
  write repaired bytes back into FAISS/hnswlib/Chroma/pgvector storage, enforce the
  engine's degree cap `M`, or re-run engine queries. Deploying a repair means applying
  an equivalent edge insertion/reindex with engine tools. Original store files are
  never modified.
- **Repair case scope:** S4 uses deterministic FAISS and hnswlib builds selected by
  finding presence; Chroma's background HNSW build was not byte-deterministic even
  with `num_threads=1` in this environment, so it is omitted from repair cases, and
  no pgvector container was launched for S4/S5 (both are covered by S1–S3; Chroma
  also by S5 controls).
- **Bounded scale:** synthetic small/medium indexes (hundreds to thousands of rows),
  CPU-only, pinned versions; no model weights, network, GPUs or production stores.
  S1/S2 evidence was generated once locally with the pinned pgvector Docker image;
  S3 is derived from the same precision run; S4/S5 regenerate deterministically.
- No upstream issues/PRs were filed.

## Development

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest -q -m "not live"    # graph, repair, gate, CLI tests
uv run pytest -q                  # + real FAISS/hnswlib/Chroma reader tests
uv run pytest -q -m live

# Gate evidence
uv run python experiments/check_gate.py --check
# S3 derived from the existing precision run; S4/S5 deterministic local runs:
uv run python experiments/run_recall.py
uv run python experiments/run_controls.py
uv run python experiments/run_repair.py
uv run python experiments/check_gate.py
uv build
```

`experiments/run_repro.py` (S1) starts an ephemeral pinned pgvector container bound to
loopback and writes `reports/repro.json`; `experiments/run_precision.py` (S2) builds
the 162-index matrix and writes `reports/precision.json`. Both are checked in from
real pinned runs; the live CI job re-runs the deterministic S3/S4/S5 scripts and full
tests and verifies report freshness.

Some GitHub runner CPUs cannot load the `faiss-cpu` wheel (SIGILL at import); native
imports are lazy, the FAISS live test is skipped when a subprocess probe fails, and
the CI evidence-regeneration step is skipped on those runners while gate freshness and
all compatible tests still run.

## Repository layout

```text
src/strandscan/
  graph.py         graph model, reachability classification, strong connectivity
  repair.py        copy-only structural repair plan + digests
  readers/         read-only FAISS, hnswlib, Chroma, pgvector graph readers
  stores.py        pinned local engine adapters (FAISS, hnswlib, Chroma, pgvector)
  cli.py           `strandscan audit|repair-plan|versions`
experiments/       run_repro, run_precision, run_recall, run_repair,
                   run_controls, check_gate, common
reports/           repro.json, precision.json, recall.json, repair.json,
                   controls.json, gate.json
tests/             19 tests (16 offline + 3 live engine tests)
docs/methodology.md
```

## License

Apache-2.0. See [LICENSE](LICENSE).
