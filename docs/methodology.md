# Methodology

## Question

Given a persisted HNSW graph from a real vector store, which live rows can the graph
structurally never return, which are only reachable from some entry paths or through
tombstoned connectors, and can a copy-only structural repair restore stranded rows
without sacrificing any previously reachable row?

## Graph model and classification

`strandscan.graph.HnswGraph` stores `n_nodes`, `entry`, `max_level`, `level0`
out-neighbour lists, `upper` per-layer adjacency, `deleted` tombstones and
`node_tokens` (live row identifiers owned by each node; one node may own multiple rows,
e.g. pgvector element TIDs). Validation rejects truncated/out-of-range graphs
(`GraphFormatError`) rather than guessing.

Classification (`analyze_graph`) follows the HNSW traversal model:

1. **Entry envelope** (`compute_envelope`): starting from the entry node, take the
   forward closure in each upper layer from high to low. This is a sound
   over-approximation of every node at which layer-0 search could start, because
   greedy descent only follows upper-layer edges. It ignores the distance-improvement
   condition, so it may over-approximate entry nodes (conservative for reachability).
2. **Three layer-0 closures from the envelope**:
   - `union`: forward closure expanding all nodes including tombstoned connectors;
   - `robust`: forward closure expanding only live nodes;
   - `canonical`: forward closure starting from the canonical entry node.
3. **Per-node classes for live nodes**:
   - `never_reachable`: outside `union`;
   - `partially_reachable`: inside `union` but outside `robust` or `canonical`
     (reported split into tombstone-dependent and entry-dependent lists);
   - `fully_reachable`: in `union ∩ robust ∩ canonical`.
   Rows inherit the class of their owning node. `strongly_connected` separately checks
   that every live node reaches every other live node in layer 0.

This is structural reachability, not a distance computation: it does not claim what a
particular query returns, only what the persisted graph can reach under any valid
traversal.

## Read-only readers

- **FAISS** (`readers/faiss_reader.py`): reads `levels`, `offsets`, `neighbors`,
  `cum_nneighbor_per_level`, `entry_point`, `max_level` from an `IndexHNSW` (in memory
  or loaded from disk); validates level counts/slots and entry level; tokens are
  numeric IDs.
- **hnswlib** (`readers/hnsw_reader.py`): parses the persisted `hnswlib` binary header,
  level-0 data and variable-length link lists, extracting levels, deleted flags,
  neighbour lists and internal label tokens.
- **Chroma** (`readers/hnsw_reader.py`): parses persisted Chroma 1.5.9 segment files
  (`header.bin`, `data_level0.bin`, `link_lists.bin`, `length.bin`,
  `index_metadata.pickle` with safe primitives unpickler), validates the id-to-label
  maps against live nodes, and maps labels back to Chroma string IDs. Tombstoned
  labels from deletes are represented without tokens.
- **pgvector** (`readers/pgvector_reader.py`): parses the on-disk pgvector 0.8.7 HNSW
  page format (page/element/neighbor tuple layout) from the index relation bytes after
  `CHECKPOINT`; element heap TIDs become row tokens and deleted elements become
  tombstones.

Readers never write to the store or index.

## Copy-only repair

`repair.py` implements structural repair on a deep copy (`copy_graph`):

1. Analyze the original graph; collect live tokens in `never` or `partial` and map
   them to owning nodes (`stranded_nodes`).
2. Choose a live fully reachable anchor: the entry node if it is fully reachable,
   otherwise the lowest-index fully reachable node; if no full node exists, the entry
   node if it is live; otherwise report `verified=false` ("no reachable live anchor").
3. Add directed edges forming a chain `anchor -> s1 -> s2 -> ... -> sk` through the
   sorted stranded nodes, skipping edges that already exist. This adds only edges;
   nothing is removed, so reachability for previously reachable rows cannot decrease.
4. Re-run `analyze_graph` on the copy. Verify every stranded token is now
   fully reachable, no previously reachable token became unreachable, no previously
   fully reachable token lost full status, no new token became stranded, and the
   original graph's topology digest (`topology_digest`) is unchanged.

This is a graph-level repair plan and verification, not an engine-native reindexer.
It does not enforce each engine's degree limit `M` or write repaired bytes into
FAISS/hnswlib/Chroma/pgvector storage formats; see limitations.

## Gate experiments and evidence

- **S1 (`run_repro.py` → `reports/repro.json`)**:
  - pgvector #1094: 5 seeds each of the small exact recipe (100 identical `[1,2,3]`
    vectors, m=4, ef_construction=32, ef_search=1000, LIMIT 100, shuffled insertion)
    and large recipe (5,000 identical vectors, default m=16, LIMIT 5000). Uses an
    ephemeral `pgvector/pgvector:0.8.7-pg18-trixie` container pinned by digest,
    published on loopback only, cleaned up afterward.
  - Chroma #7758: 10 seeds of 4,000 random 32-d vectors, delete 50%, upsert 30% of
    remaining, fresh client, each live row queried with its own embedding
    (`n_results=1000`), missing rows confirmed via `get()`. A settled
    `sync_threshold=100` variant checks graph-classifier explanation for 5 seeds.
  - Gate requires `pgvector_reproduced_seeds >= 5` and `chroma_reproduced_seeds >= 5`.
- **S2 (`run_precision.py` → `reports/precision.json`)**: deterministic spec matrix
  building 162 indexes (FAISS 50, hnswlib 48, Chroma 14, pgvector 50) over random,
  clustered, duplicates, groups and churn workloads, with varied M/ef_construction,
  dimensions and world settings. For each: read graph read-only, classify, run
  exhaustive-width own-vector self-search, and record never-returned pairs, misses and
  their structural explanation. Gate requires 150+ indexes, 3+ engine families, and
  zero never-reachable rows returned by self-search.
- **S3 (`run_recall.py` → `reports/recall.json`)**: derives miss-explanation coverage
  from the same 162-index precision run (2,063 misses; 1,247 never + 816 partial), so
  S3 measures the exact exhaustive-width self-search queries without duplicating them.
  Gate requires explained fraction >= 0.99.
- **S4 (`run_repair.py` → `reports/repair.json`)**: deterministically scans fixed
  candidate sequences in FAISS and hnswlib (single-thread hnswlib insert for
  repeatability; Chroma excluded because its HNSW build was not byte-deterministic),
  selects cases with >=1 stranded row (target 20 non-duplicate: 12 FAISS + 8 hnswlib;
  14 duplicate-vector: 6 FAISS + 8 hnswlib), runs `repair_graph` on each copy, and
  verifies restoration/losses/new-strand counts and original digest. Duplicate-vector
  cases are summarized separately and flagged `reported_separately=true`. Gate checks
  non-duplicate restoration >=95%, zero lost previously reachable rows, zero new
  stranded rows, duplicate cases reported separately, and unchanged originals.
- **S5 (`run_controls.py` → `reports/controls.json`)**: 60 fully connected controls:
  20 synthetic complete directed graphs (some with upper layers and tombstoned
  non-live nodes) plus 40 real small engine indexes (14 FAISS, 14 hnswlib, 12 Chroma).
  Every control must have zero never/partial findings and pass `strongly_connected`.
- **Kill criteria (`check_gate.py`)**: K1 either cited failure drops below 5
  reproducing seeds; K2 repair strands new rows in >1% of repair cases.

## Determinism

Repair, controls, recall and gate reports contain no timestamps, PIDs or local paths and
regenerate byte-identically in the pinned environment (CI reruns them and checks git
diff). The S1/S2 reports are checked in from real pinned runs; their report-level
metrics feed `check_gate.py`. S1 requires the pinned pgvector Docker image and starts a
loopback-only container; S4/S5 run purely local in-process engines.

## Limitations and non-claims

- Structural reachability only; no distance/query simulation, no recall-rate estimate
  beyond exhaustive own-vector self-search in S2/S3, no claim about query latency.
- Repair is graph-level on a deep copy (edge chain from a full anchor), not an
  engine-native writer/reindexer; degree bounds `M`, pruning heuristics, and engine API
  validity of added edges are not modeled. A production repair would reindex or apply
  equivalent edge insertion with engine-supported tools.
- S4 repair cases cover FAISS and hnswlib only; Chroma/pgvector repair was not run. S5
  controls cover Chroma but not pgvector; pgvector is covered by S1–S3.
- Synthetic vectors and bounded index sizes; results are a pinned-version snapshot and
  not maintainer-confirmed upstream defect claims. Prior-art search was bounded
  (issue reports, `hnswprobe`, MN-RU paper); novelty is not exhaustively proven.
- No model weights, GPUs, paid APIs, or network services beyond the loopback pgvector
  container used by S1/S2.
