# AGENTS.md — strandscan

## Project

Read-only HNSW reachability auditor for real FAISS, hnswlib, Chroma and pgvector
indexes: parses persisted graphs, classifies live rows as fully/partially/never
reachable, and verifies a copy-only structural repair plan. Public repo
`openbenchwork/strandscan` (Apache-2.0).

## Rules

- Work only in this repo. Synthetic vectors only; CPU-only; no model weights, paid
  APIs, GPUs, secrets, or public listeners. Local stores only; pgvector uses the
  pinned digest image bound to loopback and cleaned up.
- Pre-registered gate is `GATE.md` (batch 09 Strandscan; copied unchanged).
  `experiments/check_gate.py` computes `reports/gate.json` from checked-in reports.
  Never weaken criteria or hard-code observed values.
- Repair is copy-only graph-level structural repair; never mutate the original graph,
  store files, or index files. Keep duplicate-vector repair cases reported separately
  per gate wording.
- Keep reports deterministic/path-free for S3/S4/S5/gate. Do not rerun S1/S2 casually;
  they start a pgvector container and build 162 indexes.

## Commands

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest -q -m "not live"     # 16 offline tests
uv run pytest -q                   # 19 tests (incl. real FAISS/hnswlib/Chroma readers)
uv run python experiments/run_recall.py
uv run python experiments/run_controls.py
uv run python experiments/run_repair.py
uv run python experiments/check_gate.py
uv run python experiments/check_gate.py --check
uv build
```

## Snapshot

S1: 5 pgvector + 10 Chroma reproduction seeds; S2: 162 indexes / 3 families, 0
never-reachable rows returned across 19,025 self-search queries; S3: 2,063/2,063
misses explained (1,247 never + 816 partial); S4: 20 non-duplicate cases 33/33
stranded rows restored with 0 losses/new strands, 14 duplicate-vector cases 966/966
restored (reported separately), originals unchanged; S5: 60 fully connected controls,
0 findings. Kill criteria clear.
