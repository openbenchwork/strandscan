"""Read-only graph readers for hnswlib files and Chroma 1.5.9 persisted segments."""

from __future__ import annotations

import pickle
import struct
from pathlib import Path

import numpy as np

from ..graph import GraphFormatError, HnswGraph

# hnswlib saveIndex() header (nmslib/hnswlib 0.8.0):
# 6 size_t, int32 maxlevel, uint32 enterpoint, 3 size_t (maxM, maxM0, M),
# double mult, size_t ef_construction -> 96 bytes.
VANILLA_HEADER = struct.Struct("<QQQQQQIIQQQdQ")
# Chroma persistent HNSW header adds a uint32 version (1) before the same layout
# (with 3 size_t degree fields and ef_construction included) -> 100 bytes.
CHROMA_HEADER = struct.Struct("<iQQQQQQIIQQQdQ")
CHROMA_VERSION = 1
DELETE_BIT = 0x10000  # flags word of a level-0 record (byte +2 & 0x01 in C++)
LEVEL0_COUNT_MASK = 0xFFFF


class _SafeUnpickler(pickle.Unpickler):
    """Unpickler that refuses all global lookups (metadata is plain primitives)."""

    def find_class(self, module: str, name: str):  # noqa: D401
        raise pickle.UnpicklingError(
            f"global {module}.{name} is not allowed in index_metadata.pickle"
        )


def _load_primitives_pickle(path: Path) -> dict:
    with open(path, "rb") as fh:
        obj = _SafeUnpickler(fh).load()
    if not isinstance(obj, dict):
        raise GraphFormatError("index_metadata.pickle did not contain a dict")
    return obj


def _validate_common_fields(
    *,
    offset0: int,
    max_el: int,
    cur: int,
    stride: int,
    label_off: int,
    data_off: int,
    maxlevel: int,
    entry: int,
    maxM: int,
    maxM0: int,
    M: int,
    mult: float,
    efc: int,
) -> int:
    if offset0 != 0:
        raise GraphFormatError(f"offsetLevel0={offset0} (expected 0)")
    if cur < 0 or max_el < cur or max_el >= 2**40:
        raise GraphFormatError(f"invalid element counts cur={cur} max={max_el}")
    if not (1 <= maxM <= 1024 and 1 <= maxM0 <= 4096 and 1 <= M <= 1024):
        raise GraphFormatError(f"invalid degree params maxM={maxM} maxM0={maxM0} M={M}")
    if data_off != 4 + 4 * maxM0:
        raise GraphFormatError(f"offsetData={data_off} != 4 + 4*maxM0")
    if label_off <= data_off or (label_off - data_off) % 4 != 0:
        raise GraphFormatError("label_offset inconsistent with vector data")
    dim = (label_off - data_off) // 4
    if not (1 <= dim <= 1 << 20):
        raise GraphFormatError(f"invalid vector dimension {dim}")
    if stride != label_off + 8:
        raise GraphFormatError("size_data_per_element != label_offset + 8")
    if not (-1 <= maxlevel < 64):
        raise GraphFormatError(f"invalid maxlevel {maxlevel}")
    if cur > 0 and not (maxlevel >= 0 and 0 <= entry < cur):
        raise GraphFormatError(f"invalid entry point {entry} for {cur} nodes")
    if efc <= 0 or mult <= 0:
        raise GraphFormatError("invalid ef_construction or mult")
    return dim


def _parse_hnsw_buffers(
    *,
    engine: str,
    header_values: tuple,
    data_buf: bytes,
    link_buf: bytes,
    labels_to_tokens: dict[int, str] | None,
    meta_extra: dict | None = None,
) -> HnswGraph:
    (
        offset0,
        max_el,
        cur,
        stride,
        label_off,
        data_off,
        maxlevel,
        entry,
        maxM,
        maxM0,
        M,
        mult,
        efc,
    ) = header_values
    dim = _validate_common_fields(
        offset0=offset0,
        max_el=max_el,
        cur=cur,
        stride=stride,
        label_off=label_off,
        data_off=data_off,
        maxlevel=maxlevel,
        entry=entry,
        maxM=maxM,
        maxM0=maxM0,
        M=M,
        mult=mult,
        efc=efc,
    )
    if cur == 0:
        return HnswGraph(
            engine=engine,
            n_nodes=0,
            entry=0,
            max_level=-1,
            level0=[],
            deleted=[],
            node_tokens=[],
            meta={"dim": dim, "M": M, "maxM0": maxM0, "ef_construction": efc},
        )
    if len(data_buf) < cur * stride:
        raise GraphFormatError("level-0 data buffer is truncated")
    raw = np.frombuffer(data_buf, dtype=np.uint8, count=cur * stride).reshape(cur, stride)
    flags = raw[:, :4].copy().view("<u4").ravel()
    counts = (flags & LEVEL0_COUNT_MASK).astype(np.int64)
    deleted_arr = (flags & DELETE_BIT) != 0
    if np.any(flags & ~np.uint32(0x1FFFF)):
        raise GraphFormatError("level-0 flags word has unexpected high bits set")
    if np.any(counts > maxM0):
        raise GraphFormatError("level-0 neighbour count exceeds maxM0")
    neighbours = raw[:, 4 : 4 + 4 * maxM0].copy().view("<u4").reshape(cur, maxM0)
    labels = raw[:, label_off : label_off + 8].copy().view("<u8").ravel()

    # Link lists: per node uint32 byte-size, then `levels` blocks of
    # (4 + 4*maxM) bytes. Each block is count word + maxM neighbour ids.
    per = 4 + 4 * maxM
    pos = 0
    node_levels = np.zeros(cur, dtype=np.int32)
    offsets = np.full(cur, -1, dtype=np.int64)
    for i in range(cur):
        if pos + 4 > len(link_buf):
            raise GraphFormatError(f"link_lists truncated at node {i}")
        (block_size,) = struct.unpack_from("<I", link_buf, pos)
        if block_size % per != 0:
            raise GraphFormatError(f"node {i} link list size {block_size} not aligned")
        if pos + 4 + block_size > len(link_buf):
            raise GraphFormatError(f"node {i} link list overruns buffer")
        node_levels[i] = block_size // per
        offsets[i] = pos + 4
        pos += 4 + block_size
    if pos != len(link_buf):
        raise GraphFormatError(f"link_lists has {len(link_buf) - pos} trailing bytes")
    if int(node_levels.max()) > maxlevel:
        raise GraphFormatError("element level exceeds header maxlevel")
    if int(node_levels[entry]) != maxlevel:
        raise GraphFormatError(
            f"entry level {int(node_levels[entry])} != maxlevel {maxlevel}"
        )

    level0: list[list[int]] = []
    for i in range(cur):
        row = neighbours[i, : int(counts[i])]
        if np.any(row >= cur):
            raise GraphFormatError(f"layer-0 edge from {i} points out of range")
        level0.append([int(x) for x in row])

    upper: dict[int, dict[int, list[int]]] = {}
    arr_u32 = np.frombuffer(link_buf, dtype="<u4", count=len(link_buf) // 4)
    # len(link_buf) is guaranteed multiple of 4 by per alignment checks.
    for lvl in range(1, maxlevel + 1):
        nodes = np.nonzero(node_levels >= lvl)[0]
        if len(nodes) == 0:
            continue
        starts = offsets[nodes] + (lvl - 1) * per
        if np.any(starts % 4 != 0):
            raise GraphFormatError("unaligned upper-layer link block")
        words = (starts // 4).astype(np.int64)
        count_words = arr_u32[words]
        counts_l = (count_words & LEVEL0_COUNT_MASK).astype(np.int64)
        if np.any(count_words & ~np.uint32(0x1FFFF)):
            raise GraphFormatError(f"layer-{lvl} count word has high bits set")
        if np.any(counts_l > maxM):
            raise GraphFormatError(f"layer-{lvl} neighbour count exceeds maxM")
        for idx, node in enumerate(nodes):
            c = int(counts_l[idx])
            row = arr_u32[words[idx] + 1 : words[idx] + 1 + c]
            if np.any(row >= cur):
                raise GraphFormatError(f"layer-{lvl} edge points out of range")
            targets = [int(x) for x in row]
            for tgt in targets:
                if int(node_levels[tgt]) < lvl:
                    raise GraphFormatError(
                        f"layer-{lvl} edge points to node below that layer"
                    )
            if targets:
                upper.setdefault(lvl, {})[int(node)] = targets

    uniq_labels = np.unique(labels)
    if len(uniq_labels) != cur:
        raise GraphFormatError("duplicate native labels in HNSW file")

    node_tokens: list[list[str]] = []
    if labels_to_tokens is not None:
        mapped_nodes: set[int] = set()
        for i in range(cur):
            label = int(labels[i])
            token = labels_to_tokens.get(label)
            if deleted_arr[i]:
                node_tokens.append([])
                if token is not None:
                    raise GraphFormatError(
                        f"metadata maps tombstoned label {label} to a live row"
                    )
            else:
                if token is None:
                    # Chroma's label map is the live-row source of truth.
                    node_tokens.append([])
                else:
                    node_tokens.append([token])
                    mapped_nodes.add(i)
    else:
        for i in range(cur):
            node_tokens.append([] if deleted_arr[i] else [str(int(labels[i]))])

    meta = {
        "dim": dim,
        "M": M,
        "maxM0": maxM0,
        "ef_construction": efc,
        "max_level": maxlevel,
    }
    if meta_extra:
        meta.update(meta_extra)
    return HnswGraph(
        engine=engine,
        n_nodes=cur,
        entry=entry,
        max_level=maxlevel,
        level0=level0,
        upper=upper,
        deleted=[bool(x) for x in deleted_arr],
        node_tokens=node_tokens,
        meta=meta,
    )


def read_hnswlib_bytes(buf: bytes, *, engine: str = "hnswlib") -> HnswGraph:
    if len(buf) < VANILLA_HEADER.size:
        raise GraphFormatError("hnswlib file shorter than 96-byte header")
    header = VANILLA_HEADER.unpack_from(buf, 0)
    (_, _, cur, stride, _, _, _, _, _, _, _, _, _) = header
    base = VANILLA_HEADER.size
    if len(buf) < base + cur * stride:
        raise GraphFormatError("hnswlib file truncated in level-0 data")
    data_buf = buf[base : base + cur * stride]
    link_buf = buf[base + cur * stride :]
    return _parse_hnsw_buffers(
        engine=engine,
        header_values=header,
        data_buf=data_buf,
        link_buf=link_buf,
        labels_to_tokens=None,
    )


def read_hnswlib_file(path: str | Path) -> HnswGraph:
    return read_hnswlib_bytes(Path(path).read_bytes())


def read_chroma_dir(path: str | Path) -> HnswGraph:
    """Audit one persisted Chroma 1.5.9 HNSW segment directory (read-only)."""
    dirpath = Path(path)
    header_path = dirpath / "header.bin"
    data_path = dirpath / "data_level0.bin"
    link_path = dirpath / "link_lists.bin"
    length_path = dirpath / "length.bin"
    meta_path = dirpath / "index_metadata.pickle"
    for p in (header_path, data_path, link_path, length_path, meta_path):
        if not p.is_file():
            raise GraphFormatError(f"missing Chroma segment file {p.name}")
    header_bytes = header_path.read_bytes()
    if len(header_bytes) != CHROMA_HEADER.size:
        raise GraphFormatError(
            f"Chroma header is {len(header_bytes)} bytes (supported: 100)"
        )
    version, *fields = CHROMA_HEADER.unpack(header_bytes)
    if version != CHROMA_VERSION:
        raise GraphFormatError(f"unsupported Chroma persistence version {version}")
    header = tuple(fields)
    (_, _, cur, stride, _, _, _, _, _, maxM0, _, _, _) = header
    data_buf = data_path.read_bytes()
    if len(data_buf) != cur * stride and len(data_buf) < cur * stride:
        raise GraphFormatError("data_level0.bin is truncated")
    if len(length_path.read_bytes()) < cur * 4:
        raise GraphFormatError("length.bin is smaller than 4 bytes per element")
    meta = _load_primitives_pickle(meta_path)
    id_to_label = meta.get("id_to_label")
    label_to_id = meta.get("label_to_id")
    if not isinstance(id_to_label, dict) or not isinstance(label_to_id, dict):
        raise GraphFormatError("index_metadata.pickle missing id/label maps")
    if len(id_to_label) != len(label_to_id):
        raise GraphFormatError("Chroma id_to_label and label_to_id size mismatch")
    for row_id, label in id_to_label.items():
        if not isinstance(row_id, str) or not isinstance(label, int):
            raise GraphFormatError("unexpected id_to_label entry types")
        if label_to_id.get(label) != row_id:
            raise GraphFormatError("Chroma id_to_label/label_to_id disagree")

    graph = _parse_hnsw_buffers(
        engine="chroma",
        header_values=header,
        data_buf=data_buf,
        link_buf=link_path.read_bytes(),
        labels_to_tokens=label_to_id,
        meta_extra={"persistence_version": version, "chroma_meta_keys": sorted(meta)},
    )
    # Validate that the persisted graph and id map describe the same live rows.
    live_token_count = sum(len(t) for t in graph.node_tokens)
    if live_token_count != len(label_to_id):
        raise GraphFormatError(
            f"Chroma id map has {len(label_to_id)} rows but graph has "
            f"{live_token_count} live labelled nodes"
        )
    graph.meta["id_map_rows"] = len(label_to_id)
    return graph


def find_chroma_segment_dirs(store_path: str | Path) -> list[Path]:
    root = Path(store_path)
    if not root.is_dir():
        return []
    found = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "header.bin").is_file():
            found.append(child)
    return found


def read_chroma_store(store_path: str | Path) -> HnswGraph:
    """Read the single persisted HNSW segment of a Chroma persistent store."""
    dirs = find_chroma_segment_dirs(store_path)
    if not dirs:
        raise GraphFormatError(
            f"no Chroma HNSW segment directory found under {store_path}"
        )
    if len(dirs) > 1:
        raise GraphFormatError(
            f"expected one Chroma HNSW segment under {store_path}, found {len(dirs)}"
        )
    return read_chroma_dir(dirs[0])


def chroma_is_settled(store_path: str | Path) -> bool:
    """Check SQLite max_seq_id agreement between vector and metadata segments."""
    import sqlite3

    db = Path(store_path) / "chroma.sqlite3"
    if not db.is_file():
        return False
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        segments = {
            row[0]: row[1] for row in con.execute("SELECT id, scope FROM segments")
        }
        max_seq = {
            row[0]: row[1]
            for row in con.execute("SELECT segment_id, seq_id FROM max_seq_id")
        }
    finally:
        con.close()
    vector_ids = [sid for sid, scope in segments.items() if scope == "VECTOR"]
    metadata_ids = [sid for sid, scope in segments.items() if scope == "METADATA"]
    if len(vector_ids) != 1 or len(metadata_ids) != 1:
        return False
    vseq = max_seq.get(vector_ids[0])
    mseq = max_seq.get(metadata_ids[0])
    return vseq is not None and mseq is not None and vseq == mseq

