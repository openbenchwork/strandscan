"""Read-only parser for pgvector 0.8.7 HNSW index relation files."""

from __future__ import annotations

import struct
from pathlib import Path

from ..graph import GraphFormatError, HnswGraph

PAGE_SIZE = 8192
HNSW_MAGIC = 0xA953A953
HNSW_VERSION = 1
ELEMENT_TUPLE_TYPE = 1
NEIGHBOR_TUPLE_TYPE = 2
INVALID_BLOCK = 0xFFFFFFFF


def _item_pointer(item: bytes, offset: int) -> tuple[int, int] | None:
    """Parse PostgreSQL ItemPointerData (bi_hi, bi_lo, offset) at offset."""
    hi, lo, off = struct.unpack_from("<HHH", item, offset)
    block = (hi << 16) | lo
    if block == INVALID_BLOCK or off == 0:
        return None
    return (block, off)


def _parse_element_tuple(item: bytes) -> dict:
    if len(item) < 72:
        raise GraphFormatError("pgvector element tuple shorter than 72 bytes")
    tuple_type, level, deleted, version = struct.unpack_from("<BBBB", item, 0)
    if tuple_type != ELEMENT_TUPLE_TYPE:
        raise GraphFormatError(f"unexpected element tuple type {tuple_type}")
    heaptids = []
    for i in range(10):
        tid = _item_pointer(item, 4 + i * 6)
        if tid is None:
            break
        heaptids.append(tid)
    neighbor_tid = _item_pointer(item, 64)
    if neighbor_tid is None:
        raise GraphFormatError("pgvector element tuple has invalid neighbor TID")
    return {
        "level": level,
        "deleted": bool(deleted),
        "version": version,
        "heaptids": heaptids,
        "neighbor_tid": neighbor_tid,
    }


def _parse_neighbor_tuple(item: bytes) -> list[tuple[int, int] | None]:
    tuple_type, version, count = struct.unpack_from("<BBH", item, 0)
    if tuple_type != NEIGHBOR_TUPLE_TYPE:
        raise GraphFormatError(f"unexpected neighbor tuple type {tuple_type}")
    if len(item) < 4 + count * 6:
        raise GraphFormatError("pgvector neighbor tuple is truncated")
    tids: list[tuple[int, int] | None] = []
    for i in range(count):
        tids.append(_item_pointer(item, 4 + i * 6))
    return tids


def read_pgvector_bytes(data: bytes, *, blocksize: int = PAGE_SIZE) -> HnswGraph:
    """Parse a pgvector HNSW index main-fork image into a graph."""
    if blocksize != PAGE_SIZE:
        raise GraphFormatError(f"unsupported PostgreSQL block size {blocksize}")
    if len(data) < blocksize or len(data) % blocksize != 0:
        raise GraphFormatError(
            f"pgvector index image size {len(data)} is not a positive multiple of {blocksize}"
        )
    meta_page = data[:blocksize]
    (
        magic,
        version,
        dimensions,
        m,
        ef_construction,
        entry_blk,
        entry_off,
        entry_level,
        insert_page,
    ) = struct.unpack_from("<IIIHHIHhI", meta_page, 24)
    if magic != HNSW_MAGIC:
        raise GraphFormatError(f"bad pgvector HNSW magic 0x{magic:08x}")
    if version != HNSW_VERSION:
        raise GraphFormatError(f"unsupported pgvector HNSW version {version}")
    if m < 2 or m > 100 or dimensions < 1:
        raise GraphFormatError(f"invalid pgvector HNSW parameters m={m} dim={dimensions}")

    elements: dict[tuple[int, int], dict] = {}
    neighbors: dict[tuple[int, int], list[tuple[int, int] | None]] = {}
    page_count = len(data) // blocksize
    for blk in range(1, page_count):
        page = data[blk * blocksize : (blk + 1) * blocksize]
        lower, = struct.unpack_from("<H", page, 12)
        if lower < 24 or (lower - 24) % 4 != 0 or lower > blocksize:
            raise GraphFormatError(f"invalid page lower pointer {lower} on page {blk}")
        n_items = (lower - 24) // 4
        for offno in range(1, n_items + 1):
            (lp_word,) = struct.unpack_from("<I", page, 24 + (offno - 1) * 4)
            lp_off = lp_word & 0x7FFF
            lp_flags = (lp_word >> 15) & 0x3
            lp_len = (lp_word >> 17) & 0x7FFF
            if lp_flags in (0, 3):  # unused / dead
                continue
            if lp_flags != 1:  # redirect or unknown: fail closed
                raise GraphFormatError(
                    f"unsupported line pointer flags {lp_flags} at ({blk},{offno})"
                )
            if lp_off + lp_len > blocksize:
                raise GraphFormatError(f"line pointer out of page at ({blk},{offno})")
            item = page[lp_off : lp_off + lp_len]
            if not item:
                continue
            tuple_type = item[0]
            key = (blk, offno)
            if tuple_type == ELEMENT_TUPLE_TYPE:
                if key in elements:
                    raise GraphFormatError(f"duplicate element tuple at {key}")
                elements[key] = _parse_element_tuple(item)
            elif tuple_type == NEIGHBOR_TUPLE_TYPE:
                if key in neighbors:
                    raise GraphFormatError(f"duplicate neighbor tuple at {key}")
                neighbors[key] = _parse_neighbor_tuple(item)
            else:
                raise GraphFormatError(f"unknown HNSW tuple type {tuple_type} at {key}")

    ordered_keys = sorted(elements)
    node_index = {key: i for i, key in enumerate(ordered_keys)}
    entry_key = (entry_blk, entry_off)
    if entry_key not in node_index:
        raise GraphFormatError(f"entry point {entry_key} not found in index pages")
    entry = node_index[entry_key]
    if elements[entry_key]["level"] != entry_level:
        raise GraphFormatError(
            f"entry level mismatch: meta {entry_level} vs tuple "
            f"{elements[entry_key]['level']}"
        )

    level0: list[list[int]] = []
    upper: dict[int, dict[int, list[int]]] = {}
    deleted: list[bool] = []
    node_tokens: list[list[str]] = []
    max_seen_level = 0
    for i, key in enumerate(ordered_keys):
        elem = elements[key]
        lvl = int(elem["level"])
        max_seen_level = max(max_seen_level, lvl)
        nb_key = elem["neighbor_tid"]
        if nb_key not in neighbors:
            raise GraphFormatError(f"neighbor tuple {nb_key} for element {key} missing")
        slots = neighbors[nb_key]
        expected_count = (lvl + 2) * m
        if len(slots) != expected_count:
            raise GraphFormatError(
                f"neighbor tuple {nb_key} has {len(slots)} slots, expected {expected_count}"
            )

        def resolve(slot: tuple[int, int] | None) -> int | None:
            if slot is None:
                return None
            if slot not in node_index:
                raise GraphFormatError(f"edge from {key} points to missing tuple {slot}")
            target = node_index[slot]
            if elements[slot]["level"] < 0:
                raise GraphFormatError("negative target level")
            return target

        layer0_start = lvl * m
        layer0_slots = slots[layer0_start : layer0_start + 2 * m]
        adj = []
        for slot in layer0_slots:
            target = resolve(slot)
            if target is not None:
                adj.append(target)
        level0.append(adj)
        for upper_lvl in range(1, lvl + 1):
            start = (lvl - upper_lvl) * m
            row = []
            for slot in slots[start : start + m]:
                target = resolve(slot)
                if target is not None:
                    if elements[ordered_keys[target]]["level"] < upper_lvl:
                        raise GraphFormatError(
                            f"layer-{upper_lvl} edge to lower-level node"
                        )
                    row.append(target)
            if row:
                upper.setdefault(upper_lvl, {})[i] = row
        deleted.append(elem["deleted"])
        if elem["deleted"]:
            node_tokens.append([])
        else:
            node_tokens.append([f"({b},{o})" for (b, o) in elem["heaptids"]])

    return HnswGraph(
        engine="pgvector",
        n_nodes=len(ordered_keys),
        entry=entry,
        max_level=max_seen_level,
        level0=level0,
        upper=upper,
        deleted=deleted,
        node_tokens=node_tokens,
        meta={
            "version": version,
            "dimensions": dimensions,
            "m": m,
            "ef_construction": ef_construction,
            "entry_level": entry_level,
            "insert_page": insert_page,
            "pages": page_count,
            "elements": len(ordered_keys),
            "neighbor_tuples": len(neighbors),
        },
    )


def read_pgvector_file(path: str | Path) -> HnswGraph:
    return read_pgvector_bytes(Path(path).read_bytes())
