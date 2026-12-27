"""Shared helpers for strandscan experiment scripts."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
RUNTIME = ROOT / ".runtime"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def ensure_dirs() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)


def write_report(filename: str, obj: dict) -> Path:
    ensure_dirs()
    path = REPORTS / filename
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
    return path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(path: str | Path) -> str:
    base = Path(path)
    h = hashlib.sha256()
    if base.is_file():
        return sha256_file(base)
    for p in sorted(base.rglob("*")):
        if p.is_file():
            rel = p.relative_to(base).as_posix()
            h.update(rel.encode())
            h.update(b"\0")
            h.update(bytes.fromhex(sha256_file(p)))
    return h.hexdigest()


def env_info() -> dict:
    from strandscan.stores import versions

    return {
        "versions": versions(),
        "cpu_only": True,
        "synthetic_vectors_only": True,
    }
