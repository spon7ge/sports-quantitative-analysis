"""Read and write one odds snapshot as a Parquet file.

Writers always land on ``.parquet``. Readers still open a leftover ``.json``
snapshot. The file is replaced only after the Parquet write finishes, so two
scrapers cannot interleave bytes in the final path.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

_SNAPSHOT_SUFFIXES = (".parquet", ".json")


def parquet_path(path: str | Path) -> Path:
    """Return the Parquet path for a snapshot, even if ``path`` ends in ``.json``."""
    target = Path(path)
    if target.suffix.lower() == ".json":
        return target.with_suffix(".parquet")
    if target.suffix.lower() != ".parquet":
        return target.with_suffix(".parquet")
    return target


def write_snapshot(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write ``payload`` as one Parquet row and return the file path."""
    if not isinstance(payload, dict):
        raise TypeError("snapshot payload must be a dict")
    dest = parquet_path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.stem}.",
        suffix=".parquet",
        dir=dest.parent,
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        _write_table(payload, tmp)
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def read_snapshot(path: str | Path) -> dict[str, Any]:
    """Load one snapshot object from Parquet or JSON."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
    elif suffix == ".parquet":
        rows = pq.read_table(source).to_pylist()
        if len(rows) != 1:
            raise ValueError(f"{source.name} expected 1 snapshot row, found {len(rows)}")
        payload = rows[0]
    else:
        raise ValueError(f"{source.name} is not a snapshot file")
    if not isinstance(payload, dict):
        raise ValueError(f"{source.name} must be a snapshot object")
    return payload


def snapshot_paths(directory: Path, pattern: str) -> list[Path]:
    """Find snapshot files for ``pattern``, which may end in ``.json`` or ``.parquet``."""
    if not directory.is_dir():
        return []
    stem = pattern
    for suffix in _SNAPSHOT_SUFFIXES:
        if pattern.endswith(suffix):
            stem = pattern[: -len(suffix)]
            break
    found: list[Path] = []
    for suffix in _SNAPSHOT_SUFFIXES:
        found.extend(path for path in directory.glob(stem + suffix) if path.is_file())
    return sorted(set(found))


def _write_table(payload: dict[str, Any], dest: Path) -> None:
    try:
        pq.write_table(pa.Table.from_pylist([payload]), dest, compression="zstd")
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
        pq.write_table(
            pa.Table.from_pylist([_null_empty_dicts(payload)]),
            dest,
            compression="zstd",
        )


def _null_empty_dicts(value: Any) -> Any:
    """Parquet cannot store a struct with no fields, so ``{}`` becomes null."""
    if isinstance(value, dict):
        if not value:
            return None
        return {key: _null_empty_dicts(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_null_empty_dicts(item) for item in value]
    return value
