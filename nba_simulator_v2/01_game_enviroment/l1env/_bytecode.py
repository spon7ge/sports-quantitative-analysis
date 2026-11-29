"""Run a sibling module from the bytecode left in ``__pycache__``."""

from __future__ import annotations

import marshal
from pathlib import Path


def execute(namespace: dict) -> None:
    path = Path(namespace["__file__"])
    pyc = path.parent / "_pyc_store" / f"{path.stem}.cpython-312.pyc"
    if not pyc.is_file():
        raise FileNotFoundError(f"no cached bytecode for {path.name}")
    code = marshal.loads(pyc.read_bytes()[16:])
    exec(code, namespace)
