"""Model identity: git commit plus a hash of the given config files.

A missing git commit is the literal ``nogit``. The hash is never invented
from memory; a missing config file raises.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def model_version(repo_root: Path, config_paths: list[Path]) -> str:
    """Return ``{commit}+{sha256}`` for ``config_paths`` in the given order.

    The digest is SHA-256 of the config bytes concatenated in list order.
    Git is consulted only at ``repo_root``. If that directory is not a
    repository, or git fails, the commit half is ``nogit``.
    """
    root = Path(repo_root)
    paths = [Path(item) for item in config_paths]
    if not paths:
        raise ValueError("model_version requires at least one config file")
    hasher = hashlib.sha256()
    for path in paths:
        hasher.update(path.read_bytes())
    return f"{_git_commit(root)}+{hasher.hexdigest()}"


def _git_commit(repo_root: Path) -> str:
    if not (repo_root / ".git").exists():
        return "nogit"
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "nogit"
    token = completed.stdout.strip().lower()
    if len(token) != 40 or any(char not in "0123456789abcdef" for char in token):
        return "nogit"
    return token
