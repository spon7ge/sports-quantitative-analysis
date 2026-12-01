"""model_version is the git commit plus a hash of the given config files."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from model_version import model_version


def test_model_version_hashes_a_temp_config_and_uses_nogit_off_repo(
    tmp_path: Path,
) -> None:
    config = tmp_path / "stage.yaml"
    payload = b"margin_sd: 12.5\n"
    config.write_bytes(payload)
    version = model_version(tmp_path, [config])
    digest = hashlib.sha256(payload).hexdigest()
    assert version == f"nogit+{digest}"
    config.write_bytes(b"margin_sd: 13\n")
    changed = model_version(tmp_path, [config])
    assert changed.startswith("nogit+")
    assert changed != version


def test_config_hash_follows_path_order(tmp_path: Path) -> None:
    first = tmp_path / "a.yaml"
    second = tmp_path / "b.yaml"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    forward = model_version(tmp_path, [first, second]).split("+", 1)[1]
    backward = model_version(tmp_path, [second, first]).split("+", 1)[1]
    assert forward == hashlib.sha256(b"ab").hexdigest()
    assert backward == hashlib.sha256(b"ba").hexdigest()


def test_missing_config_is_not_invented(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        model_version(tmp_path, [tmp_path / "missing.yaml"])


def test_repo_git_prefix_is_a_hash_or_nogit(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    config = tmp_path / "stage.yaml"
    config.write_bytes(b"a: 1\n")
    prefix, digest = model_version(repo, [config]).split("+", 1)
    assert digest == hashlib.sha256(b"a: 1\n").hexdigest()
    if prefix != "nogit":
        assert len(prefix) == 40
        int(prefix, 16)


def test_empty_config_list_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        model_version(tmp_path, [])
