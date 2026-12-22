"""Checkpoint resolution for released Hugging Face policies."""

import pathlib

import pytest

from probe import data
from probe import train_utils


@pytest.mark.parametrize(
    ("uri", "repo_id", "subdir"),
    [
        ("hf://SNUMPR/ProBE-prepared", "SNUMPR/ProBE-prepared", ""),
        ("hf://SNUMPR/ProBE-view-large/9999", "SNUMPR/ProBE-view-large", "9999"),
    ],
)
def test_resolve_hf_checkpoint(tmp_path, monkeypatch, uri, repo_id, subdir):
    checkpoint_dir = tmp_path / subdir
    (checkpoint_dir / "params").mkdir(parents=True)
    prefix = f"{subdir}/" if subdir else ""

    def download(**kwargs):
        assert kwargs["repo_id"] == repo_id
        assert kwargs["allow_patterns"] == [f"{prefix}params/*", f"{prefix}assets/*", "LICENSE*", "NOTICE"]
        return str(tmp_path)

    monkeypatch.setattr(train_utils.huggingface_hub, "snapshot_download", download)
    assert train_utils.resolve_checkpoint_dir(uri) == checkpoint_dir


def test_resolve_local_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(train_utils._download, "maybe_download", pathlib.Path)
    assert train_utils.resolve_checkpoint_dir(str(tmp_path)) == tmp_path


def test_load_released_norm_stats(tmp_path, monkeypatch):
    assets = tmp_path / "assets" / "donghyun" / "libero"
    assets.mkdir(parents=True)
    (assets / "norm_stats.json").touch()
    monkeypatch.setattr(data._normalize, "load", lambda path: path)
    assert data.load_norm_stats(tmp_path) == assets
