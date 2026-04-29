import os
from pathlib import Path
import pytest
from cora.io.paths import resolve_pairwise70_root


def test_env_var_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("CORA_PAIRWISE70_ROOT", str(tmp_path))
    assert resolve_pairwise70_root() == tmp_path


def test_fail_closed_when_no_candidate_resolves(monkeypatch):
    monkeypatch.delenv("CORA_PAIRWISE70_ROOT", raising=False)
    with pytest.raises(FileNotFoundError, match="Pairwise70 root not found"):
        resolve_pairwise70_root(candidates=("/no/such/path1", "/no/such/path2"))
