"""Check portable evidence integrity and the distinction between files and scientific values."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "reader/figures"
CHECK = runpy.run_path(str(PACKAGE / "verify.py"))


def test_portable_scientific_inputs_are_complete_and_identified():
    manifest = json.loads((PACKAGE / "inputs.json").read_bytes())
    assert set(manifest) == {p.name for p in (PACKAGE / "data").iterdir() if p.is_file()}
    for name, identity in manifest.items():
        assert hashlib.sha256((PACKAGE / "data" / name).read_bytes()).hexdigest() == identity
    expected = json.loads((PACKAGE / "expected.json").read_bytes())["figures"]
    assert set(expected) == {f"figure-{n}" for n in range(1, 7)}


def test_scientific_check_preserves_values_and_membership():
    scientific = CHECK["numeric_hash"]
    source = b'{"x": 1.234567891234, "membership": ["a", "b"]}'
    assert scientific(source) == scientific(b'{"membership":["a","b"],"x":1.234567891235}')
    assert scientific(source) != scientific(b'{"membership":["a","b"],"x":1.2345}')
    assert scientific(source) != scientific(b'{"membership":["b","a"],"x":1.234567891234}')


def test_declines_a_substituted_result(tmp_path):
    (tmp_path / "figure-1.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="membership differs"):
        CHECK["verify"](tmp_path)
