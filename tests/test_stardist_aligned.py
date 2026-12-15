"""No model generation or readouts in the aligned training contract tests."""

from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import check_stardist_aligned

    return check_stardist_aligned


def test_plan_and_training_receipt_are_bound(gate, tmp_path):
    assert gate.v5.protocol()["id"] == "stardist-fixed-repeat-clean12-aligned-grid-v5"
    evidence = tmp_path / "parity.json"
    evidence.write_text("{}")
    with pytest.raises(ValueError, match="Wrong training receipt"):
        gate.v5.admission(tmp_path, "0" * 64)
    with pytest.raises(ValueError, match="sensitivity"):
        gate.v5.training(tmp_path, evidence)
    with pytest.raises(ValueError, match="authorization"):
        gate.v5.compare(SimpleNamespace(authorize_readout=False))


def test_shared_grid_does_not_override_another_failed_check(gate):
    span = {"scale": [1.0] * 32, "radix": [7.0] * 32}
    result = {"training_range": span, "checks": {"only_local_changes": False}}
    gate.check_grid(result)
    assert result["checks"]["shared_grid_exact"] and not result["passed"]
    result["checks"]["only_local_changes"] = True
    gate.check_grid(result)
    assert result["passed"]
    # Even a numerically equivalent coding is not the requested pair.
    span["scale"][0], span["radix"][0] = 2, 6
    gate.check_grid(result)
    assert not result["passed"]
