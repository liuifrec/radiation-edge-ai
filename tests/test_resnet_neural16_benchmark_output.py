"""The standalone probe must protect both completed and interrupted diagnostic runs."""
import runpy
from pathlib import Path

import pytest


def test_benchmark_requires_empty_unclaimed_output(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/analysis/benchmark_resnet_neural16_csim_pair.py"
    claim = runpy.run_path(str(script))["claim_output"]
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    claim(fresh)
    with pytest.raises(FileExistsError):
        claim(fresh)
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    archived = earlier / "stdout.log"
    archived.write_bytes(b"preserve this interrupted run")
    with pytest.raises(FileExistsError):
        claim(earlier)
    assert list(earlier.iterdir()) == [archived]
    assert archived.read_bytes() == b"preserve this interrupted run"
