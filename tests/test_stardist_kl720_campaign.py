from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

path = Path(__file__).parents[1] / "scripts/analysis/check_stardist_kl720.py"
spec = spec_from_file_location("check_stardist_kl720", path)
candidate = module_from_spec(spec)
spec.loader.exec_module(candidate)
gates = candidate.load(candidate.POLICY)["fp32"]


def test_heads_are_checked_separately_on_all_pixels():
    prob = np.zeros(candidate.SHAPES[0], dtype=np.float32)
    dist = np.zeros(candidate.SHAPES[1], dtype=np.float32)
    different = dist.copy()
    different[0, 27, 13, 8] = -0.5
    assert candidate.head_metrics(prob, prob, "probability", gates)["allclose"]
    assert not candidate.head_metrics(different, dist, "distance", gates)["allclose"]
    with pytest.raises(ValueError, match="head"):
        candidate.head_metrics(prob, dist, "distance", gates)


def test_same_count_does_not_imply_instance_or_morphology_agreement():
    pytest.importorskip("scipy.sparse.csgraph")
    archived = np.zeros((8, 8), dtype=np.int32)
    archived[:3, :3] = 1
    displaced = archived[::-1].copy()
    assert candidate.instances(archived, archived, gates)["passed"]
    result = candidate.instances(displaced, archived, gates)
    assert result["predicted"] == result["reference"] == 1
    assert result["tp"] == 0 and not result["passed"]
    shrunk = archived.copy()
    shrunk[2] = 0
    assert not candidate.instances(shrunk, archived, gates)["passed"]


def test_vendor_rejects_unqualified_input_before_docker(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    import screen_stardist_kl720 as vendor

    (tmp_path / "parity.json").write_text('{"passed": false}')
    with pytest.raises(ValueError, match="registered native-to-ONNX"):
        vendor.screen(tmp_path, tmp_path / "result", "optimize", None)
    assert not (tmp_path / "result").exists()
