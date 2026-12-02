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


def test_training_precision_uses_signed_codes_and_per_ray_scales(monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    from stardist_training_precision import nearest

    x = np.array([[[[-70, 0.37, 70]], [[-20, 0.37, 20]]]], dtype=np.float32)
    projected, clipped = nearest(
        x,
        {
            "onnx_shape": list(x.shape),
            "shape": list(x.shape),
            "bitw": 8,
            "ch_dim": 1,
            "scale": [1, 2],
            "radix": [1, 2],
        },
    )
    np.testing.assert_array_equal(projected, [[[[-64, 0.5, 63.5]], [[-16, 0.375, 15.875]]]])
    assert clipped == 4 / 6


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


def test_fixed_repeat_group_kernel_keeps_channels_and_spatial_order(monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from stardist_fixed_repeat import block_result

    x = np.arange(-6, 6, dtype=np.float32).reshape(1, 3, 2, 2)
    conv = onnx.helper.make_node(
        "ConvTranspose", ["x", "ones"], ["y"], group=3, strides=[2, 2], kernel_shape=[2, 2]
    )
    weight = onnx.numpy_helper.from_array(np.ones((3, 1, 2, 2), np.float32), "ones")
    original = onnx.helper.make_model(
        onnx.helper.make_graph([], "contract", [], []),
        opset_imports=[onnx.helper.make_opsetid("", 11)],
    )
    original.ir_version = 7
    actual = block_result([conv], [weight], x, (1, 3, 4, 4), original)
    np.testing.assert_array_equal(actual, x.repeat(2, axis=2).repeat(2, axis=3))


def test_split_gate_rejects_duplicate_effective_pixels_with_distinct_source_files(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(path.parent))
    import stardist_bie as pilot

    split = [
        {
            "id": str(i),
            "role": "calibration" if i < 12 else "readout",
            "source_group": "train" if i < 12 else "test",
            "source_sha256": f"file-{i}",
            "full_pixels_sha256": f"full-{i}",
            "crop_pixels_sha256": f"crop-{i}",
            "normalized_sha256": f"normalized-{i}",
            "staged_npy_sha256": f"tensor-{i}",
        }
        for i in range(28)
    ]
    split[12]["normalized_sha256"] = split[0]["normalized_sha256"]
    pilot.write(
        tmp_path / "split-audit.json",
        {"rows": split, "clean_training_ids": [r["id"] for r in split[:12]]},
    )
    monkeypatch.setattr(pilot, "SPLIT_AUDIT", pilot.sha(tmp_path / "split-audit.json"))
    data = [
        {
            "id": r["id"],
            "source_group": r["source_group"],
            "source_sha256": r["source_sha256"],
            "input_sha256": r["staged_npy_sha256"],
        }
        for r in split
    ]
    pilot.write(
        tmp_path / "inputs.json",
        {
            "variant": pilot.CANDIDATE,
            "split_audit_sha256": pilot.SPLIT_AUDIT,
            "split_policy_sha256": pilot.SPLIT_POLICY,
            "sources_sha256": pilot.SOURCES,
            "readout_parity_sha256": pilot.ORIGINAL_PARITY,
            "policy_sha256": pilot.POLICY_HASH,
            "calibration": data[:12],
            "readout": data[12:],
        },
    )
    monkeypatch.setattr(pilot, "load_tensor", lambda root, row: None)
    with pytest.raises(ValueError, match="Aliased calibration"):
        pilot.prepared(tmp_path, pilot.sha(tmp_path / "inputs.json"))
