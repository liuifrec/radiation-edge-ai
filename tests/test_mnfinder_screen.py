import json
import runpy
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")


def test_dense_keeps_overlapping_crop_identity():
    from radiation_edge_ai.mnfinder_screen import dense_ids

    original = np.array([[0, 91, 0, 91], [128, 128, 0, 0]])
    np.testing.assert_array_equal(dense_ids(original), [[0, 1, 0, 1], [2, 2, 0, 0]])
    for bad in [np.zeros((3, 3, 1)), np.array([[-1, 0]])]:
        with pytest.raises(ValueError):
            dense_ids(bad)


def test_panel_rejects_duplicate_or_unfrozen_sources(tmp_path):
    from radiation_edge_ai.mnfinder_screen import REV, read_panel

    row = {
        "revision": REV,
        "fields": [{"file": f"field-{i:02}.npz", "field": "repeat"} for i in range(16)],
    }
    path = tmp_path / "panel.json"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Unexpected"):
        read_panel(path)
    for i, field in enumerate(row["fields"]):
        field.update(
            field=f"{i}.tif",
            image_sha256="",
            mn_mask_sha256="",
            nucleus_mask_sha256="",
            source_shape=[400, 400],
            yx=[40, 40],
        )
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="membership"):
        read_panel(path)


def test_gate_distinguishes_argmax_float_tolerance_and_identity():
    from radiation_edge_ai.mnfinder_screen import compare_witness

    ref = np.zeros((1, 3, 128, 128), dtype=np.float32)
    actual = ref.copy()
    actual[0, 1, 0, 0] = 1e-6
    close = compare_witness(ref, actual)
    assert close["allclose"] and close["argmax_changes"] == 1
    actual[0, 0, 0, 0] = 0.2
    assert not compare_witness(ref, actual)["allclose"]
    actual[0, 0, 0, 0] = np.nan
    assert not compare_witness(ref, actual)["finite"]
    with pytest.raises(ValueError, match="shape"):
        compare_witness(ref, actual[..., :-1])
    with pytest.raises(ValueError, match="float32"):
        compare_witness(ref, actual.astype(float))


def test_vendor_requires_authenticated_receipt_before_output(tmp_path):
    source = Path(__file__).resolve().parents[1] / "scripts/analysis/screen_mndino_kl720.py"
    screen = runpy.run_path(str(source))["screen_mnfinder"]
    (tmp_path / "parity.json").write_text(json.dumps({"passed": True}))
    with pytest.raises(ValueError, match="parity-qualified"):
        screen(tmp_path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_deepfoci_original_xyz_and_crop_membership():
    from radiation_edge_ai.deepfoci_public import QUADRANTS, crop_points

    policy = Path(__file__).resolve().parents[1] / "docs/DEEPFOCI_TRAINING_QUADRANTS_V1.json"
    assert QUADRANTS.tolist() == json.loads(policy.read_text())["origins_yxz"]
    np.testing.assert_array_equal(
        crop_points([[585, 409, 1], [1, 1, 1], [1362, 1010, 50]]), [[0, 0, 0]]
    )
