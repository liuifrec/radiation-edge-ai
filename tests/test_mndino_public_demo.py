from pathlib import PurePosixPath

import numpy as np
import pytest

from radiation_edge_ai import mndino_demo as demo


def test_native_refuses_substituted_membership(tmp_path):
    path = tmp_path / "membership.json"
    path.write_text('{"fields":[]}', encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected membership"):
        demo.read_panel(path)


def test_filename_selection_uses_only_original_test_images():
    names = (
        "test/images/IXMb.tif",
        "train/images/IXMa.tif",
        "test/images/20X_b.tif",
        "test/nuclei_masks/IXMa.tif",
        "test/images/2022-a.tif",
        "test/images/IXMc.tif",
    )
    fields = demo.select_fields(demo.ROOT / PurePosixPath(name) for name in names)
    assert fields == [("IXM", "IXMb.tif"), ("dated", "2022-a.tif"), ("20X", "20X_b.tif")]


def test_region_uses_entire_field_intensity_range():
    image = np.full((324, 326), 42, dtype=np.uint16)
    image[0, 0], image[-1, -1] = 2, 82
    crop, region = demo.central_region(image)
    assert (region[0].start, region[1].start) == (2, 3)
    assert crop.shape == (320, 320)
    assert np.all(crop == 0.5)
    with pytest.raises(ValueError, match="Constant"):
        demo.central_region(np.zeros((320, 320)))


def test_touching_reference_nuclei_and_one_to_one_matching():
    pytest.importorskip("scipy")
    ref = demo.instance_labels(np.array([[0, 9, 9, 41, 41]]), reference_ids=True)
    pred = demo.instance_labels(ref > 0)
    score = demo.score(pred, ref)
    assert (score["predicted"], score["reference"], score["tp"], score["fn"]) == (1, 2, 1, 1)
    assert score["f1_iou50"] == pytest.approx(2 / 3)
    assert score["dice"] == 1
    empty = demo.score(pred * 0, ref * 0)
    assert empty["f1_iou50"] is None and empty["dice"] is None


def test_catalogue_exposes_candidate_without_physical_execution_modes():
    from radiation_edge_ai.hardware.deployment_catalogue import report
    row, = report("mndino-v1")["models"]
    assert row["track"] == "experimental" and row["workspace_modes"] == {}
    assert row["artifacts"]["checkpoint"]["sha256"] == "cefd08c6a5dfcc636d8c2ff888ec0dd6ddcc9127295b05e9b2aa8c8be0cb6a7d"
