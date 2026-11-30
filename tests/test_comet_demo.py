import json

import numpy as np
import pytest

from radiation_edge_ai.comet_demo import (
    render_region,
    score_masks,
    select_fields,
    tail_dna_percentage,
    write_json,
)
from radiation_edge_ai.comet_onnx import compare_outputs


def test_test_only_stratified_membership_is_stable():
    groups = {f"{g}{i}": g for g in ("hard", "normal") for i in range(5)}
    inputs = [
        f"archive/{split}/images/{name}.jpg"
        for name in groups
        for split in ("TRAIN_DATA", "TEST_DATA")
    ]
    members = select_fields(inputs, groups)
    assert members == select_fields(reversed(inputs), groups)
    assert [g for g, _ in members] == ["normal"] * 3 + ["hard"] * 3
    assert all("/TEST_DATA/" in path for _, path in members)


def test_comet_head_and_tail_contour_and_one_to_one_mask_matching():
    ref = render_region(
        {
            "shape_attributes": {
                "name": "polyline",
                "all_points_x": [5, 5, 16, 5],
                "all_points_y": [5, 8, 5, 2],
            }
        },
        (23, 17),
    )
    assert ref[5, 2] and ref[5, 16] and not ref[10, 16]
    circle = render_region(
        {"shape_attributes": {"name": "circle", "cx": 5, "cy": 5, "r": 3}}, (23, 17)
    )
    assert not circle[5, 16]
    matches, dice = score_masks(np.stack([ref]), np.stack([ref, ref]))
    assert matches == [{"reference": 0, "prediction": 0, "iou": 1.0}]
    assert dice == 1.0
    matches, dice = score_masks(np.stack([ref]), np.empty((0, *ref.shape), bool))
    assert matches == [] and dice == 0.0


def test_onnx_gate_checks_every_element_and_keeps_outputs_separate():
    gate = {"outputs": ["boxes", "prototypes"], "rtol": 1e-4, "atol": 1e-4}
    ref = [np.zeros(3, np.float32), np.ones(4, np.float32)]
    out = [ref[0].copy(), ref[1].copy()]
    out[1][3] = 1.001
    report = compare_outputs(ref, out, gate)
    assert [r["outside"] for r in report] == [0, 1]
    witness = report[1]["first_16_exceptions"][0]
    assert witness["index"] == [3] and witness["pytorch"] == 1.0
    assert witness["abs_error"] > witness["allowed_abs_error"]
    with pytest.raises(ValueError, match="shape or precision"):
        compare_outputs(ref, [r.astype(float) for r in out], gate)
    out[0][0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        compare_outputs(ref, out, gate)


def test_frozen_membership_is_write_once(tmp_path):
    path = tmp_path / "membership.json"
    write_json(path, {"fields": ["a"]})
    with pytest.raises(FileExistsError):
        write_json(path, {"fields": ["b"]})
    assert json.loads(path.read_text()) == {"fields": ["a"]}


def test_tail_dna_unit_conversion_checks_the_integrated_intensity_ratio():
    row = {"tail_dna_percent": "0.125", "tail_dna_content": "12.5", "comet_dna_content": "100"}
    assert tail_dna_percentage(row) == 12.5
    with pytest.raises(ValueError, match="intensity ratio"):
        tail_dna_percentage({**row, "tail_dna_percent": "12.5"})


def test_catalogue_exposes_candidate_without_physical_execution_modes():
    from radiation_edge_ai.hardware.deployment_catalogue import report
    row, = report("compass-yolo11x-comet")["models"]
    assert row["track"] == "experimental" and row["workspace_modes"] == {}
    assert row["artifacts"]["checkpoint"]["sha256"] == "4792f1af1dfeeb038541790bfafc22fb0661c4c98765fce82774eda6b2a51dfd"
