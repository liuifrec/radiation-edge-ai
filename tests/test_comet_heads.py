import json
from pathlib import Path

import numpy as np
import pytest

from radiation_edge_ai.comet_demo import PANELS, digest, select_fields
from radiation_edge_ai.comet_heads import POLICY_SHA, array_sha, compare, semantics


def test_frozen_membership_roles_and_protocol_identity():
    path = Path(__file__).resolve().parents[1] / "docs/COMPASS_RAW_HEADS_V2.json"
    policy = json.loads(path.read_text("utf-8"))
    assert digest(path.read_bytes().replace(b"\r\n", b"\n")) == POLICY_SHA
    names = [
        f"{split}/{stratum}{i}.jpg"
        for split in ("TRAIN_DATA", "TEST_DATA")
        for stratum in ("normal", "hard")
        for i in range(15)
    ]
    strata = {Path(x).stem: "".join(c for c in Path(x).stem if not c.isdigit()) for x in names}
    original = {p for _, p in select_fields(names, strata)}
    cohorts = {}
    for role, key in [("engineering", "engineering-v2"), ("public_test", "public-test-v2")]:
        split, count, skip, _ = PANELS[key]
        assert policy[role] == {"partition": split, "per_stratum": count, "skip_per_stratum": skip}
        cohorts[key] = {p for _, p in select_fields(names, strata, count, split=split, skip=skip)}
        assert len(cohorts[key]) == count * 2
        assert not (cohorts[key] & original)
    assert not (cohorts["engineering-v2"] & cohorts["public-test-v2"])


def test_host_gate_preserves_order_and_counts_binary_pixel_changes():
    classes = np.array([1, 2])
    masks = np.array([[1, 7], [3, 9]], dtype=np.uint8)
    assert semantics(classes, masks, classes, masks.copy())["passed"]
    changed = masks.copy()
    changed[1, 1] ^= 3
    score = semantics(classes, masks, classes, changed)
    assert not score["passed"] and score["mask_pixels_changed"] == 2
    score = semantics(classes, masks, classes[::-1], masks)
    assert not score["passed"] and score["mask_pixels_changed"] is None


def test_raw_head_gate_uses_the_decoded_graph_tolerance():
    policy = {"numerical_gate": {"absolute": 1e-4, "relative": 1e-4}}
    ref = np.array([0.0, 1.0], dtype=np.float32)
    candidate = ref.copy()
    candidate[0] = 0.00015
    assert compare([ref], [candidate], ["logits"], policy)[0]["outside"] == 1
    assert array_sha(ref) != array_sha(candidate)
    with pytest.raises(ValueError, match="Unexpected neural output shape"):
        compare([ref], [candidate.reshape(2, 1)], ["logits"], policy)


def test_decoder_probe_copies_only_the_authenticated_downstream_graph(tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    from onnx.reference import ReferenceEvaluator

    from radiation_edge_ai import comet_decoder_probe as probe
    from radiation_edge_ai.comet_demo import file_hash

    def scalar(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1])

    original_heads = [helper.make_node("Identity", ["image"], [name]) for name in probe.CUTS]
    nodes = [
        *original_heads,
        helper.make_node("Sum", [*probe.CUTS, "offset"], ["detections"]),
        helper.make_node("Neg", ["image"], ["prototypes"]),
    ]
    graph = helper.make_graph(
        nodes,
        "cut",
        [scalar("image")],
        [scalar("detections"), scalar("prototypes")],
        [helper.make_tensor("offset", TensorProto.FLOAT, [1], [-1.0])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    path = tmp_path / "original.onnx"
    onnx.save(model, str(path))
    with pytest.raises(ValueError, match="authenticated"):
        probe.decoder_subgraph(path, [[1]] * 4)
    monkeypatch.setattr(probe, "ORIGINAL", file_hash(path))
    trimmed = probe.decoder_subgraph(path, [[1]] * 4)
    assert [op.op_type for op in trimmed.graph.node] == ["Sum"]
    values = {name: np.array([i], dtype=np.float32) for i, name in enumerate(probe.CUTS)}
    np.testing.assert_array_equal(ReferenceEvaluator(trimmed).run(None, values)[0], [5.0])
