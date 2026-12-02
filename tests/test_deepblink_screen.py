import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from radiation_edge_ai.hardware.deployment_catalogue import catalogue


def load_screen():
    path = Path(__file__).resolve().parents[1] / "scripts" / "screen_deepblink_foci.py"
    spec = importlib.util.spec_from_file_location("deepblink_screen", path)
    screen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(screen)
    return screen


def test_deepblink_matching_preserves_distinct_spots_and_inclusive_radius():
    pytest.importorskip("scipy")
    screen = load_screen()
    reference = np.array([[0, 0], [0, 5]])
    predicted = np.array([[0, 1], [0, -5]])
    assert screen.matched(reference, predicted) == 2
    assert screen.matched(reference, predicted[:1]) == 1
    assert screen.matched(reference, [[6, 0]]) == 0
    assert screen.matched(reference, []) == 0


def test_deepblink_catalogue_keeps_transfer_screen_experimental():
    row = catalogue()["deepblink-smfish1"]
    assert row["track"] == "experimental"
    assert row["artifacts"]["checkpoint"][1] == load_screen().WEIGHT
    assert row["engineering"]["physical_kl720"] == "not_run"


def test_pooling_graph_gate_authenticates_graph_and_measured_receipt(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import screen_deepblink_vendor as screen

    witnesses = {"z012.npz": "first", "z025.npz": "middle", "z037.npz": "last"}
    monkeypatch.setattr(screen, "verify", lambda native, export: witnesses)
    export, pooled = tmp_path / "original", tmp_path / "pooled"
    pooled.mkdir()
    graph = pooled / "deepblink.onnx"
    graph.write_bytes(b"separate candidate")
    monkeypatch.setattr(screen, "POOL_GRAPH", screen.sha(graph))
    receipt = pooled / "receipt.json"
    receipt.write_text(json.dumps({
        "source_sha256": screen.GRAPH, "candidate_sha256": screen.POOL_GRAPH,
        "native_receipt_sha256": screen.NATIVE, "original_parity_sha256": screen.PARITY,
        "witnesses": witnesses, "status": "passed",
    }))
    monkeypatch.setattr(screen, "POOL_PARITY", screen.sha(receipt))
    assert screen.qualified_graph(tmp_path, export, None) == (export, screen.GRAPH, screen.PARITY, witnesses)
    assert screen.qualified_graph(tmp_path, export, pooled) == (pooled, screen.POOL_GRAPH, screen.POOL_PARITY, witnesses)
    graph.write_bytes(b"another graph")
    with pytest.raises(ValueError, match="registered numerical parity"):
        screen.qualified_graph(tmp_path, export, pooled)
    graph.write_bytes(b"separate candidate")
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="registered numerical parity"):
        screen.qualified_graph(tmp_path, export, pooled)


def test_rewrite_changes_only_two_named_fixed_spatial_means(tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_deepblink_pooling as pooling

    x = h.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 32, 256, 256])
    outputs = [h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 32, 1, 1])
               for name in ("first", "second", "untouched")]
    nodes = [h.make_node("Identity", ["x"], ["feature"])]
    for name, output in zip([*sorted(pooling.TARGETS), "other"], outputs):
        nodes.append(h.make_node("GlobalAveragePool", ["feature"], [output.name], name=name))
    original, candidate = tmp_path / "original.onnx", tmp_path / "candidate.onnx"
    graph = h.make_graph(nodes, "fixed-means", [x], outputs)
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 11)]), str(original))
    monkeypatch.setattr(pooling, "GRAPH", pooling.sha(original))
    assert set(pooling.rewrite(original, candidate)) == pooling.TARGETS
    changed = {node.name: node for node in onnx.load(str(candidate)).graph.node}
    assert len(changed) == len(nodes) + 2 and list(changed["other"].input) == ["feature"]
    for name in pooling.TARGETS:
        local = changed[changed[name].input[0]]
        assert local.op_type == "AveragePool" and list(local.input) == ["feature"]
        assert {a.name: list(a.ints) for a in local.attribute} == {"kernel_shape": [2, 2], "strides": [2, 2]}
