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
    assert row["engineering"]["fixed_pooling_kl720_ip"] == "supported_no_neural_cpu_nodes"
    assert row["engineering"]["bie_fidelity"] == "fixed_pooling_default_int8_failed_frozen_dense_head_gate"
    assert row["engineering"]["nef_compilation"] == "not_run"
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


def test_positive_source_pilot_rejects_readout_rows_in_calibration(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import deepblink_smfish_bie
    from deepblink_smfish_bie import POLICY, inputs, sha
    from prepare_deepblink_smfish_ptq import indices

    policy = json.loads(POLICY.read_bytes())
    receipt = {"status": "passed", "policy_sha256": hashlib.sha256(POLICY.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
               "archive_sha256": policy["archive"]["sha256"],
               "radiation": [{"id": name[:-4]} for name in policy["radiation_witnesses"]]}
    for role in ("calibration", "engineering"):
        split = policy[role]
        ids = [f"{split['split']}_{i:03d}" for i in indices(split["size"], split["count"])]
        receipt[role] = [{"id": key, "source_sha256": key} for key in ids]
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))
    monkeypatch.setattr(deepblink_smfish_bie, "INPUTS_SHA256", sha(path))
    checked, _ = inputs(tmp_path, sha(path), POLICY)
    assert len(checked["calibration"]) == 32 and len(checked["engineering"]) == 8
    receipt["calibration"][0] = receipt["engineering"][0]
    path.write_text(json.dumps(receipt))
    monkeypatch.setattr(deepblink_smfish_bie, "INPUTS_SHA256", sha(path))
    with pytest.raises(ValueError, match="split membership"):
        inputs(tmp_path, sha(path), POLICY)


def test_deepblink_grid_threshold_coordinates_and_point_radius(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from score_deepblink_smfish_bie import points

    field = np.zeros((64, 64, 3), dtype=np.float32)
    field[4, 7] = [.50001, .25, .75]
    field[1, 1, 0] = .5
    assert points(field).tolist() == [[17., 31.]]
    pytest.importorskip("scipy")
    assert load_screen().matched([[17., 31.]], [[17., 33.]], radius=1.) == 0
    assert load_screen().matched([[17., 31.]], [[17., 33.]], radius=2.) == 1


def test_resumed_pilot_seals_only_complete_existing_arrays(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import deepblink_smfish_bie as pilot

    original = tmp_path / "interrupted"
    original.mkdir()
    (original / "fixed_pooling_int8.bie").write_bytes(b"registered BIE")
    digest = pilot.sha(original / "fixed_pooling_int8.bie")
    monkeypatch.setattr(pilot, "REGISTERED_BIE", digest)
    (original / "launch.json").write_text(json.dumps({"returncode": 124, "inputs_sha256": "gate"}))
    np.save(original / "valid_006_float.npy", np.zeros((1,64,64,3), np.float32))
    monkeypatch.setattr(pilot, "inputs", lambda *args: ({"engineering": [{"id": "valid_006"}], "radiation": []}, {}))
    args = SimpleNamespace(resume=original, bie_sha256=digest, inputs_sha256="gate", inputs=tmp_path,
                           placement=tmp_path, output=tmp_path / "resume")
    def offline(cmd, **kwargs):
        assert f"{original}:/previous:ro" in cmd
        assert cmd[-2:] == ["gate", pilot.sha(args.output/"checkpoint.json")]
        return SimpleNamespace(returncode=124)
    monkeypatch.setattr(pilot.subprocess, "run", offline)
    assert pilot.run(args) == 124
    checkpoint = pilot.read(args.output/"checkpoint.json")
    assert checkpoint["bie_sha256"] == digest
    assert checkpoint["files"] == {"valid_006_float.npy": pilot.sha(original/"valid_006_float.npy")}


def test_training_diagnostic_compares_only_represented_codes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from diagnose_deepblink_training_rounding import terminal_grid

    # Values nearest code 33 are outside the observed range. The second tested
    # cell differs by a whole step before applying terminal rounding.
    codes = np.array([0, 7, 7, 10], dtype=np.int32)
    observed = codes.astype(np.float32) / 32
    native = np.array([0, 6/32, 7/32, 33/32], dtype=np.float32)
    result = terminal_grid(native, observed, codes)
    assert result["compared_cells"] == 3
    assert result["cells_over_half_step"] == 1
    assert result["ideal_terminal_mae"] == pytest.approx(0, abs=1e-12)
    assert result["observed_bie_mae"] == pytest.approx(1/96)
    with pytest.raises(ValueError, match="constant fixed channel"):
        terminal_grid(native[:1], observed[:1], codes[:1])
