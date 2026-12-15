"""Synthetic contracts only. Do not open any StarDist readout or launch a vendor job."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import stardist_equalize_fp32

    return stardist_equalize_fp32


def test_authorization_and_training_are_required_before_readout(gate, tmp_path, monkeypatch):
    args = SimpleNamespace(
        authorize_readout=False, source=tmp_path, output=tmp_path / "out", training_sha256="0" * 64
    )
    monkeypatch.setattr(gate, "check_graph", lambda *a: pytest.fail("unexpected native run"))
    monkeypatch.setattr(gate.bie, "prepared", lambda *a: pytest.fail("unexpected readout"))
    with pytest.raises(ValueError, match="authorization"):
        gate.run(args)
    args.authorize_readout = True
    (tmp_path / "parity.json").write_text("{}")
    with pytest.raises(ValueError, match="Training receipt changed"):
        gate.run(args)
    assert not args.output.exists()


def test_placement_requires_the_same_graph_receipt_and_no_cpu_nodes(gate, tmp_path):
    plan = gate.v4.protocol()
    vendor = tmp_path / "vendor.json"
    screen = tmp_path / "screen.json"

    def stage(cpu_nodes):
        vendor.write_text(json.dumps({
            "stage": "KL720 IP evaluation", "support_status": "supported",
            "physical_execution": False, "positive_evidence": ["fixture"],
            "cpu_partition_sources": ["fixture"], "cpu_nodes": cpu_nodes,
        }))
        screen.write_text(json.dumps({
            "stage": "KL720 IP screen", "image": plan["image"], "candidate": plan["id"],
            "onnx_sha256": "v4", "export_receipt_sha256": "training",
            "physical_execution": False, "returncode": 0, "passed": True,
            "artifacts": {"vendor.json": gate.sha(vendor)},
        }))
        return gate.sha(screen)

    identity = stage([])
    gate.placement(tmp_path, identity, "v4", "training")
    with pytest.raises(ValueError, match="does not bind"):
        gate.placement(tmp_path, identity, "another", "training")
    with pytest.raises(ValueError, match="does not bind"):
        gate.placement(tmp_path, identity, "v4", "stale")
    vendor.write_text("{}")
    with pytest.raises(ValueError, match="does not bind"):
        gate.placement(tmp_path, identity, "v4", "training")
    with pytest.raises(ValueError, match="full-neural"):
        gate.placement(tmp_path, stage(["Relu"]), "v4", "training")
    with pytest.raises(ValueError, match="Changed placement"):
        gate.placement(tmp_path, identity, "v4", "training")


def test_ancestor_comparison_includes_background_and_bound_inputs(gate, tmp_path):
    pytest.importorskip("scipy.sparse.csgraph")
    original, current = tmp_path / "original", tmp_path / "current"
    original.mkdir()
    current.mkdir()
    x = np.zeros((1, 1, 320, 320), dtype=np.float32)
    prob = np.zeros((1, 1, 160, 160), dtype=np.float32)
    rays = np.zeros((1, 32, 160, 160), dtype=np.float32)
    mask = np.zeros((320, 320), dtype=np.int32)
    mask[12:25, 45:60] = 1
    leaf = "field-00.npz"
    np.save(tmp_path / "x.npy", x)
    np.savez(original / leaf, probability=prob, distance=rays, nuclei=mask)
    old = {"field": "a", "source_sha256": "sha", "witness": leaf,
           "witness_sha256": gate.sha(original / leaf), "passed": True}
    row = {"id": "a", "source_sha256": "sha", "input": "x.npy",
           "input_sha256": gate.sha(tmp_path / "x.npy")}

    def evaluate():
        np.savez(current / leaf, input=x, graph_probability=prob, graph_distance=rays, nuclei=mask)
        new = {**old, "witness_sha256": gate.sha(current / leaf)}
        return gate.compare_field(new, old, row, current, original, tmp_path, gate.bie.policy()["fp32"])

    assert evaluate()["passed"]
    rays[0, 31, -1, -1] = 0.5
    result = evaluate()
    assert result["vs_ancestor_heads"]["distance"]["different_float_words"] == 1
    assert not result["passed"]
    x[0, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="Normalized input changed"):
        evaluate()
    row["id"] = "b"
    with pytest.raises(ValueError, match="Changed readout order"):
        evaluate()
