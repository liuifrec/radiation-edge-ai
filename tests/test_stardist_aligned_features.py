"""Synthetic training-only contracts for the bounded v5 feature capture."""

import ast
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import stardist_aligned_features as module

    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("unexpected launch"))
    return module


def test_native_tap_requires_signed_layout_and_vendor_float_agreement(probe, tmp_path):
    layer = {"index": 42, "vendor_tensor": "conv/Relu", "shape": [1, 2, 1, 2]}
    desc = {
        "output_scale": [[1, 2]],
        "output_datapath_radix": [[2, 1]],
        "output_datapath_bitwidth": [8],
    }
    words = np.array([-128, -1, 2, 127], dtype="i1")
    words.tofile(str(tmp_path / "layer_conv_Relu_fx.bin"))
    floats = tmp_path / "layer_conv_Relu_fl.txt"
    floats.write_text("-32 -0.25 0.5 31.75")
    dims = tmp_path / "layer_conv_Relu_output_size.csv"
    dims.write_text("2,2,1,1")
    case = tmp_path / "case"
    case.mkdir()
    result = probe.tap(tmp_path, case, layer, desc)
    assert result["native_float_max_abs"] == 0 and result["dtype"] == "|i1"
    assert (case / result["file"]).read_bytes() == words.tobytes()
    floats.write_text("-32 -0.25 0.5 31.5")
    with pytest.raises(ValueError, match="Signed decoding"):
        probe.tap(tmp_path, case, layer, desc)
    dims.write_text("2,1,2,1")
    with pytest.raises(ValueError, match="signed layout"):
        probe.tap(tmp_path, case, layer, desc)


def test_terminal_requires_order_and_exact_v5_values(probe, tmp_path):
    member, tensors = {"heads": {}}, {}
    outputs = ["Identity:0", "Identity_1:0"]
    for key, (name, channels) in zip(outputs, probe.train.HEADS):
        head = np.zeros((1, channels, 160, 160), dtype=np.float32)
        path = tmp_path / (name + ".npy")
        np.save(path, head, allow_pickle=False)
        member["heads"][name] = {"file": path.name, "sha256": probe.digest(path)}
        tensors[key] = [head[0] if channels == 1 else head]
    probe.terminal(tensors, outputs, member, tmp_path)
    with pytest.raises(ValueError, match="terminal order"):
        probe.terminal(tensors, outputs[::-1], member, tmp_path)
    tensors[outputs[1]][0][0, -1, -1, -1] = np.float32(1e-9)
    with pytest.raises(ValueError, match="distance"):
        probe.terminal(tensors, outputs, member, tmp_path)
    (tmp_path / "probability.npy").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="terminal witness"):
        probe.terminal(tensors, outputs, member, tmp_path)


def test_capture_mounts_only_four_train_inputs_and_eight_heads(probe, tmp_path):
    ast.parse(Path(probe.__file__).read_text(encoding="utf8"), feature_version=7)
    model = tmp_path / "stem-v5-bie"
    outputs = tmp_path / "stem-v5-training/raw"
    inputs = tmp_path / probe.INPUTS
    (model / "metadata").mkdir(parents=True)
    (model / "metadata/radix.json").touch()
    (model / probe.train.BIE).touch()
    outputs.mkdir(parents=True)
    inputs.mkdir()
    plan = {"members": []}
    assert probe.INDICES == (1, 4, 7, 10) and probe.TAPS == (42, 87)
    for i in probe.INDICES:
        member = {"training_index": i, "input": f"train-{i:02d}.npy", "heads": {}}
        (inputs / member["input"]).touch()
        for head, _ in probe.train.HEADS:
            path = outputs / f"{i:02d}-{head}.npy"
            path.touch()
            member["heads"][head] = {"file": path.name}
        plan["members"].append(member)
    (inputs / "readout-00.npy").touch()
    probe.write(tmp_path / "mapping.json", plan)
    command = probe.command(tmp_path, tmp_path, tmp_path, plan)
    assert command[command.index("--network") + 1] == "none"
    assert command[command.index("--pull") + 1] == "never"
    assert command[command.index("--cpus") + 1] == "2"
    assert command[command.index("--memory") + 1] == "3g"
    assert command[command.index(probe.IMAGE) + 1 : command.index(probe.IMAGE) + 5] == [
        "-k",
        "10",
        "900",
        "/workspace/miniconda/bin/python",
    ]
    mounts = [command[i + 1] for i, item in enumerate(command) if item == "-v"]
    assert [m.split(":/inputs/")[-1] for m in mounts if ":/inputs/" in m] == [
        f"train-{i:02d}.npy:ro" for i in probe.INDICES
    ]
    assert len([m for m in mounts if ":/training/" in m]) == 8
    assert [m for m in mounts if not m.endswith(":ro")] == [f"{tmp_path.resolve()}:/evidence"]
    plan["members"][0]["input"] = "readout-00.npy"
    with pytest.raises(ValueError, match="training mount"):
        probe.command(tmp_path, tmp_path, tmp_path, plan)
    plan["members"].reverse()
    with pytest.raises(ValueError, match="four historical"):
        probe.command(tmp_path, tmp_path, tmp_path, plan)


def test_receipt_verification_rejects_tampered_feature_buffer(probe, tmp_path, monkeypatch):
    layers = [
        {"index": tap, "shape": [1, 1, 1, 1], "vendor_tensor": "fixture"} for tap in probe.TAPS
    ]
    members = [
        {"id": str(i), "input_sha256": str(i), "heads": {"example": str(i)}} for i in probe.INDICES
    ]
    plan = {"members": members, "layers": layers}
    monkeypatch.setattr(probe, "mapping", lambda *a: plan)
    monkeypatch.setattr(probe, "command", lambda *a: ["fixture"])
    probe.write(tmp_path / "mapping.json", plan)
    identity = probe.digest(tmp_path / "mapping.json")
    receipts = probe.receipts(tmp_path)
    for member, path in zip(members, receipts):
        path.parent.mkdir()
        features = []
        for tap in probe.TAPS:
            file = path.parent / f"tap-{tap:02d}.bin"
            file.write_bytes(b"a")
            features.append(
                {
                    "file": file.name,
                    "index": tap,
                    "dtype": "|i1",
                    "sha256": probe.digest(file),
                    "native_float_max_abs": 0.0,
                    "native_prefix": "layer_fixture",
                }
            )
        probe.write(
            path,
            {
                "id": member["id"],
                "input_sha256": member["input_sha256"],
                "mapping_sha256": identity,
                "bie_sha256": probe.BIE,
                "matched_heads": member["heads"],
                "features": features,
            },
        )
    log = tmp_path / "vendor.log"
    log.touch()
    probe.write(
        tmp_path / "launch.json",
        {
            "command": ["fixture"],
            "physical_execution": False,
            "returncode": 0,
            "mapping_sha256": identity,
            "log_sha256": probe.digest(log),
            "receipts_sha256": [probe.digest(p) for p in receipts],
        },
    )
    assert probe.verify(tmp_path, tmp_path, tmp_path) == plan
    (receipts[-1].parent / "tap-87.bin").write_bytes(b"b")
    with pytest.raises(ValueError, match="feature buffer"):
        probe.verify(tmp_path, tmp_path, tmp_path)
    log.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="capture or launch"):
        probe.verify(tmp_path, tmp_path, tmp_path)
