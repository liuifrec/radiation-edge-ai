"""Exercise v5 calibration constraints without vendor execution or calibration data."""

import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import stardist_aligned_ptq as ptq

    monkeypatch.setattr(ptq.subprocess, "run", lambda *a, **k: pytest.fail("unexpected vendor run"))
    return ptq


def test_worker_python_and_shared_grid(driver):
    for module in (driver, driver.v5):
        ast.parse(Path(module.__file__).read_text(encoding="utf8"), feature_version=7)
    plan = driver.v5.protocol()
    config = driver.configuration()
    assert config == {plan["target"]: {"radix": [7] * 32, "scale": [1] * 32}}
    raw = json.dumps(config, indent=2).encode("utf8")
    assert hashlib.sha256(raw).hexdigest() == driver.CONFIG
    assert plan["image"] == driver.bie.IMAGE
    assert (plan["model_id"], plan["version"]) == (32807, "0001")


def test_native_flow_only_allows_clean12_and_shared_grid(driver, tmp_path):
    calls = []
    model = SimpleNamespace(onnx_path="candidate.onnx")
    samples = list(range(12))

    def simulated(graph, data, target, **options):
        calls.append((graph, data, target, options))
        return ["fixture"]

    driver.analyze(simulated, model, samples, tmp_path, driver.configuration())
    (call,) = calls
    assert call[:3] == (model.onnx_path, {"fluorescence": samples}, 720)
    options = call[3]
    assert options["quan_config"] == driver.configuration()
    assert options["data_analysis_threads"] == 2
    assert options["data_analysis_pct"] == 0.999 and options["data_analysis_16b_pct"] == 0.999999
    for name in ("datapath", "model_in", "model_out", "weight", "cpu_node"):
        assert options[name + "_bitwidth_mode"] == "int8"
    for invalid in ("radix", "scale"):
        changed = driver.configuration()
        changed[driver.TARGET][invalid][-1] += 1
        with pytest.raises(ValueError, match="override"):
            driver.analyze(simulated, model, samples, tmp_path, changed)
    with pytest.raises(ValueError, match="calibration"):
        driver.analyze(simulated, model, samples[:-1], tmp_path, driver.configuration())
    assert len(calls) == 1
    with pytest.raises(ValueError, match="rejected"):
        driver.analyze(lambda *a, **k: [], model, samples, tmp_path, driver.configuration())


def test_pins_checked_before_staging(driver, tmp_path):
    args = SimpleNamespace(
        source=tmp_path,
        placement=tmp_path,
        inputs=tmp_path,
        parity=tmp_path / "parity.json",
        training_sha256="0" * 64,
        placement_sha256=driver.PLACEMENT,
        parity_sha256=driver.PARITY,
        output=tmp_path / "evidence",
    )
    with pytest.raises(ValueError, match="receipts"):
        driver.launch(args)
    assert not args.output.exists()


def test_v5_command_mounts_individual_training_arrays_only(driver, tmp_path):
    args = SimpleNamespace(
        source=tmp_path,
        placement=tmp_path,
        inputs=tmp_path,
        parity=tmp_path / "parity.json",
        training_sha256=driver.TRAINING,
        placement_sha256=driver.PLACEMENT,
        parity_sha256=driver.PARITY,
        output=tmp_path / "evidence",
    )
    rows = [{"input": f"train-{i:02d}.npy"} for i in range(12)]
    (tmp_path / "artifacts").mkdir()
    for leaf in [
        "optimized.onnx",
        "parity.json",
        "screen.json",
        "vendor.json",
        "inputs.json",
        "split-audit.json",
        "readout-00.npy",
        "artifacts/001_model_fx_report.json",
        "artifacts/005_model_fx_report.json",
        *[r["input"] for r in rows],
    ]:
        (tmp_path / leaf).touch()
    cmd = driver.command(args, rows)
    assert cmd[-8:] == [
        "/repo/scripts/analysis/stardist_aligned_ptq.py",
        "--generate",
        "--training-sha256",
        driver.TRAINING,
        "--placement-sha256",
        driver.PLACEMENT,
        "--parity-sha256",
        driver.PARITY,
    ]
    assert cmd[cmd.index("--network") + 1] == "none"
    assert cmd[cmd.index("--pull") + 1] == "never"
    assert driver.bie.IMAGE in cmd and "/workspace/miniconda/bin/python" in cmd
    mounts = [cmd[i + 1] for i, item in enumerate(cmd) if item == "-v"]
    assert [m.split(":/inputs/")[-1] for m in mounts if ".npy:" in m] == [
        r["input"] + ":ro" for r in rows
    ]
    assert not any(":/inputs:" in m or "/readout-" in m for m in mounts)
    assert [m for m in mounts if not m.endswith(":ro")] == [f"{args.output.resolve()}:/evidence"]
    for name in (
        "STARDIST_ALIGNED_V5.json",
        "stardist_aligned_ptq.py",
        "stardist_aligned.py",
        "stardist_range_pilot.py",
        "stardist_equalize_ptq.py",
    ):
        assert sum(m.endswith("/" + name + ":ro") for m in mounts) == 1
    rows[-1]["input"] = "readout-00.npy"
    with pytest.raises(ValueError, match="clean12"):
        driver.command(args, rows)


def test_frozen_identities_are_complete(driver):
    pins = {
        driver.TRAINING,
        driver.PLACEMENT,
        driver.PARITY,
        driver.GRAPH,
        driver.REPORT,
        driver.CONFIG,
        driver.SDK,
        driver.v5.POLICY,
    }
    assert len(pins) == 8
    assert all(len(pin) == 64 and bytes.fromhex(pin).hex() == pin for pin in pins)
    assert driver.TRAINING != driver.previous.TRAINING
    assert driver.PLACEMENT != driver.previous.PLACEMENT
    assert driver.PARITY != driver.previous.PARITY
    assert driver.GRAPH != driver.previous.GRAPH
