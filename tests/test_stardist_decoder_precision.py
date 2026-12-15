"""Synthetic prospective gates only. These tests must never launch a vendor process."""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import stardist_decoder_precision as module

    monkeypatch.setattr(
        module.subprocess, "run", lambda *a, **k: pytest.fail("unexpected vendor job")
    )
    return module


def test_generation_requires_authorization_before_staging(driver):
    ast.parse(Path(driver.__file__).read_text(encoding="utf8"), feature_version=7)
    assert driver.protocol()["model_id"] != driver.v5.protocol()["model_id"]
    for action in ("place", "generate"):
        with pytest.raises(ValueError, match="authorization"):
            driver.run(SimpleNamespace(action=action, authorize_generation=False))


def test_diagnosis_needs_replicated_signed_interval_error_and_matching_bie_failure(driver):
    def result(index, passed):
        checks = {"probability_max_abs": passed, **{str(k): True for k in range(6)}}
        return {
            "index": index,
            "activation": {"elements": 20, "bits": 8, "dtype": "|i1"},
            "interval": {"elements": 20, "outside_one_step_count": 1},
            "vs_unprojected_ancestor": {"checks": checks},
        }

    fields = [
        {
            "id": str(i),
            "source_group": str(i),
            "scores": [result(81, True), result(83, i > 0)],
            "actual_bie": result(87, i > 0),
        }
        for i in range(4)
    ]
    evidence = driver.mechanism(fields, 83)
    assert evidence["new_failures_shared_with_bie"] == [
        {"id": "0", "limits": ["probability_max_abs"]}
    ]
    with pytest.raises(ValueError, match="named"):
        driver.mechanism(fields, 42)
    with pytest.raises(ValueError, match="replicated"):
        driver.mechanism([fields[0]] * 4, 83)
    fields[0]["scores"][0] = result(81, False)
    with pytest.raises(ValueError, match="replicated"):
        driver.mechanism(fields, 83)
    fields[0]["scores"][1]["activation"]["bits"] = 15
    with pytest.raises(ValueError, match="eight-bit"):
        driver.mechanism(fields, 83)


def test_only_datapath_width_changes_and_training_cardinality_remains_fixed(driver, tmp_path):
    calls = []

    def simulator(*args, **kwargs):
        calls.append((args, kwargs))
        return ["fixture"]

    samples = list(range(12))
    model = SimpleNamespace(onnx_path="fixture")
    driver.base.analyze(simulator, model, samples, tmp_path, driver.base.configuration())
    driver.analyze(simulator, model, samples, tmp_path)
    ((old_args, old), (new_args, new)) = calls
    assert new_args == old_args
    assert old["datapath_bitwidth_mode"] == "int8"
    assert new == dict(old, datapath_bitwidth_mode="int16")
    with pytest.raises(ValueError, match="calibration"):
        driver.analyze(simulator, model, samples[:-1], tmp_path)
    assert len(calls) == 2


def test_exact_mount_list_and_no_readout_or_old_placement(driver, tmp_path):
    src = driver.parent(tmp_path, tmp_path, tmp_path)
    rows = [{"input": name} for name in driver.base.TRAIN_FILES]
    for folder in (
        src.source,
        src.placement,
        src.inputs,
        src.parity.parent,
        tmp_path / "placement",
    ):
        folder.mkdir()
    for folder in (src.placement, tmp_path / "placement"):
        (folder / "artifacts").mkdir()
        for name in (
            "screen.json",
            "vendor.json",
            "artifacts/001_model_fx_report.json",
            "artifacts/005_model_fx_report.json",
        ):
            (folder / name).touch()
    for name in ("optimized.onnx", "parity.json"):
        (src.source / name).touch()
    for name in (*driver.base.TRAIN_FILES, "inputs.json", "split-audit.json", "readout-00.npy"):
        (src.inputs / name).touch()
    src.parity.touch()
    (tmp_path / "admission.json").touch()
    cmd = driver.command(src, rows)
    assert cmd[cmd.index("--network") + 1] == "none"
    assert cmd[cmd.index("--pull") + 1] == "never"
    assert cmd[cmd.index("--memory") + 1] == "3g"
    assert cmd[cmd.index("--cpus") + 1] == "2"
    assert cmd[-3] == "--calibrate"
    mounts = [cmd[i + 1] for i, item in enumerate(cmd) if item == "-v"]
    assert [m for m in mounts if not m.endswith(":ro")] == [f"{src.output.resolve()}:/evidence"]
    assert [m.split(":/inputs/")[-1] for m in mounts if ".npy:" in m] == [
        name + ":ro" for name in driver.base.TRAIN_FILES
    ]
    assert sum(":/fresh/" in m for m in mounts) == 4
    assert not any("readout-" in m for m in mounts)
    rows[-1]["input"] = "readout-00.npy"
    with pytest.raises(ValueError, match="training mounts"):
        driver.command(src, rows)
    with pytest.raises(ValueError, match="fresh"):
        driver.placement(tmp_path / "placement", driver.base.PLACEMENT)


def test_reported_precision_alone_cannot_admit_unchanged_or_clipped_native_grid(driver):
    def descriptor(bits, radix):
        return {
            "output_datapath_bitwidth": [bits],
            "output_datapath_radix": [[radix] * 32],
            "output_scale": [[1.0] * 32],
            "weight_bitwidth": [8],
            "input_node_name": ["fixed"],
            "cpu_mode": False,
        }

    previous = {
        "fluorescence": {"input_node_name": [], "output_datapath_bitwidth": [8]},
        driver.base.TARGET: descriptor(8, 7),
        "decoder": descriptor(8, 4),
    }
    new = copy.deepcopy(previous)
    peaks = np.full(32, 0.9)
    assert not driver.compare(previous, new, "decoder", peaks)["effective_target_widening"]
    new["decoder"] = descriptor(15, 4)
    assert not driver.compare(previous, new, "decoder", peaks)["effective_target_widening"]
    new["decoder"] = descriptor(15, 11)
    new[driver.base.TARGET] = descriptor(15, 14)
    assert all(driver.compare(previous, new, "decoder", peaks).values())
    new["fluorescence"]["output_datapath_bitwidth"] = [15]
    assert not driver.compare(previous, new, "decoder", peaks)[
        "stable_topology_weights_and_no_narrowing"
    ]
    new["fluorescence"]["output_datapath_bitwidth"] = [8]
    new["decoder"]["weight_bitwidth"] = [16]
    assert not driver.compare(previous, new, "decoder", peaks)[
        "stable_topology_weights_and_no_narrowing"
    ]
    new[driver.base.TARGET] = descriptor(8, 8)
    result = driver.compare(previous, new, "decoder", peaks)
    assert not result["aligned_grid_retained"] and not result["all_peaks_in_range"]
