"""Synthetic v5 training-screen checks. No vendor SDK, real fields, or subprocesses."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import stardist_aligned_training as job

    monkeypatch.setattr(job.subprocess, "run", lambda *a, **k: pytest.fail("Unexpected launch"))
    return job


@pytest.fixture
def receipts(screen, tmp_path):
    import stardist_aligned as v5

    plan = v5.protocol()
    model = tmp_path / "generation"
    args = SimpleNamespace(
        source=tmp_path,
        generation=model,
        descriptor=tmp_path / "descriptor.json",
        authorize_training=True,
        output=tmp_path / "out",
    )
    files = {
        "graph": tmp_path / "optimized.onnx",
        "training": tmp_path / "parity.json",
        "bie": model / screen.BIE,
        "config": model / "config.json",
        "precision_report": model / "kneron_flow/model_fx_report.json",
        "radix": model / "metadata/radix.json",
        "shape": model / "metadata/SnrShapeInfo.json",
    }
    for name, path in files.items():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(name)
    hashes = {name + "_sha256": screen.sha(path) for name, path in files.items()}
    worker, launch = model / "worker.json", model / "work/launch.json"
    screen.write(
        worker,
        {
            "candidate": plan["id"],
            "model_id": plan["model_id"],
            "model_version": plan["version"],
            "image": plan["image"],
            "physical_execution": False,
            "inference": False,
            "status": "bie_generated",
            **hashes,
        },
    )
    launch.parent.mkdir()
    screen.write(
        launch,
        {
            "physical_execution": False,
            "returncode": 0,
            "worker_sha256": screen.sha(worker),
        },
    )
    screen.write(
        args.descriptor,
        {
            "candidate": plan["id"],
            "phase": "descriptor",
            "passed": True,
            "provenance": hashes,
            "checks": dict.fromkeys(screen.CHECKS, True),
            "physical_execution": False,
            "bie_inference": False,
            "worker_sha256": screen.sha(worker),
            "launch_sha256": screen.sha(launch),
        },
    )
    args.descriptor_sha256 = screen.sha(args.descriptor)
    return args, plan


def test_failed_partial_and_mispinned_descriptors_stop_before_staging(screen, receipts):
    import json

    args, _ = receipts
    original = screen.read(args.descriptor)
    for changes in (
        {"passed": False},
        {"candidate": "v4"},
        {"phase": "placement"},
        {"checks": {k: True for k in screen.CHECKS if k != "shared_grid_exact"}},
        {"checks": {**original["checks"], "only_local_changes": False}},
        {"checks": {**original["checks"], "unexpected": 1}},
    ):
        args.descriptor.write_text(json.dumps({**original, **changes}))
        args.descriptor_sha256 = screen.sha(args.descriptor)
        with pytest.raises(ValueError, match="failing descriptor"):
            screen.launch(args)
    args.descriptor_sha256 = "wrong"
    with pytest.raises(ValueError, match="digest"):
        screen.launch(args)
    args.authorize_training = False
    with pytest.raises(ValueError, match="authorization"):
        screen.launch(args)
    assert not args.output.exists()


@pytest.mark.parametrize(
    "leaf",
    [
        "work/launch.json",
        "worker.json",
        "stardist_aligned.bie",
        "metadata/radix.json",
        "config.json",
        "kneron_flow/model_fx_report.json",
        "metadata/SnrShapeInfo.json",
    ],
)
def test_changed_generation_artifact_rejected(screen, receipts, leaf):
    args, plan = receipts
    assert screen.descriptor(args, plan)["model_id"] == 32807
    (args.generation / leaf).write_text("changed")
    with pytest.raises(ValueError, match="Changed"):
        screen.descriptor(args, plan)


def test_worker_python37_and_only_calibration_tensors_mounted(screen, tmp_path):
    for module in (screen, screen.bie):
        ast.parse(Path(module.__file__).read_text(encoding="utf8"), feature_version=7)
    output = tmp_path / "run"
    output.mkdir()
    (output / "training-inputs.json").touch()
    model = tmp_path / screen.BIE
    model.touch()
    rows = [{"input": f"train-{i:02d}.npy"} for i in range(12)]
    for row in rows:
        (tmp_path / row["input"]).touch()
    (tmp_path / "extra.npy").touch()
    with pytest.raises(ValueError, match="mount list"):
        screen.command(model, tmp_path, output, rows + [{"input": "extra.npy"}])
    cmd = screen.command(model, tmp_path, output, rows)
    assert cmd[:13] == [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--network",
        "none",
        "--cpus",
        "2",
        "--memory",
        "3g",
        "--memory-swap",
        "3g",
    ]
    assert cmd[cmd.index(screen.bie.IMAGE) + 1 :][:3] == ["-k", "10", "1800"]
    volumes = [cmd[i + 1] for i, v in enumerate(cmd) if v == "-v"]
    assert [v for v in volumes if not v.endswith(":ro")] == [f"{output / 'raw'}:/evidence"]
    assert len(volumes) == 17 and all("extra.npy" not in v for v in volumes)
    assert [v for v in volumes if ".npy" in v] == [
        f"{tmp_path / r['input']}:/inputs/{r['input']}:ro" for r in rows
    ]


def test_heads_validated_by_channels_no_wrong_layout_or_nan(screen):
    p = np.zeros((1, 160, 160), np.float32)
    d = np.zeros((1, 32, 160, 160), np.float32)
    result = dict(screen.normalize([d, p]))
    assert result["probability"].shape == (1, 1, 160, 160) and result["distance"] is d
    for invalid in ([p, p], [p, d.transpose(0, 2, 3, 1)], [p.astype(float), d], [p + np.nan, d]):
        with pytest.raises(ValueError, match="BIE"):
            list(screen.normalize(invalid))


def test_each_field_and_both_pooled_limits_required(screen):
    limits = screen.bie.policy()["quantized"]
    fields = [
        {"id": i, "checks": {"raw": True}, "nuclei": {"predicted": 10, "reference": 10, "tp": 10}}
        for i in range(12)
    ]
    assert screen.aggregate(fields, limits)["training_screen_passed"]
    fields[0]["checks"]["raw"] = False
    assert not screen.aggregate(fields, limits)["training_screen_passed"]
    fields[0]["checks"]["raw"] = True
    fields[0]["nuclei"]["predicted"] += 3
    assert screen.aggregate(fields, limits)["checks"] == {
        "all_fields": True,
        "count": False,
        "instances": True,
    }
    fields[0]["nuclei"].update(predicted=10, tp=7)
    assert screen.aggregate(fields, limits)["checks"] == {
        "all_fields": True,
        "count": True,
        "instances": False,
    }
    fields[0]["id"] = 1
    with pytest.raises(ValueError, match="Incomplete"):
        screen.aggregate(fields, limits)


def test_training_outputs_preserve_pairing_and_reject_modified_heads(screen, tmp_path, monkeypatch):
    import stardist_shared_step as shared

    def compare(actual, reference, thresholds, limits):
        assert [h.item() for h in actual] == [reference, reference + 1]
        assert thresholds == {"prob": 0.5}
        return {"checks": {"values": True}, "nuclei": {"tp": 1, "predicted": 1, "reference": 1}}

    monkeypatch.setattr(shared, "measure", compare)
    rows = [{"id": i} for i in range(12)]
    for i, row in enumerate(rows):
        hashes = {}
        for j, (name, _) in enumerate(screen.HEADS):
            path = tmp_path / f"{i:02d}-{name}.npy"
            np.save(path, np.float32(i + j))
            hashes[name] = screen.sha(path)
        screen.write(tmp_path / f"{i:02d}.json", {"input": row, "heads": hashes, "manifest": "abc"})
    inputs = (rows, list(range(12)), {"prob": 0.5}, screen.bie.policy()["quantized"])
    report = screen.evaluate(tmp_path, "abc", *inputs)
    assert report["training_screen_passed"] and report["pooled"]["f1"] == 1
    with pytest.raises(ValueError, match="Wrong BIE field"):
        screen.evaluate(tmp_path, "wrong", *inputs)
    (tmp_path / "11-distance.npy").write_bytes(b"altered")
    with pytest.raises(ValueError, match="Changed BIE head"):
        screen.evaluate(tmp_path, "abc", *inputs)
