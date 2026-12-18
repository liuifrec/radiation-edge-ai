"""Offline intake contracts. Synthetic arrays use the same plane reader without TIFF extras."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from radiation_edge_ai.acquisition_intake import load_schedule, stage, verify
from radiation_edge_ai.hardware.deployment_catalogue import NASA
from radiation_edge_ai.research_batch import _plan
from radiation_edge_ai.research_manifest import load_acquisitions


SCHEDULE = Path(__file__).resolve().parents[1] / "docs/public_demos/ground_mission_v1.json"


def test_protocol_is_pinned_and_includes_intentional_miss(tmp_path):
    visits = load_schedule(SCHEDULE)
    assert [v["simulated_arrival_min"] for v in visits] == list(range(0, 360, 30))
    assert [i for i, v in enumerate(visits, 1) if not v["delivered"]] == [4]
    with pytest.raises(ValueError):
        stage(visits[3], tmp_path, tmp_path / "miss")
    other = tmp_path / "unregistered.json"
    other.write_bytes(SCHEDULE.read_bytes().replace(b"\n", b"\r\n"))
    assert load_schedule(other) == visits
    other.write_bytes(SCHEDULE.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="unchanged"):
        load_schedule(other)


def _write(inputs, visit, key, array):
    path = inputs / key / "plane.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)
    visit["inputs"][key].update(filename=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.fixture
def delivery(tmp_path):
    inputs, folder = tmp_path / "inbox", tmp_path / "queue" / "item"
    visit = load_schedule(SCHEDULE)[0]
    image = np.arange(113 * 124, dtype=np.uint16).reshape(113, 124)
    _write(inputs, visit, "fitc", image)
    _write(inputs, visit, "dapi", image[::-1])
    _write(inputs, visit, "mask", np.full_like(image, visit["target_label"]))
    return visit, inputs, folder


def test_ready_manifests_reopen_and_retry_without_replacing_evidence(delivery):
    visit, inputs, folder = delivery
    record = stage(visit, inputs, folder)
    before = {p: p.stat().st_mtime_ns for p in folder.iterdir()}
    assert stage(visit, inputs, folder) == record
    assert set(record["sha256"]) == {p.name for p in before}
    inputs.rename(inputs.with_name("offline"))
    verify(visit, folder, json.loads(json.dumps(record)))
    a, = load_acquisitions(record["manifests"]["r1"], NASA)
    b, = _plan(Path(record["manifests"]["spotiflow"]))
    assert a["item_id"] == b["item_id"] == visit["id"]
    assert a["source_id"] == b["source_id"] == visit["source"]
    assert a["sample_id"] == b["condition"] == visit["well"]
    assert a["timepoint_hr"] == visit["post_exposure_h"] and a["dose_gy"] == visit["dose_gy"]
    assert a["fitc_sha256"] == b["image_sha256"] == visit["inputs"]["fitc"]["sha256"]
    assert b["target_label"] == visit["target_label"]
    assert before == {p: p.stat().st_mtime_ns for p in folder.iterdir()}


@pytest.mark.parametrize("fault", ["partial", "hash", "small", "shape", "label", "bool", "flat", "text", "escape"])
def test_invalid_delivery_is_never_published(delivery, fault):
    visit, inputs, folder = delivery
    if fault == "partial":
        (inputs / "dapi/plane.npy").unlink()
    elif fault == "hash":
        (inputs / "mask/plane.npy").write_bytes(b"partial")
    elif fault in ("small", "shape"):
        width = 112 if fault == "small" else 113
        _write(inputs, visit, "dapi", np.arange(113 * width).reshape(113, width))
    elif fault == "label":
        visit["target_label"] += 1
    elif fault == "bool":
        visit["target_label"] = True
    elif fault == "text":
        _write(inputs, visit, "fitc", np.full((113, 124), "A"))
    elif fault == "flat":
        _write(inputs, visit, "fitc", np.zeros((113, 124)))
    else:
        visit["inputs"]["fitc"]["filename"] = "../fitc/plane.npy"
    with pytest.raises((ValueError, OSError)):
        stage(visit, inputs, folder)
    assert not folder.exists()
    assert not list(folder.parent.glob(".intake-*"))


@pytest.mark.parametrize("fault", ["metadata", "changed_delivery", "csv", "mask", "record"])
def test_recheck_cannot_adopt_conflicting_evidence(delivery, fault):
    visit, inputs, folder = delivery
    record = stage(visit, inputs, folder)
    if fault == "metadata":
        visit["simulated_arrival_min"] = 5
    elif fault == "changed_delivery":
        _write(inputs, visit, "fitc", np.arange(113 * 124).reshape(113, 124))
    elif fault == "record":
        record["manifests"]["r1"] = str(inputs / "r1.csv")
    else:
        path = folder / ("spotiflow.csv" if fault == "csv" else "mask.npy")
        path.write_bytes(b"changed")
        record["sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    before = {p: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises((OSError, ValueError)):
        verify(visit, folder, record)
    if fault != "record":
        with pytest.raises((OSError, ValueError)):
            stage(visit, inputs, folder)
    assert before == {p: p.read_bytes() for p in folder.iterdir()}
