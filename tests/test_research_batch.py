"""Exercise import, case preservation and batch lifecycle without requiring a vendor model."""
import csv
import json
import runpy
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from radiation_edge_ai import research_batch as batch


def save(path, array):
    np.save(path, array)
    return path


def options(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for key in ("a", "b"):
        save(inputs / (key+".npy"), np.zeros((128, 128), dtype="uint16"))
    return SimpleNamespace(input=inputs, out=tmp_path/"job", data_root=tmp_path, model=batch.MODEL,
                           backend="onnx", resume=False, cancel_file=tmp_path/"cancel")


class Fake:
    threshold = .5

    def __init__(self, *args):
        self.identity = {"artifact": "fake"}

    def predict(self, tensor):
        return np.zeros((1, 4, 128, 128), np.float32)


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(batch.spotiflow, "prepare_input", lambda im: im[None, None].astype(np.float32))
    monkeypatch.setattr(batch.spotiflow, "decode_heads", lambda *args: {
        "points": np.array([[10, 12]], dtype=float), "confidence": np.array([0.75])})
    return Fake


def test_one_load_and_overlay(tmp_path, fake):
    opts = options(tmp_path)
    events = []
    result = batch.run(opts, events.append, fake)
    assert [x["item_id"] for x in events] == ["a", "b"]
    assert result["status"] == "complete" and result["attempts"][0]["model_loads"] == 1
    assert result["items"][0]["target_count"] is None
    assert (opts.out / result["items"][1]["overlay"]).read_bytes().startswith(b"\x89PNG")
    with (opts.out / "points.csv").open() as f:
        assert [r["item_id"] for r in csv.DictReader(f)] == ["a", "b"]
    with pytest.raises(FileExistsError):
        batch.run(opts, factory=fake)


def test_cancel_resume_and_authenticate(tmp_path, fake):
    opts = options(tmp_path)
    run = batch.run(opts, lambda event: opts.cancel_file.touch(), fake)
    assert run["status"] == "cancelled" and run["completed"] == 1
    first = run["items"][0]["case_sha256"]
    opts.resume = True
    opts.cancel_file = tmp_path / "fresh_signal"
    completed = batch.run(opts, factory=fake)
    assert completed["completed"] == 2 and completed["items"][0]["case_sha256"] == first
    (opts.out / completed["items"][0]["points"]).write_text("damaged")
    with pytest.raises(ValueError, match="output hash"):
        batch.run(opts, factory=fake)


def test_failed_job_and_input_drift(tmp_path, fake):
    opts = options(tmp_path)
    save(opts.input/"b.npy", np.zeros((1, 128, 128), dtype="uint16"))
    with pytest.raises(ValueError, match="2D"):
        batch.run(opts, factory=fake)
    result = json.loads((opts.out / "receipt.json").read_bytes())
    assert result["status"] == "failed" and result["completed"] == 1 and result["failed_item"] == "b"
    opts.resume = True
    save(opts.input/"b.npy", np.zeros((128, 128), dtype="uint16"))
    with pytest.raises(ValueError, match="membership"):
        batch.run(opts, factory=fake)


def test_manifest_mask_isolates_target(tmp_path, fake):
    opts = options(tmp_path)
    mask = np.zeros((128, 128), dtype="uint8")
    mask[10, 12] = 9
    save(tmp_path/"labels.npy", mask)
    opts.input = tmp_path/"cases.csv"
    opts.input.write_text("item_id,image,mask,target_label,channel\n../literal-id,inputs/a.npy,labels.npy,9,FITC_53BP1\n")
    case = batch.run(opts, factory=fake)["items"][0]
    assert case["crop_count"] == case["target_count"] == 1
    assert Path(case["overlay"]).parts[1] == "00000"


def test_new_input_respects_registered_single_crop_boundary(tmp_path):
    opts = options(tmp_path)
    opts.input = save(tmp_path/"large.npy", np.zeros((129, 128), dtype=np.uint16))
    with pytest.raises(ValueError, match="128 x 128"):
        batch.run(opts, factory=Fake)
    state = json.loads((opts.out/"receipt.json").read_bytes())
    assert state["status"] == "failed" and state["completed"] == 0


def test_public_locators_bind_only_the_two_examined_training_sources():
    demo = Path(__file__).resolve().parents[1] / "scripts/research_batch_nasa_demo.py"
    locators = runpy.run_path(str(demo))["locators"]()
    assert Counter(row["source_id"] for row in locators) == {"C57BLM1": 44, "BALBCM2": 3}
    assert len({row["item_id"] for row in locators}) == 47
    assert all(len(row["image_sha256"]) == len(row["mask_sha256"]) == 64 for row in locators)


@pytest.mark.parametrize("body,pattern", [
    ("a,inputs/a.npy,RGB,,", "channel"),
    ("a,inputs/a.npy,grayscale,labels.npy,", "both mask"),
    ("a,inputs/a.npy,grayscale,,\na,inputs/b.npy,grayscale,,", "unique ID"),
])
def test_reject_invalid_metadata(tmp_path, body, pattern):
    opts = options(tmp_path)
    source = tmp_path / "cases.csv"
    source.write_text("item_id,image,channel,mask,target_label\n" + body)
    with pytest.raises(ValueError, match=pattern):
        batch._plan(source)
    assert not opts.out.exists()
