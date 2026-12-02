import csv
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from radiation_edge_ai import research_workflow as workflow
from radiation_edge_ai.hardware.deployment_catalogue import DNAI, RESEARCH_EXAMPLES, SPOT
from radiation_edge_ai.research_batch import _plan
from radiation_edge_ai.research_desktop import Workspace
from radiation_edge_ai.research_examples import example_path, prepare_example
from radiation_edge_ai.research_manifest import load_acquisitions


def stage_example(root, model, monkeypatch):
    spec = RESEARCH_EXAMPLES[model]
    row = {"item_id": spec["item_id"], "source_id": "source"}
    if model == SPOT:
        row.update(channel="FITC_53BP1", condition="exposed", target_label="5")
    else:
        row.update(sample_id="sample", acquisition_id="field-1", replicate_id="A")
        if model == DNAI:
            row["pixel_size_um"] = "0.26"
    for key, folder in spec["image_folders"].items():
        asset = root / folder / (key + ".tif")
        asset.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (120, 118), color=5).save(asset)
        row[key] = "Z:\\original-computer\\" + asset.name
        row[key + "_sha256"] = workflow.sha256(asset)
    source = root / spec["manifest"]
    source.parent.mkdir(parents=True, exist_ok=True)
    with source.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow({**row, "item_id": "other-field"})
        writer.writerow(row)
    monkeypatch.setitem(spec, "manifest_sha256", workflow.sha256(source))
    return source


@pytest.mark.parametrize("model", list(workflow.MODELS))
def test_named_example_selects_one_row_and_rebases_authenticated_images(tmp_path, monkeypatch, model):
    stage_example(tmp_path, model, monkeypatch)
    path = prepare_example(tmp_path, model)
    assert prepare_example(tmp_path, model) == path
    assert str(tmp_path) not in path.read_text() and "original-computer" not in path.read_text()
    row, = _plan(path) if model == SPOT else load_acquisitions(path, model)
    assert row["item_id"] == RESEARCH_EXAMPLES[model]["item_id"] and row["source_id"] == "source"
    for key, folder in RESEARCH_EXAMPLES[model]["image_folders"].items():
        assert Path(row[key]) == tmp_path / folder / (key + ".tif")
    if model == SPOT:
        assert (row["target_label"], row["channel"], row["condition"]) == (5, "FITC_53BP1", "exposed")
    else:
        assert (row["sample_id"], row["acquisition_id"], row["replicate_id"]) == ("sample", "field-1", "A")
        if model == DNAI:
            assert row["pixel_size_um"] == .26


def test_missing_and_modified_registered_assets_do_not_select_another_input(tmp_path, monkeypatch):
    spec = RESEARCH_EXAMPLES[SPOT]
    with pytest.raises(ValueError, match="manifest is missing"):
        prepare_example(tmp_path, SPOT)
    source = stage_example(tmp_path, SPOT, monkeypatch)
    mask = tmp_path / spec["image_folders"]["mask"] / "mask.tif"
    mask.write_bytes(b"altered mask")
    with pytest.raises(ValueError, match="mask SHA256 differs"):
        prepare_example(tmp_path, SPOT)
    mask.unlink()
    with pytest.raises(ValueError, match="mask file is missing"):
        prepare_example(tmp_path, SPOT)
    source.write_text("changed row")
    with pytest.raises(ValueError, match="manifest SHA256 differs"):
        prepare_example(tmp_path, SPOT)
    assert not example_path(tmp_path, SPOT).exists()


def test_saved_named_source_rechecked_in_normal_dispatch_but_custom_input_accepted(tmp_path, monkeypatch):
    root = tmp_path / "data"
    stage_example(root, SPOT, monkeypatch)
    source = prepare_example(root, SPOT)
    inventory = {"data_root": str(root), "runtimes": dict.fromkeys(workflow.RUNTIMES, sys.executable),
                 "port": None, "timeout_ms": 10000}
    args = tmp_path / "checkout", inventory, SPOT, workflow.RESEARCH, workflow.NPU
    _, job = workflow.make_job(*args, str(source))
    assert job.hardware_requested and job.source_sha256 == workflow.sha256(source)
    source.write_text("item_id,image\nother,input.tif\n")
    with pytest.raises(ValueError, match="copy was changed"):
        workflow.make_job(*args, str(source))
    custom = root / "my-research-input.csv"
    source.rename(custom)
    _, job = workflow.make_job(*args, str(custom))
    assert job.source == str(custom) and job.hardware_requested


def test_spot_manifest_preview_shows_target_and_reports_incompatible_geometry(tmp_path, monkeypatch):
    stage_example(tmp_path, SPOT, monkeypatch)
    app = Mock(current=SPOT)
    app.source.get.return_value = str(prepare_example(tmp_path, SPOT))
    Workspace.preview_input(app)
    assert app.display.call_args.args[0].size == (120, 118)
    assert "target label 5" in app.status.set.call_args.args[0]
    app.error.assert_not_called()
    wrong = tmp_path / "tiny.tif"
    Image.new("L", (64, 64)).save(wrong)
    app.source.get.return_value = str(wrong)
    Workspace.preview_input(app)
    assert "113–128 pixels" in app.error.call_args.args[0]
