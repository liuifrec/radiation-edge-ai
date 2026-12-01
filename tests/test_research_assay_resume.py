import csv
import json
import sys
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from PIL import Image

from radiation_edge_ai import research_assay_batch as app


@pytest.fixture
def interrupted(tmp_path, monkeypatch, request):
    model = getattr(request, "param", app.NASA)
    source = tmp_path / "images"
    source.mkdir()
    metadata = {"sample_id": "well", "source_id": "plate", "pixel_size_um": 0.26}
    (source / "acquisition.json").write_text(json.dumps(metadata))
    if model == app.DNAI:
        for cell in ("first", "second"):
            Image.new("RGB", (3, 2)).save(source / (cell + ".png"))

        def field(row, runtime, folder):
            runtime.infer(np.ones(1))
            return {"valid_fibers": 1, "files": {}}

        monkeypatch.setattr(app, "field", field)
        monkeypatch.setattr(app, "processing_identity", lambda model: {"dnafiber": "fixture"})
    else:
        for channel in ("fitc", "dapi"):
            (source / channel).mkdir()
            for cell in ("first", "second"):
                np.save(source / channel / (cell + ".npy"), np.arange(6, dtype=np.uint16).reshape(2, 3))
    args = SimpleNamespace(model=model, input=source, out=tmp_path / "result",
                           data_root=tmp_path, resume=False, cancel_file=tmp_path / "stop")

    class Runtime:
        identity: ClassVar[dict] = {"onnxruntime": "synthetic-a", "graph_sha256": app.GRAPHS[args.model][1]}
        calls = 0

        def __init__(self, model, root):
            pass

        def infer(self, tensor):
            Runtime.calls += 1
            args.cancel_file.touch()
            return np.array([tensor.sum()], dtype=np.float32)

    monkeypatch.setattr(app, "CPU", Runtime)
    result = app.run(args)
    assert (result["status"], result["completed"], Runtime.calls) == ("cancelled", 1, 1)
    args.resume = True
    args.cancel_file.unlink()
    return args, Runtime


@pytest.mark.parametrize("interrupted", [app.NASA, app.RESNET16, app.DNAI], indirect=True)
def test_runtime_drift_is_rejected_before_inference(interrupted):
    args, runtime = interrupted
    first = args.out / "case-00000"
    saved = {f.name: f.read_bytes() for f in first.iterdir()}
    original_item = json.loads((args.out / "receipt.json").read_bytes())["items"][0]
    original = runtime.identity
    runtime.identity = dict(original, onnxruntime="synthetic-b")
    with pytest.raises(ValueError, match="Runtime"):
        app.run(args)
    assert runtime.calls == 1
    assert not (args.out / "case-00001").exists()

    runtime.identity = original
    result = app.run(args)
    assert result["status"] == "complete" and result["items"][0] == original_item
    assert {f.name: f.read_bytes() for f in first.iterdir()} == saved
    metric = "valid_fibers" if args.model == app.DNAI else "latent_burden"
    with (args.out / "measurements.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["item_id"] for row in rows] == ["first", "second"]
    assert [float(row[metric]) for row in rows] == [original_item[metric]] * 2
    assert runtime.calls == 2


def test_recover_case_renamed_before_receipt_completion(interrupted):
    args, runtime = interrupted
    path = args.out / "receipt.json"
    receipt = json.loads(path.read_bytes())
    receipt.update(status="running", completed=0, items=[], outputs={})
    app._json(path, receipt)
    assert app.run(args)["completed"] == 2
    assert runtime.calls == 2


def test_processing_drift_is_rejected_before_inference(interrupted, monkeypatch):
    args, runtime = interrupted
    original = app.version
    monkeypatch.setattr(app, "version", lambda name: "new" if name == "numpy" else original(name))
    with pytest.raises(ValueError, match="processing"):
        app.run(args)
    assert runtime.calls == 1


@pytest.mark.parametrize("change", ["source", "model", "case", "measurement"])
def test_existing_integrity_checks(interrupted, monkeypatch, change):
    args, runtime = interrupted
    if change == "source":
        np.save(args.input / "fitc" / "second.npy", np.ones((2, 2)))
    elif change == "model":
        monkeypatch.setitem(app.GRAPHS, args.model, ("other.onnx", "altered"))
    elif change == "case":
        (args.out / "case-00000" / "burden.npy").write_bytes(b"altered")
    else:
        assert app.run(args)["status"] == "complete"
        (args.out / "measurements.csv").write_bytes(b"altered")
    calls = runtime.calls
    with pytest.raises(ValueError, match="changed"):
        app.run(args)
    assert runtime.calls == calls


@pytest.mark.parametrize("artifact,key", [("plan.json", "processing"), ("receipt.json", "runtime")])
def test_missing_provenance_preserves_interrupted_run(interrupted, artifact, key):
    args, runtime = interrupted
    path = args.out / artifact
    data = json.loads(path.read_bytes())
    del data[key]
    app._json(path, data)
    before = {p: p.read_bytes() for p in args.out.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="provenance"):
        app.run(args)
    assert runtime.calls == 1
    assert {p: p.read_bytes() for p in before} == before


def test_dnai_processing_identity_covers_editable_numerical_sources(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "postprocess").mkdir()
    for name in ("inference.py", "data/utils.py", "data/preprocess.py", "data/readers.py",
                 "postprocess/core.py"):
        (tmp_path / name).write_text("original")
    monkeypatch.setattr(app, "find_spec", lambda name: SimpleNamespace(origin=tmp_path / "__init__.py"))
    monkeypatch.setattr(app, "version", lambda name: "fixture")
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(__version__="fixture"))
    identity = app.processing_identity(app.DNAI)
    assert "dna_fiber/evaluate_bie_biological_fidelity_512.py" in identity["sources_sha256"]
    assert "dna_fiber/prepare_bie_validation_windows_512.py" in identity["sources_sha256"]
    (tmp_path / "README.md").write_text("unrelated update")
    assert app.processing_identity(app.DNAI) == identity
    (tmp_path / "postprocess/core.py").write_text("changed")
    assert app.processing_identity(app.DNAI) != identity
