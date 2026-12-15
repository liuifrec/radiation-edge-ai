"""Exercise the registered DNAi adapter without requiring the private model graph."""
import hashlib
import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from radiation_edge_ai import research_assay_batch as app


def test_fast_path_requires_unchanged_wrappers_and_libraries(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    originals = {}
    for name in app._DNAI_WRAPPERS:
        (tmp_path / name).write_bytes(name.encode())
        originals[name] = hashlib.sha256(name.encode()).hexdigest()
    versions = {"monai": "1.5.2", "albumentations": "2.0.8"}
    monkeypatch.setattr(app, "_dnai_root", lambda: tmp_path)
    monkeypatch.setattr(app, "_DNAI_WRAPPERS", originals)
    monkeypatch.setattr(app, "version", versions.__getitem__)
    assert app._fixed_dnai()
    for name in originals:
        (tmp_path / name).write_bytes(b"changed")
        assert not app._fixed_dnai()
        (tmp_path / name).write_bytes(name.encode())
    for package, version in versions.items():
        versions[package] = "other"
        assert not app._fixed_dnai()
        versions[package] = version


def test_map_mismatch_calls_original_stitch_and_decoder(monkeypatch):
    from radiation_edge_ai import dna_fiber

    events = []
    reference = SimpleNamespace(
        stitch_probabilities=lambda *args: events.append(args) or "original",
        stitch_with_importance=lambda *_: pytest.fail("used unmatched map"),
    )
    name = dna_fiber.__name__ + ".evaluate_bie_biological_fidelity_512"
    monkeypatch.setitem(sys.modules, name, reference)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(from_numpy=lambda a: a))
    monkeypatch.setitem(sys.modules, "dnafiber.inference",
                        SimpleNamespace(probas_to_segmentation=lambda p: p + "-labels"))
    monkeypatch.setattr(app, "_fixed_dnai", lambda: True)
    monkeypatch.setattr(app, "_field_importance", lambda: None)
    assert app._field_maps(["window"], "folder") == ("original", "original-labels", "upstream")
    assert events == [(["window"], "folder", "floating")]


@pytest.mark.skipif(importlib.util.find_spec("dnafiber") is None, reason="requires the DNAi runtime")
def test_registered_field_operations_are_byte_exact(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_ALBUMENTATIONS_UPDATE", "1")
    if not app._fixed_dnai():
        pytest.skip("upstream wrappers or libraries differ from registered adapter")

    import torch
    from monai.data.utils import compute_importance_map

    expected = compute_importance_map((512, 512), mode="gaussian", sigma_scale=.125,
                                      device="cpu", dtype=torch.float32).numpy()
    weights = app._field_importance()
    if hashlib.sha256(expected).hexdigest() != app._GAUSSIAN_SHA256:
        assert weights is None
    else:
        assert weights is not None and not weights.flags.writeable
        assert weights.tobytes() == expected.tobytes()

    rng = np.random.default_rng(44)
    path = tmp_path / "synthetic.png"
    Image.fromarray(rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)).save(path)
    records = []
    for index, (y, x) in enumerate((y, x) for y in (0, 256, 512) for x in (0, 256, 512)):
        records.append({"window_index": index, "image_index": 0, "sample_id": "field", "y": y, "x": x})
        values = rng.standard_normal((1, 3, 512, 512), dtype=np.float32)
        if index == 0:
            values.fill(0)  # Exercise equal class scores and the outer border.
        np.save(tmp_path / f"00_{index:02d}_field.npy", values, allow_pickle=False)

    tensor = app._field_tensor(path)
    probs, labels, decoder = app._field_maps(records, tmp_path)
    assert decoder == ("fixed_512_v1" if weights is not None else "upstream")
    monkeypatch.setattr(app, "_fixed_dnai", lambda: False)
    assert tensor.tobytes() == app._field_tensor(path).tobytes()
    reference_probs, reference_labels, decoder = app._field_maps(records, tmp_path)
    assert decoder == "upstream"
    assert probs.tobytes() == reference_probs.tobytes()
    assert labels.tobytes() == reference_labels.tobytes()
