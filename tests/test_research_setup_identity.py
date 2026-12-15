"""Synthetic DNAi setup checks with no model, device, or external image data."""

import hashlib
import sys
from types import ModuleType

import numpy as np
import pytest

from radiation_edge_ai import dna_fiber
from radiation_edge_ai import research_assay_batch as app
from radiation_edge_ai.dna_fiber import prepare_bie_validation_windows_512 as windows


@pytest.fixture(autouse=True)
def clear_setup():
    for cached in (app._cached_rgb_transform, app._cached_field_importance):
        cached.cache_clear()
    yield
    for cached in (app._cached_rgb_transform, app._cached_field_importance):
        cached.cache_clear()


@pytest.fixture
def rgb(monkeypatch):
    # Stand in for deterministic Albumentations construction and per-image calls.
    module = ModuleType("albumentations")
    module.Normalize = lambda mean, std: lambda x: (x / 255.0 - mean) / std
    module.ToTensorV2 = lambda: lambda x: x.transpose(2, 0, 1)
    module.Compose = lambda steps: lambda image: {"image": steps[1](steps[0](image))}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def test_different_rgb_images_and_repeat_run_the_transform_each_time(rgb):
    first = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    second = first[::-1].copy()
    outputs = []
    for pixels in (first, second, first):
        outputs.append(app._rgb_transform()(image=pixels)["image"])
        expected = (pixels / 255.0 - (.485, .456, .406)) / (.229, .224, .225)
        np.testing.assert_array_equal(outputs[-1], expected.transpose(2, 0, 1))
    assert not np.array_equal(outputs[0], outputs[1])
    assert not np.shares_memory(outputs[0], outputs[2])
    np.testing.assert_array_equal(outputs[0], outputs[2])
    assert app.dnai_setup_counts()["rgb_transform"] == {"hits": 2, "misses": 1}


def test_normalization_implementation_and_model_changes_force_new_setup(rgb, monkeypatch):
    pixels = np.zeros((4, 4, 3), dtype=np.uint8)
    original = app._rgb_transform()
    monkeypatch.setattr(app, "_RGB_MEAN", (0., 0., 0.))
    changed = app._rgb_transform()
    assert changed is not original
    assert np.any(original(image=pixels)["image"])
    assert not np.any(changed(image=pixels)["image"])
    rgb.Normalize = lambda mean, std: lambda x: x + 1
    replaced = app._rgb_transform()
    assert replaced is not changed
    np.testing.assert_array_equal(replaced(image=pixels)["image"], 1)
    monkeypatch.setitem(app.REFERENCES[app.DNAI]["artifacts"], "nef", ("other", "changed"))
    assert app._rgb_transform() is not replaced
    assert app.dnai_setup_counts()["rgb_transform"] == {"hits": 0, "misses": 4}


@pytest.mark.parametrize(("setting", "value"), [("CLARITY", .5), ("STRIDE", 128)])
def test_unqualified_geometry_or_preprocessing_rejected_before_reuse(
    rgb, monkeypatch, setting, value
):
    app._rgb_transform()
    monkeypatch.setattr(windows, setting, value)
    with pytest.raises(ValueError):
        app._rgb_transform()
    assert app.dnai_setup_counts()["rgb_transform"] == {"hits": 0, "misses": 1}


def test_weights_are_read_only_and_rechecked_after_setting_changes(monkeypatch):
    class Tensor(np.ndarray):
        def square(self):
            return np.square(self)

        def clamp_min_(self, floor):
            return np.maximum(self, floor)

        def numpy(self):
            return np.asarray(self)

    torch = ModuleType("torch")
    torch.float32 = np.float32
    torch.arange = lambda size, dtype, device: np.arange(size, dtype=dtype).view(Tensor)
    torch.exp = np.exp
    monkeypatch.setitem(sys.modules, "torch", torch)
    reference = ModuleType(dna_fiber.__name__ + ".evaluate_bie_biological_fidelity_512")
    reference.TILE = 512
    reference.SIGMA_SCALE = .125
    monkeypatch.setitem(sys.modules, reference.__name__, reference)

    axis = np.arange(512, dtype=np.float32) - 255.5
    gaussian = np.exp(np.square(axis) / (-2 * 64.0 ** 2))
    expected = np.maximum(np.outer(gaussian, gaussian), 1e-3)
    monkeypatch.setattr(app, "_GAUSSIAN_SHA256", hashlib.sha256(expected).hexdigest())
    weights = app._field_importance()
    np.testing.assert_array_equal(weights, expected)
    assert not weights.flags.writeable and app._field_importance() is weights

    reference.SIGMA_SCALE = .25
    with pytest.raises(ValueError):
        app._field_importance()
    reference.SIGMA_SCALE = .125
    monkeypatch.setattr(app, "_GAUSSIAN_SHA256", "changed")
    assert app._field_importance() is None
    assert app.dnai_setup_counts()["field_importance"] == {"hits": 1, "misses": 2}
