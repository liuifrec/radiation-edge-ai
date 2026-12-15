"""Integrity checks for exporting received KL720 DNAi window files."""
from pathlib import Path

import numpy as np
import pytest

from radiation_edge_ai import research_dnai_usb as fields


@pytest.fixture
def files(tmp_path, monkeypatch):
    shape = (1, 3, 4, 4)
    monkeypatch.setitem(fields.INPUT_SHAPES, fields.DNAI, shape)
    source = tmp_path / "output-00000.npy"
    # A non-default header exposes any accidental load / reserialization cycle.
    with source.open("xb") as stream:
        np.lib.format.write_array(stream, np.ones(shape, np.float32), version=(2, 0), allow_pickle=False)
    return source, tmp_path / "00_00_field.npy", fields.sha256_file(source)


def test_single_read_preserves_exact_bytes_and_independent_file(files, monkeypatch):
    source, destination, expected = files
    original_open = Path.open
    reads = []

    def count_open(path, *args, **kwargs):
        if path == source:
            reads.append(path)
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", count_open)
        assert fields._copy_received_logits(source, destination, expected) == expected
    assert reads == [source]
    assert destination.read_bytes() == source.read_bytes()
    destination.write_bytes(b"changed")
    assert fields.sha256_file(source) == expected


def test_altered_transport_is_rejected_before_export(files):
    source, destination, expected = files
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="device output changed"):
        fields._copy_received_logits(source, destination, expected)
    assert not destination.exists()


@pytest.mark.parametrize("values", [
    np.zeros((1, 3, 4, 3), np.float32),
    np.zeros((1, 3, 4, 4), np.float64),
    np.full((1, 3, 4, 4), np.nan, np.float32),
])
def test_invalid_authenticated_logits_are_rejected(files, values):
    source, destination, _ = files
    np.save(source, values, allow_pickle=False)
    with pytest.raises(ValueError, match="finite DNAi FP32"):
        fields._copy_received_logits(source, destination, fields.sha256_file(source))
    assert not destination.exists()


def test_destination_is_verified_after_write(files, monkeypatch):
    source, destination, expected = files
    original_hash = fields.sha256_file

    def corrupt_then_hash(path):
        if path == destination:
            path.write_bytes(b"corrupt")
        return original_hash(path)

    monkeypatch.setattr(fields, "sha256_file", corrupt_then_hash)
    with pytest.raises(ValueError, match="Exported DNAi logits differ"):
        fields._copy_received_logits(source, destination, expected)
