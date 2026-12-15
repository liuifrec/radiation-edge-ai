"""Synthetic panel identity and cross-run checks. No device or archived data needed."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def panel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import kl720_incoming_panel

    return kl720_incoming_panel


def test_reencoding_is_not_another_input(panel, tmp_path):
    image = pytest.importorskip("PIL.Image")
    a, b = tmp_path / "one.png", tmp_path / "two.png"
    pixels = np.arange(48 * 48, dtype=np.uint8).reshape(48, 48)
    image.fromarray(pixels).save(a, compress_level=0)
    image.fromarray(pixels).save(b, compress_level=9)
    assert panel.sha(a) != panel.sha(b)
    first, second = panel.decoded(a)[0], panel.decoded(b)[0]
    assert first == second and first["shape"] == [48, 48]
    members = [{"item_id": str(i), "decoded": {"image": {"sha256": str(i)}}} for i in range(7)]
    panel.distinct(members)
    members[1]["decoded"]["image"] = first
    members[2]["decoded"]["image"] = second
    with pytest.raises(ValueError, match="distinct decoded"):
        panel.distinct(members)


def test_changed_manifest_or_singleton_csv_is_rejected(panel, tmp_path, monkeypatch):
    path = tmp_path / "dnai-01.csv"
    path.write_bytes(panel.csv_bytes([{"item_id": "a", "source_id": "train/V0"}]))
    pinned = {"schema": "fixture", "files": {path.name: panel.sha(path)}}
    monkeypatch.setattr(panel, "build", lambda _: (pinned, {}))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(pinned))
    assert panel.verify(tmp_path, tmp_path) == pinned
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="Manifest"):
        panel.verify(tmp_path, tmp_path)
    manifest.write_text(json.dumps(pinned))
    path.write_bytes(b"another input")
    with pytest.raises(ValueError, match="CSV"):
        panel.verify(tmp_path, tmp_path)
    with pytest.raises(FileExistsError):
        panel.prepare(tmp_path, tmp_path)


@pytest.mark.parametrize("route", ["DNAI", "SPOT"])
def test_verify_scientific_outputs_and_packets_across_runs(panel, tmp_path, route):
    model = getattr(panel, route)
    dna = model == panel.DNAI
    item = {"item_id": "fixture", "image_sha256": "a" * 64, "mask_sha256": "b" * 64}
    case = {
        "item_id": "fixture",
        "valid_fibers": 2,
        "windows": 9,
        "crop_count": 4,
        "target_count": 3,
        "tensor_bytes_sha256": "e" * 64,
    }
    required = panel.endpoint(model)[0]
    if dna:
        required.add("probabilities.npy")
    for name in required:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(name.encode())
    if dna:
        rows = []
        for i in range(9):
            logits = f"logits/00_{i:02d}_field.npy"
            rows.append(
                {
                    "index": i,
                    "x": 256 * (i % 3),
                    "y": 256 * (i // 3),
                    "tensor_bytes_sha256": hashlib.sha256(str(i).encode()).hexdigest(),
                    "logits_file": logits,
                    "logits_sha256": panel.sha(tmp_path / logits),
                }
            )
        (tmp_path / "windows.json").write_text(json.dumps(rows))
    packets = ["c" * 64] * (9 if dna else 1)
    expected = panel.witness(model, item, case, tmp_path, packed_sha256=packets)
    assert set(expected["files"]) == required

    def verify():
        return panel.verify_case(
            model, "kl720", item, case, tmp_path, expected, packed_sha256=packets
        )

    assert verify() == expected
    packets[-1] = "d" * 64
    with pytest.raises(ValueError, match="packed input"):
        verify()
    packets[-1] = "c" * 64
    for name in sorted(required):
        path = tmp_path / name
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="Scientific result"):
            verify()
        path.write_bytes(name.encode())
    if dna:
        (tmp_path / "windows.json").write_text(json.dumps(rows[::-1]))
        with pytest.raises(ValueError, match="window order"):
            verify()
