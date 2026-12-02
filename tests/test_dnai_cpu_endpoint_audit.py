"""Cross-check the public DNAi tables without the scientific model, images or hardware."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import pytest

TABLES = Path(__file__).resolve().parents[1] / "docs/evidence/dnai_cpu_pilot_20261202"


def rows(name):
    with (TABLES / (name + ".csv")).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_pilot_membership_and_recorded_core_seconds():
    pilot = rows("pilot_arms")
    assert [(r["setting"], r["block"]) for r in pilot] == [
        ("original", "1"), ("restricted", "1"), ("restricted", "2"), ("original", "2")
    ]
    assert [int(r["numerically_exact_windows"]) for r in pilot] == [9, 0, 0, 9]
    assert {r["windows"] for r in pilot} == {"9"}
    manifest = json.loads((TABLES / "audit.json").read_bytes())
    for metric in ("wall_s", "process_cpu_s"):
        by_block = {(r["block"], r["setting"]): float(r[metric]) for r in pilot}
        ratios = [by_block[i, "restricted"] / by_block[i, "original"] for i in ("1", "2")]
        assert median(ratios) == manifest["historical_paired_median_ratios"][metric]
    assert manifest["historical_admission"] is False


def test_public_evidence_and_window_identities():
    manifest = json.loads((TABLES / "audit.json").read_bytes())
    for table in ("windows.csv", "fields.csv", "instances.csv", "pilot_arms.csv"):
        assert hashlib.sha256((TABLES / table).read_bytes()).hexdigest() == manifest["products"][table]
    diagnostic = (TABLES / "diagnostic.json").read_bytes()
    assert hashlib.sha256(diagnostic).hexdigest() == manifest["diagnostic_sha256"]
    evidence = json.loads(diagnostic)
    assert evidence["pilot_sha256"] == manifest["pilot_sha256"]
    windows = rows("windows")
    assert len(windows) == 18 and {w["field"] for w in windows} == {manifest["field"]}
    for candidate in ("kl720_archived", "restricted_cpu_recreated"):
        arm = [w for w in windows if w["candidate"] == candidate]
        assert [(int(w["y_px"]), int(w["x_px"])) for w in arm] == [
            (y, x) for y in (0, 256, 512) for x in (0, 256, 512)
        ]
        assert [w["tensor_sha256"] for w in arm] == evidence["tensor_bytes_sha256"]
        assert sum(int(w["logit_compared_values"]) for w in arm) == 7_077_888
        assert sum(int(w["pixels"]) for w in arm) == 2_359_296
        assert all(w["logit_bytes_equal"] == "False" for w in arm)
        if candidate == "restricted_cpu_recreated":
            for w in arm:
                name = f"logits/00_{int(w['window_0based']):02d}_field.npy"
                assert w["candidate_npy_sha256"] == evidence["files"][name]


@pytest.mark.parametrize("candidate", ["restricted_cpu_recreated", "kl720_archived"])
def test_class_counts_instance_eligibility_and_tracts(candidate):
    f, = [r for r in rows("fields") if r["candidate"] == candidate]
    confusion = [[int(f[f"mask_{i}_to_{j}"]) for j in range(3)] for i in range(3)]
    assert sum(map(sum, confusion)) == int(f["pixels"])
    assert sum(confusion[i][j] for i in range(3) for j in range(3) if i != j) == int(f["class_mask_changed_pixels"])
    assert sum(confusion[i][j] for i in (1, 2) for j in (1, 2)) * 2 / (
        sum(sum(confusion[i]) for i in (1, 2)) + sum(r[1] + r[2] for r in confusion)
    ) == pytest.approx(float(f["dice_fg"]))
    objects = [r for r in rows("instances") if r["candidate"] == candidate]
    for population in ("all", "valid"):
        group = [r for r in objects if r["population"] == population]
        for side in ("reference", "candidate"):
            ids = [int(r[side + "_id"]) for r in group if r[side + "_id"]]
            assert len(set(ids)) == len(ids) == int(f[side + "_" + population])
        matched = [r for r in group if r["status"] == "matched"]
        assert all(float(r["bbox_iou"]) >= 0.5 for r in matched)
        if population == "all":
            assert sum(r["reference_valid"] != r["candidate_valid"] for r in matched) == int(
                f["all_matched_eligibility_changes"]
            )
            continue
        assert len(matched) == int(f["valid_matched"])
        assert all(r["candidate_valid"] == r["reference_valid"] == "True" for r in matched)
        for metric in ("red_um", "green_um", "green_red_ratio"):
            differences = [float(r["candidate_" + metric]) - float(r["reference_" + metric]) for r in matched]
            assert differences == pytest.approx([float(r["delta_" + metric]) for r in matched])
            assert len(differences) == int(f["matched_n_" + metric])
            assert mean(map(abs, differences)) == pytest.approx(float(f["matched_mae_" + metric]))
            assert max(map(abs, differences)) == pytest.approx(float(f["matched_max_abs_" + metric]))
