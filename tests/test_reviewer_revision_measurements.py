"""Offline checks for the released scientific decomposition and separately paired timing arms."""

import csv
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "docs/reviewer_revision"


def analysis(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/analysis" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_sample_errors_reproduce_public_summary():
    scalar = analysis("reviewer_scalar_evidence")
    with (TABLES / scalar.TABLE).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 92
    assert scalar.encoded(scalar.summaries(rows)) == (TABLES / scalar.SUMMARY).read_bytes()
    rows[0]["converted"] = rows[0]["reference"]
    with pytest.raises(ValueError, match="Signed error"):
        scalar.summaries(rows)


def test_frozen_sensitivity_pairing_and_failure_denominator(tmp_path):
    sensitivity = analysis("summarize_dnai_sensitivity")
    path = TABLES / "dnai_sensitivity_arms.csv"
    result = sensitivity.summarize(path)
    assert result["timing_pairs"] == 6
    assert result["completed_fields"] == 26
    assert result["time_interval_coverage"] == 0.96875
    assert (result["additional_uploads"], result["physical_windows"]) == (7, 117)
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    rows[2], rows[3] = rows[3], rows[2]
    candidate = tmp_path / "inconsistent.csv"
    with candidate.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="Assignment differs"):
        sensitivity.summarize(candidate)
