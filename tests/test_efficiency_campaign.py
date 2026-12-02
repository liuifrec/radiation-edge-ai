import importlib
import json
import os
import sys
from pathlib import Path

import pytest

from radiation_edge_ai.efficiency_accounting import measure


@pytest.fixture
def campaign(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
    return importlib.import_module("efficiency_campaign")


def test_pair_effects_and_technical_interval(campaign):
    t = importlib.import_module("efficiency_tables")
    blocks = []
    for i in range(8):
        for order, (backend, rate, cost) in enumerate((("cpu", 2, 4), ("kl720", 2 + i, 2))):
            blocks.append(
                {
                    "trial_id": str((i, order)),
                    "pair_id": str(i),
                    "model": "m",
                    "boundary": "resident",
                    "condition": "primary",
                    "block": i,
                    "period": order,
                    "backend": backend,
                    "assigned": 128,
                    "unit": "crop",
                    "status": "complete",
                    "valid_per_s": rate,
                    "cpu_s_per_valid": cost,
                }
            )
    out = t.summaries(t.pair_results(blocks))
    rate = next(r for r in out if r["measure"] == "valid_per_s" and r["effect"] == "ratio")
    assert (rate["n_pairs"], rate["median"], rate["interval_low"], rate["interval_high"]) == (
        8,
        2.75,
        1,
        4.5,
    )
    assert rate["interval_coverage"] == pytest.approx(0.9921875)
    assert (rate["positive_differences"], rate["tied_differences"]) == (7, 1)
    assert not t.median_interval([0, 1, 2])["interval_coverage"]


def test_quarantines_physical_route_and_never_repeats_a_completed_job(
    tmp_path, campaign, monkeypatch
):
    body = tmp_path / "member.csv"
    body.write_text("item_id,image\na,x\n", encoding="utf8")
    h = campaign.digest(body)

    def row(name, backend, model):
        return {
            "id": name,
            "model": model,
            "backend": backend,
            "boundary": "fresh",
            "timeout_s": 10,
            "events": 1,
            "input": str(body),
            "references": str(body),
            "input_sha256": h,
            "reference_sha256": h,
            "out": name,
        }

    rows = [
        row("a", "kl720", "first"),
        row("b", "cpu", "first"),
        row("c", "kl720", "first"),
        row("d", "kl720", "next"),
    ]
    spec = {
        "data_root": str(tmp_path),
        "trials": rows,
        "max_elapsed_s": 100,
        "max_growth_bytes": 2**28,
    }
    calls = []

    def run(args):
        calls.append(args.out.name)
        args.out.mkdir()
        (args.out / "trial.json").write_text("{}", encoding="utf8")
        return 2 if args.out.name == "a" else 0

    monkeypatch.setattr(campaign, "trial", run)
    assert campaign.run(spec, h, tmp_path) == 0
    assert campaign.run(spec, h, tmp_path) == 0
    assert calls == ["a", "b", "d"]
    assert (
        json.loads((tmp_path / "coordinator/c.finished.json").read_bytes())["status"]
        == "held_after_physical_failure"
    )
    (tmp_path / "b/trial.json").write_text("changed", encoding="utf8")
    with pytest.raises(ValueError, match="Changed result"):
        campaign.run(spec, h, tmp_path)


@pytest.mark.skipif(os.name != "nt", reason="Windows process accounting")
def test_ended_child_cpu_and_job_timeout(tmp_path):
    root = tmp_path / "complete"
    root.mkdir()
    child = "import time\na=time.process_time()\nwhile time.process_time()-a < 0.12: pass"
    program = "import subprocess,sys; subprocess.Popen([sys.executable,'-c',sys.argv[1]])"
    r = measure([sys.executable, "-c", program, child], root, os.environ.copy(), root, 10)
    assert r["exit_code"] == 0 and r["tree_cpu_core_s"] >= 0.10 and r["active_at_end"] == 0
    assert r["process_count"] >= 2 and r["peak_job_commit_bytes"] > 0
    root = tmp_path / "timeout"
    root.mkdir()
    r = measure(
        [sys.executable, "-c", "import time;time.sleep(10)"], root, os.environ.copy(), root, 0.2
    )
    assert r["timed_out"] and r["exit_code"] != 0 and r["active_at_end"] == 0
