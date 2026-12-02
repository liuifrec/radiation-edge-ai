import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from radiation_edge_ai import mnfinder_placement as probe


@pytest.fixture
def export(tmp_path, monkeypatch):
    source = tmp_path / "export with spaces"
    source.mkdir()
    graph = source / "mnfinder.onnx"
    graph.write_bytes(b"test fixture, not a real model")
    monkeypatch.setattr(probe, "GRAPH", probe.sha(graph))
    parity = source / "parity.json"
    parity.write_text(
        json.dumps(
            {
                "passed": True,
                "onnx_sha256": probe.GRAPH,
                "witnesses": [{"finite": True, "allclose": True, "argmax_changes": 0}] * 16,
            }
        )
    )
    monkeypatch.setattr(probe, "PARITY", probe.sha(parity))
    return source


def test_changed_export_fails_before_output_and_docker(export, tmp_path, monkeypatch):
    (export / "mnfinder.onnx").write_bytes(b"changed")
    monkeypatch.setattr(probe.subprocess, "run", lambda *a, **kw: pytest.fail("Docker invoked"))
    out = tmp_path / "probe"
    with pytest.raises(ValueError, match="parity-qualified"):
        probe.host(export, out, execute=True)
    assert not out.exists()


def test_preflight_binds_identity_and_resources_without_running_docker(
    export, tmp_path, monkeypatch
):
    monkeypatch.setattr(probe.subprocess, "run", lambda *a, **kw: pytest.fail("Docker invoked"))
    out = tmp_path / "preflight"
    assert probe.host(export, out) == 0
    result = json.loads((out / "screen.json").read_text())
    assert result["status"] == "preflight_only"
    assert result["support_status"] == "unknown"
    assert result["timeout_seconds"] == 240
    assert result["onnx_sha256"] == probe.GRAPH
    command = result["command"]
    assert command[command.index("--network") + 1] == "none"
    assert command[command.index("--pull") + 1] == "never"
    assert command[command.index("--memory") + 1] == "3g"
    assert command[command.index("--cpus") + 1] == "2"
    assert str(export) + ":/source:ro" in command
    assert str(Path(probe.__file__).resolve().parent) + ":/code/radiation_edge_ai:ro" in command
    assert probe.IMAGE in command
    with pytest.raises(FileExistsError):
        probe.host(export, out)


def test_larger_budget_requires_reason_and_new_output(export, tmp_path):
    out = tmp_path / "longer"
    with pytest.raises(ValueError, match="reason"):
        probe.host(export, out, timeout_seconds=900)
    assert not out.exists()
    assert probe.host(export, out, timeout_seconds=900, reason="Prior trace showed progress") == 0
    result = json.loads((out / "screen.json").read_text())
    assert result["timeout_seconds"] == 900
    assert result["extension_reason"] == "Prior trace showed progress"


@pytest.mark.parametrize(
    "returncode,support,expected",
    [(0, None, 3), (0, "supported", 0), (2, "unsupported", 2), (124, "supported", 124)],
)
def test_host_does_not_promote_missing_or_interrupted_report(
    export, tmp_path, monkeypatch, returncode, support, expected
):
    out = tmp_path / "measured"
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[1] == "run":
            if support:
                probe.write_json(
                    out / "probe.json", {"support_status": support, "termination": "worker_exited"}
                )
            return subprocess.CompletedProcess(command, returncode)
        return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")

    monkeypatch.setattr(probe.subprocess, "run", fake_run)
    assert probe.host(export, out, execute=True) == expected
    result = json.loads((out / "screen.json").read_text())
    assert result["physical_execution"] is False
    assert result["ptq_attempted"] is False
    assert result["support_status"] == (support if expected in (0, 2) else "unknown")
    name = commands[0][commands[0].index("--name") + 1]
    assert commands[-1] == ["docker", "rm", "--force", name]


def test_host_timeout_records_cleanup_and_keeps_partial_files(export, tmp_path, monkeypatch):
    out = tmp_path / "timeout"

    def fake_run(command, **kwargs):
        if command[1] == "run":
            probe.stage(out, "kl720_ip_evaluation", "started")
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")

    monkeypatch.setattr(probe.subprocess, "run", fake_run)
    assert probe.host(export, out, execute=True) == 124
    result = json.loads((out / "screen.json").read_text())
    assert result["status"] == "host_timeout"
    assert result["support_status"] == "unknown"
    assert "stages.jsonl" in result["artifacts"]
    assert result["cleanup"]["returncode"] == 0


def test_supervisor_preserves_timeout_disposition_even_with_report(tmp_path, monkeypatch):
    probe.write_json(tmp_path / "vendor.json", {"support_status": "supported"})
    monkeypatch.setattr(
        probe, "monitor", lambda *a, **kw: {"timed_out": True, "worker_returncode": 0}
    )
    monkeypatch.setattr(probe, "collect_partial", lambda _: {"partial_artifacts": []})
    assert probe.supervise(tmp_path, tmp_path, 240) == 124
    assert json.loads((tmp_path / "probe.json").read_text())["support_status"] == "unknown"


@pytest.mark.skipif(
    sys.platform != "linux", reason="Pinned compiler container uses Linux /proc and groups"
)
def test_monitor_records_worker_and_stops_its_child(tmp_path):
    program = (
        "import subprocess,sys,time,pathlib; "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); "
        "print('compiler child started',flush=True); time.sleep(30)"
    )
    pidfile = tmp_path / "child.txt"
    measured = probe.monitor([sys.executable, "-c", program, str(pidfile)], tmp_path, 0.5, 0.05)
    assert measured["timed_out"]
    assert measured["worker_returncode"] is not None
    assert measured["worker_elapsed_seconds"] < 8
    observations = [
        json.loads(row) for row in (tmp_path / "resources.jsonl").read_text().splitlines()
    ]
    assert any(len(row["processes"]) >= 2 for row in observations)
    assert any(row["sum_rss_bytes"] > 0 for row in observations)
    assert "compiler child started" in (tmp_path / "worker.log").read_text()
    child = int(pidfile.read_text())
    # A terminated child can briefly remain a zombie until the container init reaps it.
    status = Path("/proc") / str(child) / "stat"
    if status.exists():
        assert status.read_text().rsplit(")", 1)[1].split()[0] == "Z"


@pytest.mark.skipif(
    sys.platform != "linux", reason="Pinned compiler container uses Linux /proc and groups"
)
def test_monitor_completed_process_retains_exit_and_log(tmp_path):
    measured = probe.monitor(
        [sys.executable, "-c", "print('finished'); raise SystemExit(2)"], tmp_path, 5, 0.02
    )
    assert not measured["timed_out"]
    assert measured["worker_returncode"] == 2
    assert "finished" in (tmp_path / "worker.log").read_text()
    assert probe.process_observation(os.getpid())["processes"]
