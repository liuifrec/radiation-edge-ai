import importlib.util
import json
from pathlib import Path

import pytest


def checker():
    source = Path(__file__).resolve().parents[1] / "scripts/analysis/verify_efficiency_resume.py"
    spec = importlib.util.spec_from_file_location("resume_audit", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_saved_checkpoint_binds_exact_committed_prefix_and_real_delay(tmp_path):
    audit = checker()
    groups = ["first", "second", "third"]
    state = {"plan_sha256": "plan", "backend": "cpu", "groups": ["first"], "status": "interrupted"}
    raw = (json.dumps(state, indent=2) + "\n").replace("\n", "\r\n").encode("utf-8")
    checkpoint = {"state": state, "state_sha256": audit.digest(raw), "stopped_ns": 10}
    path = tmp_path / "resume_boundary.json"
    path.write_text(json.dumps(checkpoint))
    launches = [{"exit_ns": 9}, {"start_ns": 2_000_000_010}]
    result = audit.check_checkpoint(tmp_path, "interrupted", "plan", "cpu", groups, launches, 2)
    assert result["stop_to_next_group_launch_s"] == 2
    with pytest.raises(ValueError, match="interval"):
        audit.check_checkpoint(
            tmp_path, "interrupted", "plan", "cpu", groups, [launches[0], {"start_ns": 11}], 2
        )
    state["groups"].append("second")
    path.write_text(json.dumps(checkpoint))
    with pytest.raises(ValueError, match="exactly the first"):
        audit.check_checkpoint(tmp_path, "interrupted", "plan", "cpu", groups, launches, 2)


def test_control_rejects_resume_artifact_and_interrupted_requires_it(tmp_path):
    audit = checker()
    assert audit.check_checkpoint(tmp_path, "complete", "p", "cpu", [], [], 2) is None
    with pytest.raises(FileNotFoundError):
        audit.check_checkpoint(tmp_path, "interrupted", "p", "cpu", [], [], 2)
    (tmp_path / "resume_boundary.json").touch()
    with pytest.raises(ValueError, match="Unexpected resume"):
        audit.check_checkpoint(tmp_path, "complete", "p", "cpu", [], [], 2)
