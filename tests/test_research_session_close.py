"""Check resident closure independently of scientific agreement and process state."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from radiation_edge_ai import cli
from radiation_edge_ai.research_session_audit import verify_session
from radiation_edge_ai.research_session_close import CHECKS, NAME, save_close
from radiation_edge_ai.research_resident import WorkspaceSession
from test_research_session_audit import export


def seal(*folders, failed=False):
    exports = []
    for folder in folders:
        raw = (folder / "receipt.json").read_bytes()
        data = json.loads(raw)
        exports.append((folder, data["request_id"], hashlib.sha256(raw).hexdigest()))
    facts = dict.fromkeys(CHECKS, True)
    facts["close_authenticated"] = not failed
    link = SimpleNamespace(last_request=exports[-1][1], shutdown_observations=facts)
    save_close(exports, data["session_id"], link, "release", "missing ACK" if failed else None)
    return folders[0] / NAME


def test_missing_tail_and_a_partial_history_are_distinct_from_failed_shutdown(tmp_path, capsys):
    first = export(tmp_path, images=2)
    second = export(tmp_path, 2)
    third = export(tmp_path, 3)
    seal(first, second, third)
    assert verify_session([second, first, third])["cleanup"] == "verified"
    partial = verify_session([first, second])
    assert partial["status"] == "incomplete" and partial["cleanup"] == "verified"
    assert not partial["ok"] and partial["errors"][0]["field"] == NAME
    assert json.loads((third / "receipt.json").read_bytes())["request_id"] in partial["errors"][0]["message"]
    other = export(tmp_path, session=2)
    seal(other, failed=True)
    assert cli.main(["verify-session", str(other), "--json"]) == 3
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "verified" and report["cleanup"] == "unverified"
    assert not report["ok"]
    assert cli.main(["verify-session", str(first), str(second), str(third), str(other)]) == 3
    assert "Shutdown was not verified" in capsys.readouterr().out


@pytest.mark.parametrize("fault", [
    "stale", "moved", "future_request", "changed_pin", "reordered", "non_object",
    "missing_ack", "boolean", "wrong_reason", "early_rotation", "extra_job", "resealed_host",
])
def test_contradictory_close_never_verifies(tmp_path, fault):
    first, middle, last = export(tmp_path), export(tmp_path, 1), export(tmp_path, 2)
    path = seal(first, middle, last)
    record = json.loads(path.read_bytes())
    if fault == "stale":
        record["session_id"] = "f" * 32
    elif fault == "moved":
        path = path.rename(middle / NAME)
    elif fault == "future_request":
        record["last_request_id"] = "f" * 32
    elif fault == "changed_pin":
        record["exports"][1]["receipt_sha256"] = "f" * 64
    elif fault == "reordered":
        record["exports"][1:] = reversed(record["exports"][1:])
        record["last_request_id"] = record["exports"][-1]["request_id"]
    elif fault == "non_object":
        record = []
    elif fault == "missing_ack":
        record["observations"]["close_authenticated"] = False
    elif fault == "boolean":
        record["observations"]["lock_free"] = 1
    elif fault == "wrong_reason":
        record["reason"] = "maybe"
    elif fault == "early_rotation":
        record["reason"] = "rotation"
    elif fault == "extra_job":
        record["exports"].pop(1)
    elif fault == "resealed_host":
        receipt = middle / "receipt.json"
        receipt.write_bytes(receipt.read_bytes() + b"\n")
    path.write_text(json.dumps(record))
    result = verify_session([last, first, middle])
    assert result["status"] == "contradictory" and result["cleanup"] == "unknown"
    assert not result["ok"] and result["errors"][0]["field"] == NAME


def test_close_writer_never_overwrites_a_record_or_changes_device_verdict(tmp_path):
    folder = export(tmp_path)
    file = seal(folder)
    original = file.read_bytes()
    with pytest.raises(FileExistsError):
        seal(folder, failed=True)
    assert file.read_bytes() == original and not list(folder.glob(".close-*"))

    session = WorkspaceSession()
    raw = (folder / "receipt.json").read_bytes()
    job = json.loads(raw)
    session.session_id = job["session_id"]
    session._exports = [(folder, job["request_id"], hashlib.sha256(raw).hexdigest())]
    session._link = SimpleNamespace(close=lambda: None, shutdown_observations=dict.fromkeys(CHECKS, True))
    session.close()
    assert session.close_record_error and not session.shutdown_error
    assert not session.needs_close and file.read_bytes() == original


@pytest.mark.parametrize("reason", ["failure", "stop"])
def test_close_request_cannot_belong_to_another_session(tmp_path, reason):
    first, other = export(tmp_path), export(tmp_path, session=2)
    path = seal(first)
    foreign = json.loads(seal(other).read_bytes())["last_request_id"]
    data = json.loads(path.read_bytes())
    data.update(reason=reason, last_request_id=foreign)
    path.write_text(json.dumps(data))
    for order in ([first, other], [other, first]):
        result = verify_session(order)
        assert not result["ok"] and result["status"] == "contradictory"
        assert result["errors"][0]["field"] == NAME and foreign in result["errors"][0]["message"]
    # An unexported final cancelled or failed job can own a different UUID.
    data.update(last_request_id="c" * 32)
    path.write_text(json.dumps(data))
    assert verify_session([first, other])["ok"]


def test_damaged_export_does_not_hide_failed_shutdown(tmp_path, capsys):
    first, other = export(tmp_path), export(tmp_path, session=2)
    seal(first, failed=True)
    seal(other)
    (first / "case-00000/heads.npy").write_bytes(b"damaged")
    report = verify_session([first, other])
    assert report["status"] == "contradictory" and report["cleanup"] == "mixed"
    assert report["errors"][0]["cleanup"] == "unverified"
    assert cli.main(["verify-session", str(first), str(other)]) == 3
    assert "Shutdown was not verified" in capsys.readouterr().out
    (first / "receipt.json").unlink()
    assert verify_session([first, other])["cleanup"] == "mixed"


def test_conflicting_duplicate_json_keys_in_close(tmp_path):
    folder = export(tmp_path)
    path = seal(folder)
    key = '"close_authenticated":'
    path.write_text(path.read_text().replace(key, key + ' false, ' + key))
    report = verify_session([folder])
    assert report["status"] == "contradictory" and report["cleanup"] == "unknown"
    assert "Duplicate JSON key" in report["errors"][0]["message"]


@pytest.mark.parametrize("damage", ["changed_reuse", "duplicate_reuse", "upload_copy_first"])
def test_unverified_close_warning_is_independent_of_selection_errors(tmp_path, damage, capsys):
    import shutil
    from queue import Queue

    from radiation_edge_ai.research_session_dialog import _verify

    first, other = export(tmp_path), export(tmp_path, 1)
    seal(first, other, failed=True)
    folders = [first, other]
    assert verify_session(folders)["cleanup"] == "unverified"
    if damage == "changed_reuse":
        path = other / "receipt.json"
        path.write_bytes(path.read_bytes() + b"\n")
    elif damage == "duplicate_reuse":
        folders.append(shutil.copytree(other, tmp_path / "extra"))
    else:
        copy = shutil.copytree(first, tmp_path / "extra")
        (copy / NAME).unlink()
        folders.insert(0, copy)
    assert cli.main(["verify-session", *map(str, folders), "--json"]) == 3
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "contradictory" and not report["ok"]
    assert report["cleanup"] == "unverified"
    assert cli.main(["verify-session", *map(str, folders)]) == 3
    assert "Shutdown was not verified" in capsys.readouterr().out
    output = Queue()
    _verify(folders, output)
    summary, details = output.get_nowait()
    assert "contradictory" in summary and "unverified" in summary
    assert "Check the device and shutdown log before reuse." in details


@pytest.mark.parametrize("reason", ["stop", "failure"])
def test_no_unexported_request_after_last_permitted_submission(tmp_path, reason, capsys):
    from radiation_edge_ai.research_resident import MAX_SUBMISSIONS

    folders = [export(tmp_path, start=i) for i in range(MAX_SUBMISSIONS)]
    path = seal(*folders)
    record = json.loads(path.read_bytes())
    record["reason"] = reason
    path.write_text(json.dumps(record))
    # A stop or failure during retirement can refer to the final successful request.
    assert verify_session(folders)["ok"]
    record["last_request_id"] = "b" * 32
    path.write_text(json.dumps(record))
    code = cli.main(["verify-session", *map(str, folders), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert (code, report["status"], report["ok"]) == (3, "contradictory", False)
    assert report["errors"][0]["field"] == NAME
