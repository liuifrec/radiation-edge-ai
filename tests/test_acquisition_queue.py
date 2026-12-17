"""Bounded arrival replay, interruption and fail-closed ownership tests."""
import copy
import json

import pytest

from radiation_edge_ai import acquisition_queue as queue, cli
from test_acquisition_intake import delivery as delivery


@pytest.fixture
def replay(tmp_path, delivery, monkeypatch):
    first, inputs, _ = delivery
    schedule = [dict(copy.deepcopy(first), id=f"sample-{i}", simulated_arrival_min=30*i, delivered=i != 3)
                for i in range(5)]
    # A missed visit must not even try to stage the nominated file.
    schedule[3]["inputs"]["fitc"]["filename"] = "missing.npy"
    monkeypatch.setattr(queue.intake, "load_schedule", lambda _: schedule)
    calls = []

    def verify(model, manifest, output, *, physical):
        return json.loads((output / "proof.json").read_text())

    def execute(root, model, manifest, output, *, physical):
        visit = json.loads((manifest.parent / "visit.json").read_bytes())
        calls.append((visit["id"], model))
        output.mkdir()
        proof = dict(model=model, item_id=visit["id"], physical=physical,
                     status="complete" if physical else "offline_preflight",
                     uploads=int(physical), submitted=int(physical), verified_replies=int(physical),
                     cleanup="verified" if physical else "not_applicable",
                     session_id=str(len(calls)), request_id=str(len(calls)), instrument_sha256="a" * 64)
        (output / "proof.json").write_text(json.dumps(proof))
        return proof

    monkeypatch.setattr(queue.executor, "execute", execute)
    monkeypatch.setattr(queue.executor, "verify", verify)
    return (tmp_path / "schedule", inputs, tmp_path, tmp_path / "run"), calls


def test_resume_after_an_assay_and_the_intentional_miss(replay):
    args, calls = replay
    assert queue.run(*args, stop_after_job=1)["committed_jobs"] == 1
    assert calls == [("sample-0", "r1")]
    report = queue.run(*args, resume=True, stop_after_arrival=4)
    assert report["pairs"] == 3 and report["missed"] == 1 and len(calls) == 6
    assert not (args[-1] / "arrival-004").exists()
    done = queue.run(*args, resume=True)
    assert done["status"] == "complete" and done["pairs"] == 4
    assert done["verified_replies"] == done["uploads"] == 0
    assert queue.run(*args, resume=True) == done
    assert calls == [(f"sample-{i}", m) for i in [0, 1, 2, 4] for m in ("r1", "spotiflow")]


def test_capacity_and_stop_limit_even_with_prestaged_work(replay):
    args, calls = replay
    report = queue.run(*args, physical=True, intake_only=True)
    assert report["pending"] == 2 and report["status"] == "at_capacity" and not calls
    assert queue.run(*args, physical=True, intake_only=True, resume=True) == report
    with pytest.raises(ValueError, match="mode changed"):
        queue.run(*args, resume=True)
    limited = queue.run(*args, physical=True, resume=True, stop_after_arrival=1)
    assert limited["pairs"] == 1 and limited["pending"] == 1 and limited["uploads"] == 2
    assert calls == [("sample-0", "r1"), ("sample-0", "spotiflow")]


@pytest.mark.parametrize("saved", [False, True])
def test_interrupt_requires_explicit_reconciliation_and_no_resend(replay, monkeypatch, saved):
    args, calls = replay
    execute = queue.executor.execute

    def interrupt(*a, **kw):
        execute(*a, **kw)
        if not saved:
            (a[-1] / "proof.json").unlink()
        raise KeyboardInterrupt

    monkeypatch.setattr(queue.executor, "execute", interrupt)
    with pytest.raises(KeyboardInterrupt):
        queue.run(*args, physical=True)
    with pytest.raises(ValueError, match="unknown"):
        queue.run(*args, physical=True, resume=True)
    assert queue.run(*args, physical=True, verify_only=True)["needs_reconciliation"]
    if saved:
        assert queue.run(*args, physical=True, reconcile=True)["status"] == "reconciled"
        assert len(calls) == 1
        monkeypatch.setattr(queue.executor, "execute", execute)
        assert queue.run(*args, physical=True, resume=True)["verified_replies"] == 8
        assert len(calls) == len(set(calls)) == 8
    else:
        with pytest.raises(FileNotFoundError):
            queue.run(*args, physical=True, reconcile=True)
        assert len(calls) == 1


def test_no_dispatch_after_committed_evidence_changed(replay):
    args, calls = replay
    queue.run(*args, stop_after_job=1)
    path = args[-1] / "arrival-001/r1/proof.json"
    data = json.loads(path.read_bytes())
    data["status"] = "other"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="evidence changed"):
        queue.run(*args, resume=True)
    assert len(calls) == 1


def test_incomplete_delivery_logged_without_submitting(replay):
    args, calls = replay
    channel = args[1] / "mask/plane.npy"
    original = channel.read_bytes()
    channel.unlink()
    with pytest.raises(OSError):
        queue.run(*args)
    assert not calls
    assert queue.run(*args, verify_only=True)["rejected_attempts"] == 1
    channel.write_bytes(original)
    assert queue.run(*args, resume=True)["pairs"] == 4


def test_queue_cli_requires_unabbreviated_hardware_flag(replay):
    arguments, calls = replay
    flags = [part for k, v in zip(("schedule", "inputs", "data-root", "out"), arguments)
             for part in ("--" + k, str(v))]
    with pytest.raises(SystemExit):
        cli.main(["acquisition-queue", *flags, "--e"])
    assert not calls
    assert cli.main(["acquisition-queue", *flags, "--stop-after-job", "1"]) == 0
    assert cli.main(["acquisition-queue", *flags, "--verify-only"]) == 0
    assert len(calls) == 1


def test_pre_dispatch_checkpoint_cannot_conceal_an_existing_output(replay):
    args, calls = replay
    queue.run(*args, intake_only=True)
    path = args[-1] / "queue.json"
    previous = path.read_bytes()
    queue.run(*args, resume=True, stop_after_job=1)
    path.write_bytes(previous)
    for option in ("verify_only", "resume"):
        with pytest.raises(ValueError, match="Unclaimed"):
            queue.run(*args, **{option: True})
    assert len(calls) == 1


@pytest.mark.parametrize("fault", ["missing_cleanup", "same_request", "same_session"])
def test_queue_stops_on_ambiguous_physical_evidence(replay, monkeypatch, fault):
    args, calls = replay
    execute = queue.executor.execute

    def ambiguous(*a, **kw):
        proof = execute(*a, **kw)
        if len(calls) == 2:
            if fault == "missing_cleanup":
                proof["cleanup"] = "unknown"
            else:
                proof["request_id" if fault == "same_request" else "session_id"] = "1"
        return proof

    monkeypatch.setattr(queue.executor, "execute", ambiguous)
    with pytest.raises(ValueError, match="shutdown evidence|Repeated"):
        queue.run(*args, physical=True)
    assert len(calls) == 2
    assert queue.run(*args, physical=True, verify_only=True)["needs_reconciliation"]


def test_tampered_journal_never_dispatches(replay):
    args, calls = replay
    queue.run(*args, intake_only=True)
    path = args[-1] / "queue.json"
    changed = json.loads(path.read_bytes())
    changed["queue"]["arrivals"].clear()
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="checkpoint"):
        queue.run(*args, resume=True)
    assert not calls


@pytest.mark.parametrize("physical", [True, False])
def test_pair_is_stricter_than_a_valid_partial_journal(replay, physical):
    args, calls = replay
    queue.run(*args, physical=physical, stop_after_job=1)
    assert queue.run(*args, physical=physical, verify_only=True)["pairs"] == 0
    with pytest.raises(ValueError, match="both"):
        queue.run(*args, physical=physical, verify_pair=1)
    assert len(calls) == 1
    queue.run(*args, physical=physical, resume=True, stop_after_arrival=4)
    pair = queue.run(*args, physical=physical, verify_pair=2)["pair"]
    assert pair["item_id"] == "sample-1"
    assert pair["status"] == ("physical_verified" if physical else "inputs_verified")
    assert [(p["model"], p["item_id"]) for p in pair["assays"]] == [
        ("r1", "sample-1"), ("spotiflow", "sample-1")]
    for bad in (0, 4, 5):
        with pytest.raises(ValueError):
            queue.run(*args, physical=physical, verify_pair=bad)
    assert len(calls) == 6


@pytest.mark.parametrize("fault", ["other_field", "other_device", "lost_r1", "changed_fitc"])
def test_no_pair_commit_if_independent_jobs_no_longer_match(replay, monkeypatch, fault):
    args, calls = replay
    execute = queue.executor.execute

    def switched(root, model, manifest, output, **kw):
        proof = execute(root, model, manifest, output, **kw)
        if model == "spotiflow":
            if fault == "other_field":
                proof["item_id"] = "sample-1"
            elif fault == "other_device":
                proof["instrument_sha256"] = "b" * 64
            elif fault == "lost_r1":
                (output.parent / "r1/proof.json").unlink()
            else:
                (manifest.parent / "fitc.npy").unlink()
            (output / "proof.json").write_text(json.dumps(proof))
        return proof

    monkeypatch.setattr(queue.executor, "execute", switched)
    with pytest.raises((ValueError, FileNotFoundError)):
        queue.run(*args, physical=True)
    state = json.loads((args[-1] / "queue.json").read_bytes())["queue"]
    assert state["intent"]["model"] == "spotiflow" and state["arrivals"][0]["status"] == "ready"
    for option in ("reconcile", "resume"):
        with pytest.raises((ValueError, FileNotFoundError)):
            queue.run(*args, physical=True, **{option: True})
    assert len(calls) == 2


def test_partial_intake_never_counts_as_dispatch(replay, monkeypatch):
    args, calls = replay
    original = queue.intake._inspect
    staged = []

    def stop(visit, names, folder, destination):
        staged.append(folder.parent)
        raise KeyboardInterrupt

    monkeypatch.setattr(queue.intake, "_inspect", stop)
    with pytest.raises(KeyboardInterrupt):
        queue.run(*args)
    assert not calls
    # Simulate the abandoned partial folder after a hard process exit.
    partial = staged[0] / ".intake-abandoned"
    partial.mkdir()
    (partial / "fitc.npy").write_bytes(b"partial")
    monkeypatch.setattr(queue.intake, "_inspect", original)
    assert queue.run(*args, resume=True, stop_after_arrival=1)["pairs"] == 1
    assert len(calls) == 2 and (partial / "fitc.npy").read_bytes() == b"partial"


def test_interruption_after_release_of_second_job(replay, monkeypatch):
    args, calls = replay
    execute = queue.executor.execute

    def interrupt(*a, **kw):
        proof = execute(*a, **kw)
        if a[1] == "spotiflow":
            raise KeyboardInterrupt
        return proof

    monkeypatch.setattr(queue.executor, "execute", interrupt)
    with pytest.raises(KeyboardInterrupt):
        queue.run(*args, physical=True)
    saved = queue.run(*args, physical=True, verify_only=True)
    assert saved["pending_dispatch"] == {"arrival": 1, "model": "spotiflow"}
    assert saved["pairs"] == 0 and saved["uploads"] == 1
    assert queue.run(*args, physical=True, reconcile=True)["pairs"] == 1
    with pytest.raises(ValueError, match="No interrupted"):
        queue.run(*args, physical=True, reconcile=True)
    assert queue.run(*args, physical=True, verify_pair=1)["verified_replies"] == 2
    assert len(calls) == 2


@pytest.mark.parametrize("pause", ["none", "after_r1", "after_intake", "at_capacity", "legacy",
                                   "missed_invocation", "missed_time", "numeric_ids"])
def test_timings_exclude_restarts_and_count_switch_directions(replay, monkeypatch, pause):
    import hashlib

    args, calls = replay
    execute = queue.executor.execute

    def timed(root, model, manifest, output, **kw):
        proof = execute(root, model, manifest, output, **kw)
        folder = output / "transport"
        folder.mkdir()
        raw = json.dumps(dict(load_ms=len(calls), rows=[dict(send_receive_ms=0.5)])).encode()
        (folder / "receipt.json").write_bytes(raw)
        proof["transport_receipt_sha256"] = hashlib.sha256(raw).hexdigest()
        (output / "proof.json").write_text(json.dumps(proof))
        return proof

    monkeypatch.setattr(queue.executor, "execute", timed)
    options = dict(physical=True, capacity=1 if pause == "at_capacity" else 2)
    if pause == "after_r1":
        queue.run(*args, **options, stop_after_job=1)
    elif pause == "after_intake":
        staged = queue.run(*args, **options, intake_only=True, stop_after_arrival=1)
        assert staged["pending"] == 1 and not calls
    elif pause == "at_capacity":
        staged = queue.run(*args, **options, intake_only=True)
        assert staged["status"] == "at_capacity" and staged["pending"] == 1 and not calls
    done = queue.run(*args, **options, resume=pause in ("after_r1", "after_intake", "at_capacity"))
    assert done["status"] == "complete" and len(calls) == len(set(calls)) == 8
    if pause in ("missed_invocation", "missed_time", "numeric_ids"):
        path = args[-1] / "queue.json"
        state = json.loads(path.read_bytes())["queue"]
        entries = state["arrivals"]
        if pause == "missed_invocation":
            entries[3]["run_id"] = "0" * 32
        elif pause == "missed_time":
            entries[3]["arrived"]["monotonic_ns"] = entries[4]["arrived"]["monotonic_ns"] + 1
        else:
            # Python considers True and 1 equal. Neither is an invocation ID.
            for entry in entries:
                entry["run_id"] = True
                for job in entry["jobs"]:
                    job["run_id"] = 1
        queue._save(path, state)
    if pause == "legacy":
        # Historical entries have dispatch IDs but no evidence linking intake to a run.
        path = args[-1] / "queue.json"
        state = json.loads(path.read_bytes())["queue"]
        for entry in state["arrivals"]:
            entry.pop("run_id", None)
        queue._save(path, state)
    if pause != "none":
        assert queue.run(*args, **options, verify_only=True)["status"] == "verified"
        assert queue.run(*args, **options, verify_pair=1)["pair"]["status"] == "physical_verified"
        with pytest.raises(ValueError, match="uninterrupted"):
            queue.run(*args, **options, timing_report=True)
        assert len(calls) == 8
    else:
        report = queue.run(*args, **options, timing_report=True)["timings"]
        assert report["acquisition_ms"]["n"] == 4
        assert report["by_model"]["r1"]["load_ms"]["median"] == 4
        assert report["completion_interval_ms"]["r1_to_spotiflow"]["n"] == 4
        assert report["completion_interval_ms"]["spotiflow_to_r1"]["n"] == 3
        assert report["acquisitions_per_second"] == 4000 / report["window_ms"]
    assert len(calls) == 8
