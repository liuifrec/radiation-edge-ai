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
                     session_id=str(len(calls)), request_id=str(len(calls)))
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
