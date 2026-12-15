"""Synthetic independent-review checks with no device or external evidence."""

from pathlib import Path

import pytest


@pytest.fixture
def review(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import verify_kl720_review

    return verify_kl720_review


def row(seq, elapsed):
    return {
        "key": "spot",
        "condition": "distinct",
        "id": f"crop-{seq}",
        "block": "0",
        "seq": str(seq),
        "n": str(seq),
        "scientific_witness_sha256": str(seq) * 64,
        "s": str(elapsed),
        "app_s": str(elapsed - 0.05),
        "rate": str(1 / elapsed),
        "rate_windows": "",
        "tree_cpu_s": "0.5",
        "peak_commit_mib": "512",
        "replies": "1",
        "uploads": "1",
        "connections": "1",
    }


def test_paired_effects_are_computed_before_aggregation(review):
    a = [row(i, t) for i, t in enumerate([10, 4, 1], 1)]
    b = [row(i, t) for i, t in enumerate([2, 8, 1], 1)]
    pairs = [review.compare_pair(x, y) for x, y in zip(a, b)]
    summary = review.summarize(pairs, list(review.metrics(a, b)))
    assert summary["ratio_of_medians"] == 2
    assert summary["median_paired_ratio"] == 1
    assert summary["delta_s"] == 0
    assert (summary["delta_s_min"], summary["delta_s_max"]) == (-8, 4)
    assert summary["A_rate_windows"] == ""


@pytest.mark.parametrize("field", ["id", "scientific_witness_sha256", "block"])
def test_pair_rejects_different_membership_or_result(review, field):
    old, new = row(2, 1), row(2, 1)
    new[field] = "changed"
    with pytest.raises(ValueError, match=field):
        review.compare_pair(old, new)


def test_stale_resident_reply_is_rejected_for_repeated_input(review):
    jobs, replies = [], []
    for seq in range(2):
        job = row(1, 1)
        job.update(request=f"r{seq}", worker_receipt=f"proof-{seq}", session="session")
        jobs.append(job)
        replies.append(
            {
                "arm": "spot0B",
                "seq": str(seq),
                "condition": job["condition"],
                "item": job["id"],
                "window": "",
                "request": job["request"],
                "receipt": job["worker_receipt"],
                "session": job["session"],
                "load_request": "r0",
                "sent_number": str(seq),
                "received_number": str(seq),
                "nef": "model",
                "packed": "x",
                "tensor": "y",
                "output": "z",
            }
        )
    assert len(list(review.check_replies("spot0B", jobs, replies, True))) == 2
    replies[1]["received_number"] = "0"
    with pytest.raises(ValueError, match="received_number"):
        list(review.check_replies("spot0B", jobs, replies, True))


def test_summary_cannot_be_overwritten_or_silently_changed(review, tmp_path):
    path = tmp_path / "summary.csv"
    expected = [{"model": "dnai", "ratio_of_medians": 3.0}]
    review.check_summary(path, expected, write=True)
    with pytest.raises(FileExistsError):
        review.check_summary(path, expected, write=True)
    path.write_text("model,ratio_of_medians\ndnai,30.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ratio_of_medians"):
        review.check_summary(path, expected)
