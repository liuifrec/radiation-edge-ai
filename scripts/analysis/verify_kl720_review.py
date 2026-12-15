"""Audit the December 15 matched KL720 review tables with Python 3.9+.

Run from the unpacked review directory with "python scripts/analysis/verify_kl720_review.py
tables". Add --write once when preparing a fresh copy of the five original CSVs.
The checks cover recorded digests and measurements. The raw outputs, microscopy
inputs and hardware needed to repeat the original verification remain external.
"""

import argparse
import csv
import hashlib
import io
import math
from datetime import datetime
from pathlib import Path
from statistics import median

# Preserve the exact matched01 tables, including non-scientific run metadata.
HASHES = {
    "acquisitions": "1c61ce9c41ac1d33771e85fe35875ef6d9f1ae1fae4226703f479ef85da75688",
    "arms": "6d4fc66ac318e204f860ac71c457bf60de3d91b966429a77303e6ec37c5a5d0d",
    "requests": "758dbc593b3a9039ae8a16d251f93c0f3b751f3e44ae8ed29e0a689690054190",
    "paired": "0e7fc3c5e4021121b6ae833a2bd6d9a8b0dff811f4236ef3658f7019d2fa44fb",
    "metrics": "91150c952a538a41f2b39a286821cf7b2f9c0e6814c871ba7107438324c6d479",
}
PANEL = {
    "dnai": ["train_V0_" + n for n in ["1135", "0000", "0001", "0002", "0003", "0004", "0005"]],
    "spot": [
        "BPSR1V2D_" + n for n in ["02983", "02992", "02608", "05214", "05215", "05221", "05222"]
    ],
}
CONDITIONS = ("cold", "distinct", "repeat")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_tables(folder):
    tables = {}
    for name, expected in HASHES.items():
        path = folder / (name + ".csv")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == expected, f"SHA-256 mismatch for {path}")
        tables[name] = list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))
    return tables


def check_row(row, expected, label):
    for key, value in expected.items():
        matches = (
            math.isclose(float(row[key]), value, rel_tol=1e-12, abs_tol=1e-12)
            if isinstance(value, float)
            else row[key] == str(value)
        )
        require(matches, f"{label} {key} expected {value}, found {row[key]}")


def check_replies(arm, jobs, replies, resident):
    """Check each input's output digest across both workflows and repeated images."""
    model = jobs[0]["key"]
    count = 9 if model == "dnai" else 1
    require(len(replies) == count * len(jobs), f"{arm} reply count")
    for seq, job in enumerate(jobs):
        for window in range(count):
            record = replies[count * seq + window]
            number = (seq * count if resident else 0) + window
            check_row(
                record,
                {
                    "arm": arm,
                    "seq": seq,
                    "condition": job["condition"],
                    "item": job["id"],
                    "request": job["request"],
                    "receipt": job["worker_receipt"],
                    "session": job["session"],
                    "load_request": jobs[0]["request"] if resident else "",
                    "window": window if count == 9 else "",
                    "sent_number": number,
                    "received_number": number,
                },
                f"{arm} submission {seq} reply {window}",
            )
            yield (
                (job["id"], window),
                tuple(record[k] for k in ("nef", "packed", "tensor", "output")),
            )


def check_arms(tables):
    jobs, arms, requests = (tables[k] for k in ("acquisitions", "arms", "requests"))
    require((len(jobs), len(arms), len(requests)) == (40, 8, 200), "Incomplete comparison")
    times = [datetime.fromisoformat(job["utc"]) for job in jobs]
    require(all(a < b for a, b in zip(times, times[1:])), "Submission order changed")
    for key in ("request", "receipt", "worker_receipt"):
        require(len({job[key] for job in jobs if job[key]}) == len(jobs), f"Reused or empty {key}")

    schedule = [
        (m, block, rev) for m in PANEL for block, order in enumerate(("AB", "BA")) for rev in order
    ]
    outputs, witnesses, sessions = {}, {}, set()
    offset = 0
    for index, (model, block, rev) in enumerate(schedule):
        arm = f"{model}{block}{rev}"
        resident = rev == "B"
        group = jobs[index * 5 : index * 5 + 5]
        first = group[0]
        if resident:
            require(first["session"] and first["session"] not in sessions, f"{arm} session ID")
            sessions.add(first["session"])
            for key in ("session", "host_pid", "worker_pid"):
                require(all(r[key] == first[key] for r in group), f"{arm} changed {key}")
        else:
            require(all(not r["session"] for r in group), f"{arm} unexpected session")

        peak = 0.0
        for seq, job in enumerate(group):
            label = f"{arm} submission {seq}"
            n = block * 3 + min(seq, 3) if seq else 0
            item = PANEL[model][n]
            condition = "cold" if not seq else "repeat" if seq == 4 else "distinct"
            load = int(not resident or not seq)
            elapsed = float(job["s"])
            app = float(job["app_s"])
            require(0 < app <= elapsed and float(job["tree_cpu_s"]) > 0, f"{label} time")
            check_row(
                job,
                {
                    "key": model,
                    "block": block,
                    "revision": rev,
                    "seq": seq,
                    "n": n,
                    "id": item,
                    "condition": condition,
                    "connections": load,
                    "uploads": load,
                    "replies": 9 if model == "dnai" else 1,
                    "rate": 1 / elapsed,
                    "rate_windows": 9 / elapsed if model == "dnai" else "",
                    "verification_ms": 1000 * (elapsed - app),
                },
                label,
            )
            witness = job["scientific_witness_sha256"]
            require(witness and witnesses.setdefault(item, witness) == witness, f"{label} witness")
            current = float(job["session_peak_commit_mib"])
            sampled = float(job["peak_commit_mib"])
            require(
                int(job["samples"]) > 0 and 0 < sampled <= current and peak <= current,
                f"{label} inconsistent committed memory",
            )
            peak = current
            if model == "dnai":
                require(bool(int(job["cache_misses"])) == (seq == 0), f"{label} cache misses")
                if resident:
                    check_row(
                        job,
                        {
                            "cache_cache_state": "verified" if seq else "cold",
                            "field_importance_hits": int(seq > 0),
                            "rgb_transform_hits": int(seq > 0),
                        },
                        label,
                    )

        totals = {k: sum(int(j[k]) for j in group) for k in ("connections", "uploads", "replies")}
        calls = totals.pop("replies")
        check_row(arms[index], dict(arm=arm, calls=calls, **totals), arm)
        require(peak <= float(arms[index]["session_peak_commit_mib"]), f"{arm} final peak")
        replies = requests[offset : offset + calls]
        for identity, digest in check_replies(arm, group, replies, resident):
            require(
                outputs.setdefault(identity, digest) == digest, f"{arm} mismatch for {identity}"
            )
        offset += calls
    require(
        offset == len(requests) and len(outputs) == 70 and len(witnesses) == 14,
        "Unexpected panel coverage",
    )


def compare_pair(a, b):
    for key in ("key", "block", "condition", "seq", "n", "id", "scientific_witness_sha256"):
        require(a[key] == b[key], f"Pair mismatch in {key} for {a['id']}")
    x, y = float(a["s"]), float(b["s"])
    return {
        "model": a["key"],
        "condition": a["condition"],
        "block": a["block"],
        "id": a["id"],
        "A": x,
        "B": y,
        "delta_s": y - x,
        "delta_pct": 100 * (y / x - 1),
        "ratio": x / y,
        "delta_cpu_s": float(b["tree_cpu_s"]) - float(a["tree_cpu_s"]),
        "delta_peak_mib": float(b["peak_commit_mib"]) - float(a["peak_commit_mib"]),
    }


def metrics(a, b):
    names = [
        "s",
        "tree_cpu_s",
        "peak_commit_mib",
        "app_s",
        "rate",
        "rate_windows",
        "replies",
        "uploads",
        "connections",
    ]
    names.extend(k for k in a[0] if k.endswith("_ms"))
    for name in names:
        if any(not row[name] for row in a + b):
            continue
        x, y = ([float(row[name]) for row in arm] for arm in (a, b))
        changes = [new - old for old, new in zip(x, y)]
        yield {
            "model": a[0]["key"],
            "condition": a[0]["condition"],
            "n": len(x),
            "metric": name,
            "A": median(x),
            "B": median(y),
            "difference": median(changes),
            "diff_min": min(changes),
            "diff_max": max(changes),
            "A_min": min(x),
            "A_max": max(x),
            "B_min": min(y),
            "B_max": max(y),
        }


def summarize(pairs, stats):
    """A/B medians describe individual arms. All deltas are within-pair B minus A."""
    by_metric = {row["metric"]: row for row in stats}
    elapsed = by_metric["s"]
    ratios = [p["ratio"] for p in pairs]
    result = {
        "model": elapsed["model"],
        "condition": elapsed["condition"],
        "n": len(pairs),
        "unit": "field" if elapsed["model"] == "dnai" else "crop",
        "A_s": elapsed["A"],
        "B_s": elapsed["B"],
        "ratio_of_medians": elapsed["A"] / elapsed["B"],
        "median_paired_ratio": median(ratios),
        "ratio_min": min(ratios),
        "ratio_max": max(ratios),
    }
    for metric, name in (("s", "s"), ("tree_cpu_s", "cpu_s"), ("peak_commit_mib", "peak_mib")):
        row = by_metric[metric]
        for rev in "AB":
            result[f"{rev}_{name}"] = row[rev]
        result[f"delta_{name}"] = row["difference"]
        result[f"delta_{name}_min"] = row["diff_min"]
        result[f"delta_{name}_max"] = row["diff_max"]
    for rate in ("rate", "rate_windows"):
        for rev in "AB":
            result[f"{rev}_{rate}"] = by_metric.get(rate, {}).get(rev, "")
    return result


def recalculate(tables):
    check_arms(tables)
    results, pairs, stats = [], [], []
    for model in PANEL:
        for condition in CONDITIONS:
            jobs = [
                r
                for r in tables["acquisitions"]
                if (r["key"], r["condition"]) == (model, condition)
            ]
            a, b = ([r for r in jobs if r["revision"] == rev] for rev in "AB")
            require(
                len(a) == len(b) == (6 if condition == "distinct" else 2),
                f"Invalid pair count for {model} {condition}",
            )
            group = [compare_pair(old, new) for old, new in zip(a, b)]
            measures = list(metrics(a, b))
            summary = summarize(group, measures)
            for name in ("connections", "uploads", "replies"):
                for rev, arm in (("A", a), ("B", b)):
                    summary[f"{rev}_{name}"] = sum(int(row[name]) for row in arm)
            results.append(summary)
            pairs.extend(group)
            stats.extend(measures)
    for name, calculated in (("paired", pairs), ("metrics", stats)):
        require(len(calculated) == len(tables[name]), f"{name}.csv row count")
        for line, (original, expected) in enumerate(zip(tables[name], calculated), start=2):
            check_row(original, expected, f"{name}.csv line {line}")
    return results


def check_summary(path, results, write=False):
    if write:
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == list(results[0]), "Unexpected summary.csv header")
        rows = list(reader)
    require(len(rows) == len(results), "Incorrect summary.csv row count")
    for line, (row, expected) in enumerate(zip(rows, results), start=2):
        require(None not in row and None not in row.values(), f"Malformed summary.csv line {line}")
        check_row(row, expected, f"summary.csv line {line}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the review CSV tables")
    parser.add_argument(
        "--write", action="store_true", help="Create summary.csv without overwriting"
    )
    args = parser.parse_args()
    try:
        results = recalculate(read_tables(args.directory))
        check_summary(args.directory / "summary.csv", results, args.write)
    except (ValueError, OSError, csv.Error) as error:
        parser.exit(1, f"Verification failed. {error}\n")
    print("Verified 20 pairs, 40 submissions, 200 recorded replies and summary.csv.")
    print("Model and condition     Median A/B times (s)   Ratio of medians   Median paired ratio")
    for row in results:
        print(
            f"{row['model']:5} {row['condition']:10} {row['A_s']:11.4f} / {row['B_s']:7.4f}"
            f"{row['ratio_of_medians']:18.4f}{row['median_paired_ratio']:21.4f}"
        )


if __name__ == "__main__":
    main()
