"""Summarize the frozen schedule, counting independent technical blocks as replicates."""

import csv
import json
import math
from collections import defaultdict
from statistics import median

from run_efficiency_trial import digest, load


def quantile(values, p):
    if not values:
        return None
    data = sorted(values)
    index = (len(data) - 1) * p
    a, b = math.floor(index), math.ceil(index)
    return data[a] + (index - a) * (data[b] - data[a])


def median_interval(values):
    """Central nonparametric median interval, choosing the narrowest with >=95% coverage."""
    ordered = sorted(values)
    n = len(ordered)
    for k in range((n + 1) // 2, 0, -1):
        coverage = 1 - 2 * sum(math.comb(n, j) for j in range(k)) / 2**n
        if coverage >= 0.95:
            return {
                "interval_low": ordered[k - 1],
                "interval_high": ordered[n - k],
                "interval_coverage": coverage,
                "interval_method": "exact paired-block sign interval",
            }
    return {
        "interval_low": None,
        "interval_high": None,
        "interval_coverage": None,
        "interval_method": "descriptive range only; insufficient blocks for finite 95% sign interval",
    }


def table(path, rows, default_headers):
    fields = list(dict.fromkeys([*default_headers, *(key for row in rows for key in row)]))
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def checked(path, expected):
    if not expected or digest(path) != expected:
        raise ValueError(f"Unbound or changed measurement record {path}")


def journal(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def common(row):
    condition = row.get("condition", "standard")
    pair = row.get(
        "pair_id", f"{row['model']}/{row['boundary']}/{condition}/{row['events']}/{row['block']}"
    )
    return {
        "trial_id": row["id"],
        "pair_id": pair,
        "model": row["model"],
        "boundary": row["boundary"],
        "condition": condition,
        "block": row["block"],
        "period": row["period"],
        "backend": row["backend"],
        "assigned": row["events"],
        "unit": "field" if row["model"] == "dnai-fiber-v3" else "crop",
    }


def read_events(base, trial, product, events, companions):
    if trial.get("companion"):
        path = product / "companion/events.jsonl"
        checked(path, trial["companion"]["journal_sha256"])
        for e in journal(path):
            companions.append(
                {
                    **base,
                    **{
                        k: e.get(k)
                        for k in (
                            "event_id",
                            "source_id",
                            "success",
                            "scheduled_ns",
                            "start_ns",
                            "verified_ns",
                            "latency_s",
                            "deadline_missed",
                            "backlog_at_start",
                            "preview_sha256",
                        )
                    },
                }
            )
    if trial.get("workload") == "companion_only":
        return
    if base["boundary"] == "fresh":
        for i, e in enumerate(trial.get("verification", [])):
            stages = trial["stage_measurements"][i]["stage_ms"]
            prepared = stages.get(
                "send_receive_ms", stages.get("backend_ms", stages.get("neural_ms"))
            )
            events.append(
                {
                    **base,
                    "event_id": e["event_id"],
                    "source_id": e["source_id"],
                    "specimen_source_id": e["specimen_source_id"],
                    "success": True,
                    "neural_calls": e["neural_calls"],
                    "prepared_ms": prepared,
                    "stages_json": json.dumps(stages, sort_keys=True),
                }
            )
        return
    if not trial.get("event_journal_sha256"):
        return
    path = product / "events.jsonl"
    checked(path, trial["event_journal_sha256"])
    for e in journal(path):
        entry = {
            **base,
            **{
                k: e.get(k)
                for k in (
                    "event_id",
                    "source_id",
                    "success",
                    "neural_calls",
                    "scheduled_ns",
                    "simulated_arrival_ns",
                    "ready_ns",
                    "start_ns",
                    "verified_ns",
                    "verified_utc",
                    "latency_s",
                    "scheduled_to_verified_s",
                    "deadline_missed",
                    "arrival_deadline_missed",
                )
            },
        }
        if e.get("success"):
            path = (product / e["receipt"]).resolve(strict=True)
            if product not in path.parents:
                raise ValueError("Unsafe event receipt path")
            checked(path, e["receipt_sha256"])
            raw = load(path)
            stage = "cpu_forward_ms" if base["backend"] == "cpu" else "send_receive_ms"
            entry.update(
                prepared_ms=sum(r[stage] for r in raw["transport"]),
                queue_s=(e["start_ns"] - e["ready_ns"]) / 1e9,
                backlog_at_enqueue=raw["backlog_at_enqueue"],
                specimen_source_id=raw.get("specimen_source_id"),
                full_witness=raw["full_witness"],
                stages_json=json.dumps(e["stages_ms"], sort_keys=True),
                working_set_bytes=e.get("resources", {}).get("summed_working_set_bytes"),
            )
        events.append(entry)


def collect(spec, seal, root):
    blocks, events, companions, memory = [], [], [], []
    for row in spec["trials"]:
        base = common(row)
        block = {
            **base,
            "status": "not_run",
            "qualification": None,
            "completed": 0,
            "energy_status": "unmeasured",
        }
        blocks.append(block)
        finished = root / "coordinator" / (row["id"] + ".finished.json")
        if not finished.is_file():
            continue
        done = load(finished)
        if done["schedule_sha256"] != seal or done["trial_id"] != row["id"]:
            raise ValueError("Ledger identity differs")
        block.update(status=done["status"], charged_s=done["charged_s"], error=done.get("error"))
        if not done.get("trial_sha256"):
            continue
        folder = (root / row["out"]).resolve()
        tr = folder / "trial.json"
        checked(tr, done["trial_sha256"])
        t = load(tr)
        if (
            any(
                t.get(k) != row[k]
                for k in ("model", "backend", "boundary", "input_sha256", "reference_sha256")
            )
            or t["assigned"] != base["assigned"]
        ):
            raise ValueError("Sealed trial membership or scope differs")
        product = folder / "product"
        if t.get("product_receipt_sha256"):
            checked(product / "receipt.json", t["product_receipt_sha256"])
        r = t.get("resources", {})
        failure = t.get("failure_evidence", {})
        if failure:
            block.update(
                application_completed_reported=failure.get("application", {}).get("completed"),
                failure_audit_error=t.get("failure_audit_error"),
                physical_failure_json=json.dumps(failure.get("transport", [])),
                application_failures_json=json.dumps(failure.get("application", {})),
            )
            for e in failure.get("verified_prefix", []):
                events.append({**base, **e, "success": True, "partial_session": True})
            for e in failure.get("errors", []):
                events.append({**base, **e, "success": False, "partial_session": True})
        block.update(
            qualification=t.get("qualification"),
            completed=t.get("completed", 0),
            error=t.get("error", block["error"]),
            wall_s=t.get("wall_s"),
            tree_cpu_core_s=t.get("tree_cpu_core_s"),
            job_wall_s=r.get("wall_s"),
            job_cpu_core_s=r.get("tree_cpu_core_s"),
            verifier_wall_s=t.get("verifier_wall_s"),
            verifier_cpu_core_s=t.get("verifier_cpu_core_s"),
            last_verified_s=t.get("last_verified_s"),
            retained_output_bytes=t.get("retained_output_bytes"),
            peak_job_commit_bytes=r.get("peak_job_commit_bytes"),
            process_count=r.get("process_count"),
            unique_sources=t.get("unique_sources"),
            trial_sha256=done["trial_sha256"],
        )
        for obs in r.get("trend", []):
            memory.append(
                {
                    **base,
                    **obs,
                    "since_launch_s": (obs["monotonic_ns"] - r["start_monotonic_ns"]) / 1e9,
                }
            )
        i, j = len(events), len(companions)
        read_events(base, t, product, events, companions)
        own, side = events[i:], companions[j:]
        if t.get("qualification") == "contract_valid" and block["status"] == "complete":
            if not block["wall_s"] or len(own) != t["assigned"] or t["completed"] != t["assigned"]:
                raise ValueError("Invalid contract-valid denominator")
            block.update(
                valid_per_s=t["completed"] / t["wall_s"],
                cpu_s_per_valid=t["tree_cpu_core_s"] / t["completed"],
                unique_specimen_sources=len(
                    {e["specimen_source_id"] for e in own if e.get("specimen_source_id")}
                ),
                neural_calls=sum(e["neural_calls"] for e in own),
            )
            durations = [e["prepared_ms"] for e in own if e.get("prepared_ms") is not None]
            if len(durations) == len(own):
                block.update(
                    prepared_ms_per_acquisition=sum(durations) / len(own),
                    prepared_ms_per_call=sum(durations) / block["neural_calls"],
                )
        latency = [e["latency_s"] for e in own if e.get("latency_s") is not None]
        if latency:
            block.update(
                latency_n=len(latency),
                latency_p50_s=median(latency),
                latency_p95_s=quantile(latency, 0.95) if len(latency) >= 20 else None,
            )
        misses = [e["deadline_missed"] for e in own if e.get("deadline_missed") is not None]
        if misses:
            block.update(deadline_observed=len(misses), deadline_misses=sum(misses))
        if side:
            span = t["wall_s"]
            block.update(
                companion_assigned=base["assigned"],
                companion_completed=len(side),
                companion_per_s=len(side) / span,
                companion_thread_cpu_s=t["companion"]["thread_cpu_s"],
                companion_latency_p50_s=median(e["latency_s"] for e in side),
                companion_latency_p95_s=quantile([e["latency_s"] for e in side], 0.95)
                if len(side) >= 20
                else None,
                companion_deadline_misses=sum(e["deadline_missed"] is True for e in side),
                companion_max_backlog=max(e["backlog_at_start"] for e in side),
            )
            if t.get("workload") == "companion_only":
                block.update(
                    assigned_inference=0, companion_cpu_s_per_valid=t["tree_cpu_core_s"] / len(side)
                )
    return blocks, events, companions, memory


METRICS = ("valid_per_s", "cpu_s_per_valid", "prepared_ms_per_acquisition", "companion_per_s")


def pair_results(blocks):
    by_pair = defaultdict(dict)
    for b in blocks:
        if b["condition"] == "companion_alone":
            continue  # A single host workload has no CPU/KL720 paired inference contrast.
        group = by_pair[b["pair_id"]]
        if b["backend"] in group:
            raise ValueError("Duplicate backend in same paired block")
        group[b["backend"]] = b
    pairs = []
    for name, group in by_pair.items():
        source = next(iter(group.values()))
        pair = {
            k: source[k] for k in ("model", "boundary", "condition", "block", "assigned", "unit")
        }
        pair["pair_id"] = name
        for backend, b in group.items():
            if any(
                b[k] != pair[k]
                for k in ("model", "boundary", "condition", "block", "assigned", "unit")
            ):
                raise ValueError("Different workloads assigned to the same pair")
            pair.update(
                {
                    backend + "_id": b["trial_id"],
                    backend + "_period": b["period"],
                    backend + "_status": b["status"],
                    backend + "_qualification": b.get("qualification"),
                }
            )
        for m in METRICS:
            c = group.get("cpu", {}).get(m)
            k = group.get("kl720", {}).get(m)
            if c is not None and k is not None:
                pair.update(
                    {
                        m + "_cpu": c,
                        m + "_kl720": k,
                        m + "_delta": k - c,
                        m + "_ratio": k / c if c > 0 else None,
                    }
                )
        pairs.append(pair)
    return pairs


def summaries(pairs):
    groups = defaultdict(list)
    keys = ("model", "boundary", "condition", "assigned", "unit")
    for p in pairs:
        groups[tuple(p[k] for k in keys)].append(p)
    out = []
    for group, rows in groups.items():
        for m in METRICS:
            good = [p for p in rows if p.get(m + "_delta") is not None]
            signed = [p[m + "_delta"] for p in good]
            for statistic in ("delta", "ratio"):
                values = [
                    p[m + "_" + statistic] for p in good if p[m + "_" + statistic] is not None
                ]
                out.append(
                    {
                        **dict(zip(keys, group)),
                        "measure": m,
                        "effect": statistic,
                        "intended_blocks": len(rows),
                        "n_pairs": len(values),
                        "cpu_median": median(p[m + "_cpu"] for p in good) if good else None,
                        "kl720_median": median(p[m + "_kl720"] for p in good) if good else None,
                        "median": median(values) if values else None,
                        "minimum": min(values, default=None),
                        "maximum": max(values, default=None),
                        "negative_differences": sum(d < 0 for d in signed),
                        "positive_differences": sum(d > 0 for d in signed),
                        "tied_differences": sum(d == 0 for d in signed),
                        **median_interval(values),
                    }
                )
    return out


def analyze(spec, seal, root, out):
    blocks, events, companions, memory = collect(spec, seal, root)
    pairs = pair_results(blocks)
    out.mkdir(parents=True, exist_ok=False)
    tables = (
        (
            "blocks",
            blocks,
            [
                "trial_id",
                "pair_id",
                "model",
                "boundary",
                "condition",
                "period",
                "assigned",
                "completed",
            ],
        ),
        ("pairs", pairs, ["pair_id", "block"]),
        ("summary", summaries(pairs), ["model", "boundary", "condition", "measure", "effect"]),
        ("events", events, ["trial_id", "event_id", "source_id", "success"]),
        ("companion", companions, ["trial_id", "event_id", "source_id", "success"]),
        ("memory", memory, ["trial_id", "since_launch_s", "peak_job_commit_bytes_to_date"]),
    )
    for name, rows, keys in tables:
        table(out / (name + ".csv"), rows, keys)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "efficiency_tables_v1",
                "schedule_sha256": seal,
                "files": {name + ".csv": digest(out / (name + ".csv")) for name, _, _ in tables},
            },
            indent=2,
        ),
        encoding="utf8",
    )
