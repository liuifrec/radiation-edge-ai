"""Pack an authenticated campaign export, or reproduce reader tables using only Python's standard library."""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median


PROTOCOL = "d43a70678f1a4b2b51da17062133d9c78011619b0aa5f02cd43403e82b0e5f20"
MODELS = {
    "nasa-53bp1-r1-v2": "NASA R1",
    "nasa-resnet18-female@neural16": "NASA ResNet18",
    "spotiflow/general@full_int16_transport": "Spotiflow",
    "dnai-fiber-v3": "DNAi",
}
COPY = (
    "trial_id pair_id model boundary condition block period backend assigned unit status qualification completed "
    "unique_sources unique_specimen_sources neural_calls wall_s tree_cpu_core_s job_wall_s job_cpu_core_s "
    "last_verified_s verifier_wall_s verifier_cpu_core_s peak_job_commit_bytes prepared_ms_per_acquisition "
    "prepared_ms_per_call latency_n latency_p50_s latency_p95_s deadline_observed deadline_misses "
    "companion_completed companion_thread_cpu_s companion_latency_p50_s companion_latency_p95_s "
    "companion_max_backlog companion_deadline_misses retained_output_bytes trial_sha256"
).split()
EXTRA = (
    "schedule_sha256 input_sha256 references_sha256 membership_sha256 selected_cases selected_specimens "
    "companion_input_sha256 companion_membership_sha256 companion_selected_cases companion_selected_specimens "
    "inference_expected companion_expected valid_per_s cpu_s_per_valid companion_per_s interval_s deadline_s "
    "scheduled_observation_s scheduled_latency_p50_s scheduled_latency_p95_s queue_p50_s queue_p95_s "
    "max_backlog first_working_set_bytes last_working_set_bytes max_sampled_working_set_bytes error_code "
    "failure_reported_submitted failure_reported_replies energy_status"
).split()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def group(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return groups


def values(rows, field):
    result = [float(r[field]) for r in rows if r.get(field) not in ("", None)]
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f"Nonfinite value in {field}")
    return result


def quantile(v, p):
    if not v:
        return None
    v = sorted(v)
    x = (len(v) - 1) * p
    i = math.floor(x)
    return v[i] + (x - i) * (v[math.ceil(x)] - v[i])


@lru_cache(maxsize=None)
def panel(path, identity):
    if sha(path) != identity:
        raise ValueError("Selected acquisition manifest changed")
    items = read_csv(path)
    if not items or len({r["item_id"] for r in items}) != len(items):
        raise ValueError("Empty or ambiguous source membership")
    return [(r["item_id"], r.get("source_id", "")) for r in items]


def argument(row, name):
    flags = row.get("runner_args", [])
    return flags[flags.index(name) + 1] if name in flags else None


def membership(path, identity, count):
    if not count:
        return None, 0, 0
    orig = panel(Path(path), identity)
    selected = list(dict.fromkeys(orig[i % len(orig)] for i in range(count)))
    encoded = json.dumps(selected, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest(), len(selected), len({s for _, s in selected if s})


def failure(row):
    if row["status"] in ("complete", "not_run"):
        return ""
    if row["status"] in ("held_after_physical_failure", "interrupted"):
        return row["status"]
    reason = (row.get("error") or "").lower()
    if "timed_out=true" in reason:
        return "timeout"
    if "storage" in reason:
        return "storage"
    if "application exit" in reason:
        return "application_exit"
    return "contract_or_instrumentation_failure"


def pack(analysis, schedule, out):
    manifest = json.loads((analysis / "manifest.json").read_bytes())
    if (
        manifest["schema"] != "efficiency_tables_v1"
        or manifest["schedule_sha256"] != sha(schedule)
        or sha(schedule) != PROTOCOL
    ):
        raise ValueError("Expected the frozen December 2 schedule and its authenticated analysis")
    for name in ("blocks.csv", "events.csv", "companion.csv"):
        if sha(analysis / name) != manifest["files"][name]:
            raise ValueError(f"Changed {name}")
    spec = json.loads(schedule.read_bytes())
    blocks = read_csv(analysis / "blocks.csv")
    if [b["trial_id"] for b in blocks] != [r["id"] for r in spec["trials"]]:
        raise ValueError("Missing, reordered or extra scheduled arms")
    events = group(read_csv(analysis / "events.csv"), "trial_id")
    companions = group(read_csv(analysis / "companion.csv"), "trial_id")
    rows = []
    for block, arm in zip(blocks, spec["trials"]):
        if any(
            str(block[k]) != str(arm[k])
            for k in ("model", "backend", "boundary", "condition", "pair_id", "period", "block")
        ):
            raise ValueError("Mismatch between frozen arm and condensed results")
        n = arm["events"]
        one = {k: block.get(k) for k in COPY}
        alone = arm["condition"] == "companion_alone"
        has_companion = "--companion-input" in arm.get("runner_args", [])
        h, cases, specimens = membership(arm["input"], arm["input_sha256"], 0 if alone else n)
        companion_sha = argument(arm, "--companion-sha256")
        side_h, side_cases, side_specimens = membership(
            argument(arm, "--companion-input"), companion_sha, n if has_companion else 0
        )
        actual = [r for r in events[arm["id"]] if r["success"] == "True"]
        side = [r for r in companions[arm["id"]] if r["success"] == "True"]
        if block["status"] == "complete" and (
            len(actual) != (0 if alone else n) or len(side) != (n if has_companion else 0)
        ):
            raise ValueError("Event denominator differs from completed trial")
        memory = values(actual, "working_set_bytes")
        timing = values(actual, "scheduled_to_verified_s")
        queues = values(actual, "queue_s")
        transport = json.loads(block.get("physical_failure_json") or "[]")
        sent = [r["submitted"] for r in transport if r.get("submitted") is not None]
        replies = [r["reply_rows"] for r in transport if r.get("reply_rows") is not None]
        one.update(
            schedule_sha256=PROTOCOL,
            input_sha256=arm["input_sha256"],
            references_sha256=arm["reference_sha256"],
            membership_sha256=h,
            selected_cases=cases,
            selected_specimens=specimens,
            companion_input_sha256=companion_sha,
            companion_membership_sha256=side_h,
            companion_selected_cases=side_cases,
            companion_selected_specimens=side_specimens,
            inference_expected=0 if alone else n,
            companion_expected=n if has_companion else 0,
            valid_per_s=block.get("valid_per_s"),
            cpu_s_per_valid=block.get("cpu_s_per_valid"),
            companion_per_s=block.get("companion_per_s"),
            interval_s=argument(arm, "--interval-s"),
            deadline_s=argument(arm, "--deadline-s"),
            scheduled_observation_s=argument(arm, "--observation-s"),
            scheduled_latency_p50_s=quantile(timing, 0.5),
            scheduled_latency_p95_s=quantile(timing, 0.95) if len(timing) >= 20 else None,
            queue_p50_s=quantile(queues, 0.5),
            queue_p95_s=quantile(queues, 0.95) if len(queues) >= 20 else None,
            max_backlog=max(values(actual, "backlog_at_enqueue"), default=None),
            first_working_set_bytes=int(memory[0]) if memory else None,
            last_working_set_bytes=int(memory[-1]) if memory else None,
            max_sampled_working_set_bytes=int(max(memory)) if memory else None,
            error_code=failure(block),
            failure_reported_submitted=sum(sent) if sent else None,
            failure_reported_replies=sum(replies) if replies else None,
            energy_status=block["energy_status"],
        )
        rows.append(one)
    with out.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COPY + EXTRA, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def number(x):
    if x is None:
        return "—"
    if isinstance(x, int):
        return str(x)
    return f"{x:.4g}"


def mdtable(headers, rows):
    def line(r):
        return "| " + " | ".join(str(v) for v in r) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(r) for r in rows)])


def med(rows, field):
    v = values(rows, field)
    return median(v) if v else None


def paired(rows, metric):
    results = []
    for arms in group(rows, "pair_id").values():
        if len(arms) != 2 or {a["backend"] for a in arms} != {"cpu", "kl720"}:
            raise ValueError("Invalid paired-block membership in public table")
        a = {r["backend"]: r for r in arms}
        if all(
            r["status"] == "complete" and r["qualification"] == "contract_valid" and r[metric]
            for r in arms
        ):
            cpu, device = (float(a[k][metric]) for k in ("cpu", "kl720"))
            if cpu <= 0:
                raise ValueError("Nonpositive CPU comparator")
            results.append((cpu, device, device / cpu, device - cpu))
    return results


def coverage(n):
    for k in range((n + 1) // 2, 0, -1):
        prob = 1 - 2 * sum(math.comb(n, j) for j in range(k)) / 2**n
        if prob >= 0.95:
            return k, prob
    return None, None


def interval(v):
    if not v:
        return "—"
    x = sorted(v)
    k, prob = coverage(len(x))
    if k is None:
        return f"{number(x[0])} to {number(x[-1])} (range)"
    return f"{number(x[k - 1])} to {number(x[-k])} ({100 * prob:.2f}%)"


def totals(rows, field):
    return round(sum(values(rows, field)))


def count(row, field):
    return int(row.get(field) or 0)


def report(path):
    data = read_csv(path)
    if (
        not data
        or set(data[0]) != set(COPY + EXTRA)
        or {r["schedule_sha256"] for r in data} != {PROTOCOL}
    ):
        raise ValueError("Unrecognized public block table or different frozen schedule")
    if len(data) != 213 or len({r["trial_id"] for r in data}) != len(data):
        raise ValueError("Expected one row per each of the 213 distinct scheduled arms")
    for r in data:
        if r["energy_status"] != "unmeasured" or r["model"] not in MODELS:
            raise ValueError("Unexpected arm metadata")
        if r["qualification"] == "contract_valid" and r["status"] == "complete":
            n = count(r, "completed")
            if (
                n <= 0
                or n != count(r, "inference_expected")
                or not math.isclose(float(r["valid_per_s"]), n / float(r["wall_s"]), rel_tol=1e-10)
                or not math.isclose(
                    float(r["cpu_s_per_valid"]), float(r["tree_cpu_core_s"]) / n, rel_tol=1e-10
                )
            ):
                raise ValueError("Public co-primary endpoint differs from underlying counters")
    strata = defaultdict(list)
    for r in data:
        strata[(r["model"], r["boundary"], r["condition"], int(r["assigned"]))].append(r)
    primary, engineering, scaling, offload, soaks = [], [], [], [], []
    observed_sizes = defaultdict(list)
    service = {
        "companion_alone",
        "inference_alone",
        "inference_plus_companion",
        "sustained_plus_companion",
    }
    for (model, boundary, cond, size), grp in sorted(strata.items()):
        label = MODELS[model]
        if cond == "primary":
            for measure, unit in (("valid_per_s", "valid/s"), ("cpu_s_per_valid", "core-s/valid")):
                obs = paired(grp, measure)
                a, b, ratio, diff = zip(*obs) if obs else ([], [], [], [])
                primary.append(
                    [
                        label,
                        boundary,
                        size,
                        unit,
                        f"{len(obs)}/{len(grp) // 2}",
                        number(quantile(a, 0.5)),
                        number(quantile(b, 0.5)),
                        number(quantile(ratio, 0.5)),
                        interval(ratio),
                        number(quantile(diff, 0.5)),
                        interval(diff),
                        f"{sum(d > 0 for d in diff)}/{sum(d == 0 for d in diff)}/{sum(d < 0 for d in diff)}",
                    ]
                )
            for backend, arms in sorted(group(grp, "backend").items()):
                valid = [
                    r
                    for r in arms
                    if r["status"] == "complete" and r["qualification"] == "contract_valid"
                ]
                peak = med(valid, "peak_job_commit_bytes")
                engineering.append(
                    [
                        label,
                        boundary,
                        backend,
                        f"{totals(arms, 'completed')}/{totals(arms, 'inference_expected')}",
                        number(med(valid, "wall_s")),
                        number(med(valid, "job_wall_s")),
                        number(med(valid, "tree_cpu_core_s")),
                        number(med(valid, "job_cpu_core_s")),
                        number(peak / 2**20 if peak else None),
                        number(med(valid, "prepared_ms_per_acquisition")),
                        number(med(valid, "prepared_ms_per_call")),
                    ]
                )
        if cond not in service:
            obs = paired(grp, "valid_per_s")
            ratios = [p[2] for p in obs]
            ratio = quantile(ratios, 0.5)
            scaling.append([label, boundary, size, cond, len(obs), number(ratio), interval(ratios)])
            observed_sizes[label, boundary].append((size, ratio))
        if cond in service:
            for backend, arms in sorted(group(grp, "backend").items()):
                good = [r for r in arms if r["status"] == "complete"]
                offload.append(
                    [
                        cond,
                        backend,
                        len(good),
                        f"{totals(arms, 'completed')}/{totals(arms, 'inference_expected')}",
                        f"{totals(arms, 'companion_completed')}/{totals(arms, 'companion_expected')}",
                        number(med(good, "valid_per_s")),
                        number(med(good, "companion_per_s")),
                        number(med(good, "tree_cpu_core_s")),
                        number(med(good, "companion_thread_cpu_s")),
                        number(med(good, "scheduled_latency_p95_s")),
                        number(med(good, "companion_latency_p95_s")),
                        f"{totals(arms, 'deadline_misses')}/{totals(arms, 'deadline_observed')}",
                        f"{totals(arms, 'companion_deadline_misses')}/{totals(arms, 'companion_completed')}",
                    ]
                )
                if cond == "sustained_plus_companion":
                    for r in arms:

                        def mib(field):
                            return number(int(r[field]) / 2**20 if r[field] else None)

                        soaks.append(
                            [
                                r["block"],
                                backend,
                                r["status"],
                                r["completed"],
                                number(float(r["wall_s"])) if r["wall_s"] else "—",
                                number(float(r["last_verified_s"]))
                                if r["last_verified_s"]
                                else "—",
                                number(float(r["tree_cpu_core_s"]))
                                if r["tree_cpu_core_s"]
                                else "—",
                                number(float(r["queue_p95_s"])) if r["queue_p95_s"] else "—",
                                r["max_backlog"] or "—",
                                mib("first_working_set_bytes"),
                                mib("last_working_set_bytes"),
                                mib("max_sampled_working_set_bytes"),
                                mib("peak_job_commit_bytes"),
                            ]
                        )
    crossovers = []
    for (label, boundary), measurements in sorted(observed_sizes.items()):
        ordered = sorted(measurements)
        observed = []
        for (size_a, a), (size_b, b) in zip(ordered, ordered[1:]):
            if a is not None and b is not None and (a - 1) * (b - 1) < 0:
                observed.append(f"{size_a} to {size_b}")
        ties = [str(s) for s, r in ordered if r == 1]
        description = (
            ", ".join(observed) if observed else "No reversal between available adjacent sizes"
        )
        if ties:
            description += ". Equal observed median rates at size " + ", ".join(ties)
        crossovers.append(
            [
                label,
                boundary,
                ", ".join(str(s) for s, r in ordered if r is not None) or "—",
                description,
            ]
        )
    status = Counter((r["status"], r["error_code"] or "—") for r in data)
    return (
        "\n\n".join(
            [
                "# KL720 microscopy performance and host resource measurements",
                f"Frozen schedule `{PROTOCOL}`. Public block table SHA256 `{sha(path)}`. Energy was unmeasured.",
                "## Paired primary outcomes",
                "Each technical block contributes one CPU–KL720 pair. Ratios divide KL720 by CPU. Differences subtract CPU from KL720. Intervals use exact sign-based order statistics when a finite interval achieves at least 95% coverage. Small groups show their observed range. Sign counts give positive, tied and negative paired differences.",
                mdtable(
                    (
                        "Route",
                        "Boundary",
                        "Size",
                        "Outcome",
                        "Pairs",
                        "CPU median",
                        "KL720 median",
                        "Median ratio",
                        "Ratio interval",
                        "Median difference",
                        "Difference interval",
                        "Signs +/=/-",
                    ),
                    primary,
                ),
                "## Primary acquisition and process boundaries",
                "Values are arm medians across completed trials, except counts. Fresh qualified wall and CPU include the common independent verifier. Resident wall and CPU span service after model initialization. Job wall, job CPU and peak committed memory cover the whole launched process tree. Prepared CPU time measures the forward call and prepared KL720 time measures PLUS send through receive. DNAi uses nine calls per field. NASA and Spotiflow use one call per crop.",
                mdtable(
                    (
                        "Route",
                        "Boundary",
                        "Backend",
                        "Valid/assigned",
                        "Qualified wall s",
                        "Job wall s",
                        "Qualified core-s",
                        "Job core-s",
                        "Peak job commit MiB",
                        "Prepared ms/acquisition",
                        "Prepared ms/call",
                    ),
                    engineering,
                ),
                "## Measured workload sizes",
                "Each ratio uses within-block valid acquisitions/s at the specified workload size. Values above one favor KL720 throughput. Compare sizes within one route and boundary. Only the measured sizes support a crossover assessment.",
                mdtable(
                    (
                        "Route",
                        "Boundary",
                        "Size",
                        "Condition",
                        "Paired blocks",
                        "Median rate ratio",
                        "Interval or range",
                    ),
                    scaling,
                ),
                mdtable(
                    (
                        "Route",
                        "Boundary",
                        "Observed sizes",
                        "Change in direction of median paired rate ratio",
                    ),
                    crossovers,
                ),
                "## Spotiflow and concurrent TIFF processing",
                "Rates use the observed service window. Latency values are medians of block-specific 95th percentiles from scheduled availability, with at least 20 observed events per block. Companion thread CPU is part of whole-job service CPU. The standalone companion runs on the host.",
                mdtable(
                    (
                        "Condition",
                        "Backend",
                        "Complete arms",
                        "Inference valid/expected",
                        "Previews valid/expected",
                        "Inference/s",
                        "Previews/s",
                        "Tree core-s",
                        "Companion thread core-s",
                        "Inference p95 s",
                        "Preview p95 s",
                        "Inference missed/observed",
                        "Preview missed/observed",
                    ),
                    offload,
                ),
                "## Individual sustained sessions",
                "Each engineering scenario scheduled 60 crops and 60 preview tasks over 1,200 s. Working sets were sampled at verified acquisitions and can count shared pages more than once. Job commit records the launch-to-exit high-water mark. The final verified time measures availability of the last inference result.",
                mdtable(
                    (
                        "Block",
                        "Backend",
                        "Status",
                        "Crops",
                        "Service wall s",
                        "Last verified s",
                        "Tree core-s",
                        "Queue p95 s",
                        "Max enqueue backlog",
                        "First working set MiB",
                        "Last working set MiB",
                        "Max sampled MiB",
                        "Peak job commit MiB",
                    ),
                    soaks,
                ),
                "## All scheduled arms",
                mdtable(
                    ("Disposition", "Failure category", "Arms"),
                    [(s, e, n) for (s, e), n in sorted(status.items())],
                ),
            ]
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    pack_cmd = sub.add_parser(
        "pack", help="Condense sealed normalized author tables into a public CSV"
    )
    for arg in ("analysis", "schedule", "out"):
        pack_cmd.add_argument("--" + arg, type=Path, required=True)
    reader = sub.add_parser("report", help="Regenerate the numerical Markdown digest on any host")
    reader.add_argument("--blocks", type=Path, required=True)
    reader.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.analysis, args.schedule, args.out)
    else:
        result = report(args.blocks)
        if args.out:
            with args.out.open("x", encoding="utf8", newline="\n") as stream:
                stream.write(result)
        else:
            sys.stdout.reconfigure(encoding="utf8")
            sys.stdout.write(result)


if __name__ == "__main__":
    main()
