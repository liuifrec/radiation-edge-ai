"""Summarize the frozen six-block DNAi resident comparison from the public arm table."""

import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import median

FIRST = ("cpu", "kl720", "cpu", "cpu", "kl720", "kl720", "cpu")


def summarize(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 14:
        raise ValueError("Expected two qualifications and twelve timing arms")
    paired = {}
    charged = []
    for index, row in enumerate(rows):
        block, within = divmod(index, 2)
        backend = FIRST[block] if within == 0 else ("kl720" if FIRST[block] == "cpu" else "cpu")
        condition = "sensitivity" if block else "qualification"
        n = 2 if block else 1
        arm = f"{condition}-{block:02d}-{within + 1}-{backend}"
        if (
            row["arm"],
            row["condition"],
            row["backend"],
            int(row["block"]),
            int(row["period"]),
        ) != (arm, condition, backend, block, within + 1):
            raise ValueError(f"Assignment differs at {index}")
        if [
            int(row[k])
            for k in ("assigned", "completed", "neural_windows", "model_loads", "physical_uploads")
        ] != [n, n, 9 * n, 1, int(backend == "kl720")]:
            raise ValueError(f"Incomplete or incorrectly charged arm: {arm}")
        if not re.fullmatch("[0-9a-f]{64}", row["trial_sha256"]):
            raise ValueError(f"Missing trial digest: {arm}")
        wall, core, peak, elapsed = (
            float(row[k])
            for k in ("wall_s", "tree_cpu_core_s", "peak_committed_bytes", "charged_s")
        )
        if not all(math.isfinite(v) and v > 0 for v in (wall, core, peak, elapsed)):
            raise ValueError(f"Invalid resource counter: {arm}")
        if not (
            math.isclose(float(row["fields_per_s"]), n / wall, rel_tol=1e-12)
            and math.isclose(float(row["core_s_per_field"]), core / n, rel_tol=1e-12)
        ):
            raise ValueError(f"Derived metric differs: {arm}")
        if backend == "kl720":
            charged.append(elapsed)
        if block:
            paired.setdefault(block, {})[backend] = {
                "fields_per_s": n / wall,
                "core_s_per_field": core / n,
                "peak_job_commit_MiB": peak / (1024**2),
            }
    summary = {}
    for metric in ("fields_per_s", "core_s_per_field", "peak_job_commit_MiB"):
        cpu = [b["cpu"][metric] for b in paired.values()]
        kl = [b["kl720"][metric] for b in paired.values()]
        ratio = [k / c for k, c in zip(kl, cpu)]
        delta = [k - c for k, c in zip(kl, cpu)]
        summary[metric] = {
            "cpu_median": median(cpu),
            "kl720_median": median(kl),
            "paired_ratio": median(ratio),
            "ratio_interval": [min(ratio), max(ratio)],
            "paired_difference": median(delta),
            "difference_interval": [min(delta), max(delta)],
            "signs_positive_tied_negative": [
                sum(x > 0 for x in delta),
                sum(x == 0 for x in delta),
                sum(x < 0 for x in delta),
            ],
        }
    return {
        "qualification_arms": 2,
        "timing_pairs": len(paired),
        "completed_fields": len(rows) * 2 - 2,
        "additional_uploads": len(charged),
        "physical_windows": sum(int(r["neural_windows"]) for r in rows if r["backend"] == "kl720"),
        "physical_arm_charge_s": sum(charged),
        "all_arm_charge_s": sum(float(r["charged_s"]) for r in rows),
        "time_interval_coverage": 1 - 2 * (0.5 ** len(paired)),
        "outcomes": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    print(json.dumps(summarize(parser.parse_args().table), indent=2))
