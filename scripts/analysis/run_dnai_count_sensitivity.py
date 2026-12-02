"""Run or independently recheck the separately sealed DNAi identity/count sensitivity arms."""

import argparse
import csv
import json
from pathlib import Path

import efficiency_campaign as campaign
from run_efficiency_trial import digest, load

DNAI = "dnai-fiber-v3"


def require(check, message):
    if not check:
        raise ValueError(message)


def verify_arm(spec, row, root, seal):
    ledger = root / "coordinator" / (row["id"] + ".finished.json")
    done = campaign.previous(ledger, row, root, seal)
    require(
        done["status"] == "complete", f"Stop at {row['id']}: {done['status']} {done.get('error')}"
    )
    folder = root / row["out"]
    trial = load(folder / "trial.json")
    n = row["events"]
    require(
        trial["status"] == "complete"
        and trial["qualification"] == "contract_valid"
        and trial["completed"] == n,
        "Incomplete or unqualified trial",
    )
    product = folder / "product"
    require(
        digest(product / "receipt.json") == trial["product_receipt_sha256"],
        "Product receipt changed",
    )
    result = load(product / "receipt.json")
    (attempt,) = result["attempts"]
    identity = attempt["identity"]
    uploads = 0
    if row["backend"] == "kl720":
        physical = product / "attempts/000/transport/receipt.json"
        require(digest(physical) == attempt["physical_receipt_sha256"], "Physical receipt changed")
        receipt = load(physical)
        require(
            receipt["status"] == "complete"
            and receipt["physical_execution"]
            and receipt["system"] == spec["required_system"]
            and receipt["device"]["kn_number"] == spec["required_system"]["kn_number"]
            and receipt["device"]["usb_port_id"] == spec["port"]
            and receipt["runtime"] == "3.2.0"
            and receipt["nef_sha256"] == spec["nef_sha256"]
            and receipt["model_uploads"] == 1
            and receipt["submitted"] == receipt["received"] == 9 * n,
            "Physical identity, load count or window counter differs",
        )
        uploads = receipt["model_uploads"]
    else:
        # The runtime adds its local graph filename to the frozen settings.
        # Its content identity is already a required field of cpu_identity.
        expected = spec["cpu_identity"]
        require(
            set(identity) == set(expected) | {"graph"}
            and all(identity[key] == value for key, value in expected.items())
            and digest(Path(identity["graph"])) == expected["graph_sha256"],
            "Restricted CPU settings or graph content changed",
        )
    require(
        attempt["model_loads"] == 1 and attempt["model_uploads"] == uploads,
        "Model lifetime differs",
    )
    require(
        digest(product / "events.jsonl") == trial["event_journal_sha256"], "Event journal changed"
    )
    with (product / "events.jsonl").open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream]
    require(len(events) == n, "Unexpected event count")
    expected_fibers = spec["qualified_fiber_sha256"][row["backend"]]
    for ordinal, event in enumerate(events):
        require(
            event["event_id"] == f"event-{ordinal:06d}"
            and event["source_id"] == "train_V0_1135"
            and event["success"]
            and event["neural_calls"] == 9,
            "Invalid field delivery",
        )
        case_path = product / event["receipt"]
        require(digest(case_path) == event["receipt_sha256"], "Case receipt changed")
        case = load(case_path)
        require(
            case["witness"]["measurements"] == {"valid_fibers": 11, "windows": 9}
            and case["witness"]["files"]["fibers.csv"] == expected_fibers
            and digest(case_path.parent / "fibers.csv") == expected_fibers,
            "Valid fiber membership differs from the assessed scientific endpoint",
        )
    return {
        "arm": row["id"],
        "condition": row["condition"],
        "block": row["block"],
        "period": row["period"],
        "backend": row["backend"],
        "assigned": n,
        "completed": n,
        "neural_windows": 9 * n,
        "model_loads": 1,
        "physical_uploads": uploads,
        "wall_s": trial["wall_s"],
        "tree_cpu_core_s": trial["tree_cpu_core_s"],
        "fields_per_s": n / trial["wall_s"],
        "core_s_per_field": trial["tree_cpu_core_s"] / n,
        "peak_committed_bytes": trial["resources"]["peak_job_commit_bytes"],
        "charged_s": done["charged_s"],
        "trial_sha256": done["trial_sha256"],
    }


def inspect(spec, root):
    rows = spec["trials"]
    require(
        len(rows) == 14
        and spec["max_elapsed_s"] <= 3600
        and all(
            r["model"] == DNAI and r["boundary"] == "resident" and 0 < r["timeout_s"] <= 180
            for r in rows
        ),
        "Outside bounded sensitivity design",
    )
    require(
        [r["backend"] for r in rows[:2]] == ["cpu", "kl720"]
        and all(r["events"] == 1 and r["condition"] == "qualification" for r in rows[:2]),
        "Expected two one-field standalone qualifications",
    )
    for block in range(1, 7):
        pair = rows[block * 2 : block * 2 + 2]
        require(
            {r["backend"] for r in pair} == {"cpu", "kl720"}
            and all(
                r["events"] == 2 and r["block"] == block and r["condition"] == "sensitivity"
                for r in pair
            ),
            "Unpaired or oversized timing assignment",
        )
    require(sum(r["backend"] == "cpu" for r in rows[2::2]) == 3, "Unbalanced period order")
    for name, expected in spec["admission_file_sha256"].items():
        require(digest(Path(name)) == expected, f"Endpoint admission evidence changed: {name}")
    with Path(spec["endpoint_scores"]).open(encoding="utf-8-sig", newline="") as stream:
        evidence = {r["candidate"]: r for r in csv.DictReader(stream)}
    require(
        set(evidence) == {"restricted_cpu_recreated", "kl720_archived"},
        "Missing endpoint comparator",
    )
    for item in evidence.values():
        require(
            item["field"] == "train_V0_1135"
            and int(item["reference_valid"])
            == int(item["candidate_valid"])
            == int(item["valid_matched"])
            == 11
            and int(item["valid_reference_only"]) == 0
            and int(item["valid_candidate_only"]) == 0
            and float(item["min_valid_matched_iou"]) >= 0.5,
            "The common valid-fiber endpoint failed admission",
        )
    for r in rows:
        require(
            digest(Path(r["input"])) == r["input_sha256"]
            and digest(Path(r["references"])) == r["reference_sha256"],
            "Frozen trial inputs changed",
        )
        require(
            r["runner_args"] == (["--dnai-limited-threads"] if r["backend"] == "cpu" else []),
            "Unexpected runner options",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument(
        "--execute", action="store_true", help="Launch eligible, previously unstarted trials"
    )
    parser.add_argument("--out", type=Path, help="New CSV of audited receipts")
    args = parser.parse_args()
    root = args.schedule.resolve(strict=True).parent
    spec = campaign.schedule(args.schedule, args.sha256, root)
    inspect(spec, root)
    audited = []
    for row in spec["trials"]:
        ledger = root / "coordinator" / (row["id"] + ".finished.json")
        if not ledger.exists():
            require(args.execute, f"No completed receipt at {row['id']}")
            rc = campaign.run(spec, args.sha256, root, max_trials=1)
            require(rc == 0 and ledger.exists(), f"Stopped before completing {row['id']}")
        audited.append(verify_arm(spec, row, root, args.sha256))
        print(f"Verified {row['id']}: {row['events']} field(s)", flush=True)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=audited[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(audited)


if __name__ == "__main__":
    main()
