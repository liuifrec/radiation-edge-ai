"""Build portable, numerical main-figure inputs from the authenticated project archives."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MILESTONE = "milestones/resnet18_four_model_20261130"
DEC2 = "scratch/efficiency_lssr_20261202"
RESP = "scratch/platform_research_20261130_v1/nasa_response_figure"
MISSION = "scratch/mission_platform_v2/mission"
MODELS = ("r1", "dnai_v3", "spotiflow_general", "resnet18_neural16")


def dump(path, value):
    with path.open("w", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def csvfile(folder, name, items):
    with (folder / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def select(row, keys):
    return {k: row[k] for k in keys.split()}


class Archive:
    def __init__(self, root):
        self.root = root
        self.bindings = {}

    def raw(self, name, stamp, *, repo=False):
        base = REPO if repo else self.root
        data = (base / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != stamp:
            raise ValueError(f"Source identity differs: {name}")
        self.bindings[("repository/" if repo else "archive/") + name] = stamp
        return data

    def json(self, name, stamp):
        return json.loads(self.raw(name, stamp))


def collect(arc, out):
    out.mkdir(parents=True, exist_ok=False)
    points, counts = [], []
    spot_identity = {}
    for backend, directory, receipt_hash, first_folder in (
        (
            "CPU",
            "scratch/platform_research_20261130_v1/spotiflow/onnx",
            "d18a822f7a93d1b0cae479acadac3322a9b60a3fb08528ebee5515c74e88a0b2",
            "items/00000",
        ),
        (
            "KL720",
            "research_runs/1932a5de73e54eed9435ea3606eade43",
            "2ff85e133d793ed940087e7d6acdb3eca443a9bd4e65f45ff900eecdca8f8257",
            "case-00000",
        ),
    ):
        rec = arc.json(directory + "/receipt.json", receipt_hash)
        first = rec["items"][0]
        assert first["item_id"] == "BPSR1V2D_02983" and rec["completed"] == len(rec["items"]) == 47
        for r in rows(
            arc.raw(f"{directory}/{first_folder}/points.csv", first["files"]["points.csv"])
        ):
            points.append(
                {"backend": backend, **select(r, "item_id point_index y x confidence in_target")}
            )
        for row in rec["items"]:
            counts.append(
                {
                    "backend": backend,
                    **select(
                        row,
                        "item_id source_id condition channel target_label height width crop_count target_count image_sha256 mask_sha256 tensor_bytes_sha256",
                    ),
                }
            )
        spot_identity[backend] = {
            "model": rec["model"],
            "receipt_sha256": receipt_hash,
            "nef_sha256": rec.get("nef_sha256"),
            "onnx_sha256": (rec.get("runtime") or {}).get("artifacts", {}).get("onnx"),
            "threshold": (rec.get("runtime") or {}).get("threshold"),
            "plan_sha256": rec["plan_sha256"],
        }
    csvfile(out, "spot_points.csv", points)
    csvfile(out, "spot_counts.csv", counts)
    precision = arc.json(
        RESP + "/report.json", "417778c9a5559ef05e3e655138536b2f0de99562947f7b8841e31b96a0f92b3b"
    )
    policy = json.loads(
        arc.raw(
            "docs/NASA_RESNET18_NEURAL16_REGRESSION_V1.json",
            precision["policy_sha256"],
            repo=True,
        )
    )
    for name in ("nucleus_pairs.csv", "bag_pairs.csv", "matched_contrasts.csv"):
        csvfile(out, name, rows(arc.raw(RESP + "/" + name, precision["outputs"][name])))

    manifest = arc.json(
        MILESTONE + "/four_model_manifest.json",
        "eeca18f1958072c3967b192988bbad079d1ad33864584965f50f7b04e72b2a66",
    )

    def evidence(key):
        bound = manifest["evidence"][key]
        return arc.json(bound["path"], bound["sha256"])

    calls = []

    def call(route, run, item, parent, source, ms, tensor="", outcome=""):
        calls.append(
            {
                "route": route,
                "run": run,
                "item_id": item,
                "parent_id": parent,
                "source_or_domain": source,
                "send_receive_ms": ms,
                "input_digest": tensor,
                "output_digest": outcome,
            }
        )

    r1 = evidence("r1/worker_summary")
    for row in rows(
        arc.raw(
            "scratch/nasa_kl720_20261117T012356Z_c82c4017/hardware/physical_holdout_nucleus_predictions.csv",
            r1["physical_nucleus_predictions_sha256"],
        )
    ):
        call(
            "R1",
            1,
            row["sample_id"],
            row["sample_name"],
            row["source_name"],
            row["hardware_send_receive_ms"],
        )
    dnai = evidence("nov20/dnai_v3_usb")
    for row in rows(
        arc.raw(
            "scratch/dnai_kl720_v3_replay_20261120T030156Z_3cd52afe/panel/per_window.csv",
            "2bec7ba733e74890108472709060c82b14205124380d264c0a4d8d1e7976c948",
        )
    ):
        call(
            "DNAi",
            1,
            row["sample_id"] + "/" + row["window_index"],
            row["sample_id"],
            "fixed test field",
            row["hardware_send_receive_ms"],
            row["input_sha256"],
            row["output_sha256"],
        )
    spot = evidence("nov20/spotiflow_usb")
    for row in spot["rows"]:
        call(
            "Spotiflow",
            1,
            row["case_id"],
            row.get("source_id") or "",
            row["domain"],
            row["timings_ms"]["send_receive"],
            row["tensor_sha256"],
            row["raw_heads_sha256"],
        )
    rep = arc.json(
        MILESTONE + "/resnet18_repeatability.json",
        "b16dd458e8cf8ce70bad400bce7a16faa72458a1cb0f3c2e949f4769997006cb",
    )
    for run, key in enumerate(("resnet18/audit_first", "resnet18/audit_repeat"), 1):
        data = evidence(key)
        for row in data["rows"]:
            assert row["physical_word"] == row["csim_word"]
            call(
                "ResNet18",
                run,
                row["sample_id"],
                "",
                "training witness",
                row["usb_ms"],
                row["input_sha256"],
                row["raw_sha256"],
            )
    csvfile(out, "usb_calls.csv", calls)
    expected = [
        ("R1", 1, r1["median_hardware_send_receive_ms"], r1["p95_hardware_send_receive_ms"]),
        (
            "DNAi",
            1,
            manifest["dnai_v3"]["latency"]["usb"]["median_ms"],
            manifest["dnai_v3"]["latency"]["usb"]["p95_ms"],
        ),
        (
            "Spotiflow",
            1,
            spot["timings_ms"]["send_receive"]["median"],
            spot["timings_ms"]["send_receive"]["p95"],
        ),
    ]
    expected.extend(
        ("ResNet18", i, r["usb"]["median_ms"], r["usb"]["p95_ms"])
        for i, r in enumerate(manifest["resnet18_batches"], 1)
    )
    csvfile(
        out,
        "usb_reference.csv",
        [{"route": r, "run": n, "median_ms": m, "p95_ms": q} for r, n, m, q in expected],
    )
    old = json.loads(
        arc.raw(
            "docs/public_demos/ground_mission_v1.json",
            "a39703e237ea7661356f014496df4e2a7b2adef24ccd76a31c107d36cc9ef95d",
            repo=True,
        )
    )
    hist = arc.json(
        MISSION + "/trial1/receipt.json",
        "b80b4869fbb6881c0bd34b598bda3e1dfdbb7d7dd7f876a81634f9fca0f5a538",
    )
    audit = arc.json(
        MISSION + "/audit.json", "049c3ef3db282dfb31b00b0b0d3e36a3fe6f3c05c5d3670c6f16fbeeea2f76f8"
    )
    legacy = []
    for frame, status in zip(old["acquisitions"], hist["statuses"]):
        pick = select(
            frame,
            "id delivered source well particle dose_gy post_exposure_h target_label simulated_arrival_min",
        )
        legacy.append(
            {
                **pick,
                "status": status,
                **{k + "_sha256": v["sha256"] for k, v in frame["inputs"].items()},
            }
        )
    csvfile(out, "historical_schedule.csv", legacy)
    comparison = arc.json(
        DEC2 + "/mission01/comparison.json",
        "9d4546156b0fd2e64337524f7906e18d8d8ceea9e81b53d66c3b8950be277331",
    )
    actual = arc.json(
        DEC2 + "/frozen01/mission_registered_runtimes.json",
        "db958f96d46a9d0a5ace093e9f5858d9663ca13183e20c5ebdface1f8b93d4a1",
    )
    physical = []
    for backend, part in comparison["within_backend"].items():
        for trace in part["traces"]:
            state = trace["state"]
            assert (
                state["packet_sha256"] == part["packet_sha256"]
                and len(trace["events"]) == part["equal_scientific_events"]
            )
            physical.append(
                {
                    **select(
                        state,
                        "backend mode scheduled submitted simulated_unavailable model_loads model_switches model_uploads input_bytes_across_events packet_bytes packet_sha256 deadline_misses",
                    ),
                    "through_packet_s": (state["ended_ns"] - state["origin_ns"]) / 1e9,
                }
            )
    csvfile(out, "physical_missions.csv", physical)
    frame_rows = []
    for f in actual["frames"]:
        r = f.get("row") or {}
        frame_rows.append(
            {
                **select(f, "id route scheduled_s available"),
                "item_id": r.get("item_id", ""),
                "source_id": r.get("source_id", ""),
                **{
                    k + "_sha256": r.get(k + "_sha256", "")
                    for k in ("fitc", "dapi", "image", "mask")
                },
            }
        )
    csvfile(out, "physical_schedule.csv", frame_rows)
    blocks = rows(
        arc.raw(
            "docs/evidence/efficiency_20261202_blocks.csv",
            "e5dfc9dfc299a4ccf98daff699d9a3a8b2ef9b4d7933c541cd6b7fa232114e68",
            repo=True,
        )
    )
    csvfile(
        out,
        "performance_arms.csv",
        [
            select(
                r,
                "trial_id pair_id block period model boundary condition backend assigned unit inference_expected completed companion_expected companion_completed unique_sources status qualification wall_s tree_cpu_core_s latency_p50_s companion_latency_p50_s interval_s deadline_s deadline_observed deadline_misses companion_deadline_misses membership_sha256 companion_membership_sha256 references_sha256 schedule_sha256 trial_sha256",
            )
            for r in blocks
        ],
    )
    members = rows(
        arc.raw(
            "docs/evidence/efficiency_20261202_membership.csv",
            "0e5d88405a96a6b5b116c20e28bb728bf6a2a2bb1e036eb1d5b6e67843c5bc62",
            repo=True,
        )
    )
    csvfile(out, "performance_membership.csv", members)
    dump(
        out / "configs.json",
        {
            "spot_example": spot_identity,
            "precision": {
                **select(
                    precision,
                    "scope units policy_sha256 audit_sha256 int8_comparison_sha256 neural16_comparison_sha256",
                ),
                **select(
                    policy,
                    "model_training_checkpoint_sha256 source_onnx_sha256 optimized_onnx_sha256 standard_bie_sha256 bie_sha256 model_id model_version architecture fold",
                ),
            },
            "historical_models": {
                k: select(manifest["memory"][k], "model_id model_version nef_sha256")
                for k in MODELS
            },
            "historical_endpoints": {
                "r1_max_abs_vs_previous": manifest["r1"]["historical_max_abs"],
                "dnai_exact_windows": dnai["physical_logits_byte_identical_windows"],
                "spot_exact_words": manifest["spotiflow_general"]["words"],
                "resnet_equal_packets": rep["full_allocations_equal"],
            },
            "cpu_mission": {
                "model_onnx_sha256": old["models"],
                **select(
                    hist,
                    "raw_fluorescence_bytes supplied_target_mask_bytes packet_bytes packet_sha256 physical_usb",
                ),
                "first_committed_slots": hist["attempts"][0]["committed"],
                "repeat": select(
                    audit,
                    "matched_neural_arrays matched_point_tables matched_overlays matched_packet_members",
                ),
            },
            "physical_mission_plan": comparison["plan_sha256"],
            "physical_mission_routes": {
                name: {
                    "model": route["model"],
                    "manifest_sha256": route["manifest_sha256"],
                    "backend_references_sha256": {
                        backend: ref["sha256"] for backend, ref in route["references"].items()
                    },
                }
                for name, route in actual["routes"].items()
            },
            "physical_mission_outcome": comparison["status"],
        },
    )
    dump(out / "receipt_hashes.json", arc.bindings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    collect(Archive(args.archive_root), args.out)
