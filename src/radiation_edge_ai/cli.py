"""Command-line interface for the Radiation Edge AI offline control plane."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from radiation_edge_ai.assay_runtime import (
    DNAI_ASSAY_ID,
    NASA_ASSAY_ID,
    create_registered_assay_result_package,
    execute_registered_assay_manifest,
)
from radiation_edge_ai.batch import (
    create_batch_plan,
    execute_batch_plan,
)
from radiation_edge_ai.control import (
    ControlPlaneError,
    collect_doctor_report,
    create_run_plan,
    get_assay,
    list_assays,
)
from radiation_edge_ai.dnai_failure_modes import run_scientific_failure_mode_worker
from radiation_edge_ai.dnai_window_origin import run_scientific_window_origin_worker
from radiation_edge_ai.dnai_fiber_instances import run_scientific_fiber_worker
from radiation_edge_ai.dnai_paired_fields import compare_dnai_fields
from radiation_edge_ai.execution import execute_run_plan, verify_target
from radiation_edge_ai.measurement import (
    ASSAY_ID as MEASUREMENT_ASSAY_ID,
)
from radiation_edge_ai.measurement import (
    create_measurement_plan,
    execute_measurement_plan,
)
from radiation_edge_ai.nasa_endpoint import (
    ASSAY_ID as NASA_ENDPOINT_ASSAY_ID,
)
from radiation_edge_ai.nasa_endpoint import (
    create_nasa_endpoint_report,
)
from radiation_edge_ai.nasa_predictions import (
    create_nasa_batch_prediction_report,
)
from radiation_edge_ai.transaction import (
    execute_batch_measurement_transaction,
)
from radiation_edge_ai.verification_collection import verify_collection


def _dump_json(value: object) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def _print_doctor(report: dict[str, object]) -> None:
    runtime = report["runtime"]
    storage = report["storage"]
    optional = report["optional_runtime"]
    assays = report["assays"]
    assert isinstance(runtime, dict)
    assert isinstance(storage, dict)
    assert isinstance(optional, dict)
    assert isinstance(assays, dict)

    print("Radiation Edge AI - offline doctor")
    print(f"Python: {runtime['python_executable']}")
    print(f"Version: {runtime['python_version']}")
    for name in ("data", "models", "cache"):
        item = storage[name]
        assert isinstance(item, dict)
        state = "OK" if item["exists"] and item["is_dir"] else "MISSING"
        print(f"{name:>6}: {state}  {item['path']}")

    print(f"ONNX Runtime importable: {optional['onnxruntime_importable']}")
    kl720 = optional["kl720_python"]
    assert isinstance(kl720, dict)
    print(f"KL720 Python present:    {kl720['exists']}  {kl720['path']}")
    print("KL720 hardware scan:     NOT PERFORMED")
    print("Assay asset probes:")
    for assay_id, item in assays.items():
        assert isinstance(item, dict)
        data = item["data"]
        models = item["models"]
        assert isinstance(data, dict)
        assert isinstance(models, dict)
        print(
            f"  {assay_id}: data={'FOUND' if data['found'] else 'not found'}, "
            f"models={'FOUND' if models['found'] else 'not found'}"
        )


def _print_assays(assay_id: Optional[str]) -> None:  # noqa: UP045
    specs = (get_assay(assay_id),) if assay_id else list_assays()
    for index, spec in enumerate(specs):
        if index:
            print()
        print(spec.assay_id)
        print(f"  title: {spec.title}")
        print(f"  endpoint: {spec.endpoint}")
        print(f"  input: {spec.input_kind}")
        print(f"  backends: {', '.join(spec.approved_backends)}")
        print(f"  required metadata: {', '.join(spec.required_metadata)}")
        print(f"  guard: {spec.interpretation_guard}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="radedge",
        description="Deterministic offline control plane for Radiation Edge AI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser(
        "doctor",
        help="inspect local runtime and asset availability",
    )
    doctor.add_argument("--json", action="store_true")

    assays = subparsers.add_parser(
        "assays",
        help="list frozen assay specifications",
    )
    assays.add_argument("assay_id", nargs="?")
    assays.add_argument("--json", action="store_true")

    plan = subparsers.add_parser(
        "plan",
        help="create an immutable content-addressed run plan",
    )
    plan.add_argument("--assay", required=True)
    plan.add_argument("--backend", required=True)
    plan.add_argument("--input", required=True, type=Path)
    plan.add_argument("--model", required=True, type=Path)
    plan.add_argument("--metadata", required=True, type=Path)
    plan.add_argument("--config", type=Path)
    plan.add_argument("--output-dir", required=True, type=Path)

    run = subparsers.add_parser(
        "run",
        help="execute a frozen run plan with its approved backend",
    )
    run.add_argument("plan_path", type=Path)
    run.add_argument("--onnx-python", type=Path)
    run.add_argument("--kl720-python", type=Path)
    run.add_argument("--kl720-port", type=int)
    run.add_argument("--kl720-timeout-ms", type=int, default=10000)

    assay_run = subparsers.add_parser(
        "assay-run",
        help=(
            "execute a registered assay manifest through its "
            "approved offline application adapter"
        ),
    )
    assay_run.add_argument(
        "--manifest",
        required=True,
        type=Path,
    )
    assay_run.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )
    assay_run.add_argument(
        "--onnx-python",
        type=Path,
    )
    assay_run.add_argument(
        "--kl720-python",
        type=Path,
    )
    assay_run.add_argument(
        "--kl720-port",
        type=int,
    )
    assay_run.add_argument(
        "--kl720-timeout-ms",
        type=int,
        default=10000,
    )
    assay_run.add_argument(
        "--json",
        action="store_true",
    )

    assay_report = subparsers.add_parser(
        "assay-report",
        help=(
            "export a verified assay transaction as a "
            "portable result package"
        ),
    )
    assay_report.add_argument(
        "transaction_path",
        type=Path,
    )
    assay_report.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    batch_plan = subparsers.add_parser(
        "batch-plan",
        help="create a content-addressed batch inference plan",
    )
    batch_plan.add_argument("--manifest", required=True, type=Path)
    batch_plan.add_argument("--output-dir", required=True, type=Path)

    batch_run = subparsers.add_parser(
        "batch-run",
        help="execute a verified CPU-ONNX batch plan",
    )
    batch_run.add_argument("plan_path", type=Path)
    batch_run.add_argument("--onnx-python", type=Path)

    batch_predictions = subparsers.add_parser(
        "batch-predictions",
        help="project a verified batch record into a NASA prediction table",
    )
    batch_predictions.add_argument("record_path", type=Path)
    batch_predictions.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    batch_measure = subparsers.add_parser(
        "batch-measure",
        help=(
            "execute the verified CPU batch-to-measurement transaction"
        ),
    )
    batch_measure.add_argument(
        "plan_path",
        type=Path,
    )
    batch_measure.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )
    batch_measure.add_argument(
        "--onnx-python",
        type=Path,
    )

    measure_plan = subparsers.add_parser(
        "measure-plan",
        help="create a content-addressed assay measurement plan",
    )
    measure_plan.add_argument("--assay", required=True)
    measure_plan.add_argument("--predictions", required=True, type=Path)
    measure_plan.add_argument("--burden-column", required=True)
    measure_plan.add_argument("--output-dir", required=True, type=Path)

    measure = subparsers.add_parser(
        "measure",
        help="execute a verified assay measurement plan",
    )
    measure.add_argument("plan_path", type=Path)

    aggregate = subparsers.add_parser(
        "aggregate",
        help="reconstruct an approved assay endpoint from frozen predictions",
    )
    aggregate.add_argument("--assay", required=True)
    aggregate.add_argument("--predictions", required=True, type=Path)
    aggregate.add_argument("--burden-column", required=True)
    aggregate.add_argument("--output-dir", required=True, type=Path)

    verify = subparsers.add_parser(
        "verify",
        help=(
            "verify a run, batch, measurement, or endpoint control-plane artifact"
        ),
    )
    verify.add_argument("plan_path", type=Path)
    verify.add_argument("--no-artifacts", action="store_true")
    verify.add_argument("--json", action="store_true")

    verify_many = subparsers.add_parser(
        "verify-many",
        help="read-only full-integrity verification of multiple artifacts",
    )
    verify_many.add_argument("paths", nargs="+", type=Path)
    verify_many.add_argument("--json", action="store_true")

    queue = subparsers.add_parser(
        "acquisition-queue", allow_abbrev=False, help="replay scheduled NASA acquisitions, offline by default"
    )
    for option in ("schedule", "inputs", "data-root", "out"):
        queue.add_argument("--" + option, type=Path, required=True)
    queue.add_argument("--capacity", type=int, default=2, help="maximum pending acquisition pairs")
    queue.add_argument("--execute", action="store_true", help="explicit physical KL720 execution instead of preflight")
    queue.add_argument("--resume", action="store_true", help="verify completed jobs and continue")
    action = queue.add_mutually_exclusive_group()
    action.add_argument("--intake-only", action="store_true", help="stage inputs up to capacity without dispatch")
    action.add_argument("--verify-only", action="store_true", help="recheck existing queue evidence without dispatch")
    action.add_argument("--reconcile", action="store_true", help="verify and commit one interrupted job without dispatch")
    action.add_argument("--timings", action="store_true", help="audit one continuous physical replay without dispatch")
    action.add_argument("--verify-pair", type=int, metavar="N",
                        help="require both assays for one arrival (one-based), without dispatch")
    queue.add_argument("--stop-after-arrival", type=int, help="pause after arrival N, including missed visits")
    queue.add_argument("--stop-after-job", type=int, help="pause after N verified assay jobs")

    session = subparsers.add_parser(
        "verify-session",
        help="check saved KL720 result folders from model load through the last supplied reply",
    )
    session.add_argument("paths", nargs="+", type=Path, help="individual KL720 batch directories")
    session.add_argument("--json", action="store_true")

    paired = subparsers.add_parser(
        "compare-dnai-fields",
        help="read-only comparison of fully verified FP512 and KL720 DNAi fields",
    )
    paired.add_argument("--fp512", type=Path, required=True)
    paired.add_argument("--kl720", type=Path, required=True)
    paired.add_argument("--json", action="store_true")

    instance = subparsers.add_parser(
        "compare-dnai-fibers",
        help="read-only verified matching of reconstructed valid DNAi fibers",
    )
    instance.add_argument("--fp512", type=Path, required=True)
    instance.add_argument("--kl720", type=Path, required=True)
    instance.add_argument("--scientific-python", type=Path, required=True)
    instance.add_argument("--json", action="store_true")

    failure = subparsers.add_parser(
        "audit-dnai-failure-modes",
        help="read-only verified DNAi morphology, margin, fragmentation and edge audit",
    )
    failure.add_argument("--fp512", type=Path, required=True)
    failure.add_argument("--kl720", type=Path, required=True)
    failure.add_argument("--scientific-python", type=Path, required=True)
    failure.add_argument("--json", action="store_true")

    origin = subparsers.add_parser(
        "audit-dnai-window-origin",
        help="read-only replay of saved per-window DNAi logits and Gaussian stitching",
    )
    origin.add_argument("--fp512", type=Path, required=True)
    origin.add_argument("--kl720", type=Path, required=True)
    origin.add_argument("--scientific-python", type=Path, required=True)
    origin.add_argument("--json", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:  # noqa: UP045
    args = build_parser().parse_args(argv)
    try:
        if args.command == "doctor":
            report = collect_doctor_report()
            _dump_json(report) if args.json else _print_doctor(report)
            return 0

        if args.command == "assays":
            specs = (get_assay(args.assay_id),) if args.assay_id else list_assays()
            if args.json:
                _dump_json([spec.to_dict() for spec in specs])
            else:
                _print_assays(args.assay_id)
            return 0

        if args.command == "plan":
            plan_path = create_run_plan(
                assay_id=args.assay,
                backend=args.backend,
                input_path=args.input,
                model_path=args.model,
                metadata_path=args.metadata,
                config_path=args.config,
                output_dir=args.output_dir,
            )
            print(plan_path)
            return 0

        if args.command == "run":
            record_path = execute_run_plan(
                args.plan_path,
                onnx_python=args.onnx_python,
                kl720_python=args.kl720_python,
                kl720_port=args.kl720_port,
                kl720_timeout_ms=args.kl720_timeout_ms,
            )
            print(record_path)
            return 0

        if args.command == "assay-run":
            summary = execute_registered_assay_manifest(
                args.manifest,
                output_dir=args.output_dir,
                onnx_python=args.onnx_python,
                kl720_python=args.kl720_python,
                kl720_port=args.kl720_port,
                kl720_timeout_ms=args.kl720_timeout_ms,
            )

            if args.json:
                _dump_json(summary)
                return 0

            assay_id = summary.get(
                "assay_id"
            )

            if assay_id == NASA_ASSAY_ID:
                ids = summary["ids"]
                counts = summary["counts"]
                scope = summary[
                    "scientific_scope"
                ]

                assert isinstance(
                    ids,
                    dict,
                )
                assert isinstance(
                    counts,
                    dict,
                )
                assert isinstance(
                    scope,
                    dict,
                )

                print(
                    "Radiation Edge AI - assay run"
                )
                print(
                    f"assay: {assay_id}"
                )
                print(
                    f"transaction: {ids['transaction_id']}"
                )
                print(
                    f"batch: {ids['batch_id']}"
                )
                print(
                    f"prediction: {ids['prediction_id']}"
                )
                print(
                    f"measurement: {ids['measurement_id']}"
                )
                print(
                    f"aggregation: {ids['aggregation_id']}"
                )
                print(
                    "counts: "
                    f"{counts['n_items']} items / "
                    f"{counts['n_prediction_rows']} predictions / "
                    f"{counts['n_nuclei']} nuclei / "
                    f"{counts['n_samples']} samples"
                )
                print(
                    "endpoint: "
                    f"{summary['endpoint_semantics']}"
                )
                print(
                    "sample endpoints:"
                )

                endpoints = summary[
                    "sample_endpoints"
                ]

                assert isinstance(
                    endpoints,
                    list,
                )

                for endpoint in endpoints:
                    assert isinstance(
                        endpoint,
                        dict,
                    )
                    print(
                        "  "
                        f"{endpoint['sample_name']}: "
                        f"n={endpoint['n_nuclei']}, "
                        "mean_latent_burden="
                        f"{endpoint['mean_latent_burden']}"
                    )

                print(
                    "per-nucleus focus-count interpretation: "
                    f"{scope['per_nucleus_focus_count_interpretation']}"
                )
                print(
                    "biological reference read: "
                    f"{scope['biological_reference_read']}"
                )
                print(
                    "biological acceptance evaluated: "
                    f"{scope['biological_acceptance_evaluated']}"
                )
                print(
                    "hardware access performed: "
                    f"{scope['hardware_access_performed']}"
                )
                print(
                    "transaction record: "
                    f"{summary['transaction_record_path']}"
                )
                print(
                    "verification: PASS"
                )
                return 0

            if assay_id == DNAI_ASSAY_ID:
                ids = summary["ids"]
                counts = summary["counts"]
                measurements = summary[
                    "measurements"
                ]
                scope = summary[
                    "scientific_scope"
                ]

                assert isinstance(
                    ids,
                    dict,
                )
                assert isinstance(
                    counts,
                    dict,
                )
                assert isinstance(
                    measurements,
                    dict,
                )
                assert isinstance(
                    scope,
                    dict,
                )

                print(
                    "Radiation Edge AI - assay run"
                )
                print(
                    f"assay: {assay_id}"
                )
                print(
                    "adapter: "
                    f"{summary['application_adapter']}"
                )
                print(
                    f"field: {ids['field_id']}"
                )
                print(
                    f"transaction: {ids['transaction_id']}"
                )
                print(
                    "field execution: "
                    f"{summary['field_execution']}"
                )
                print(
                    "counts: "
                    f"{counts['n_windows']} windows / "
                    f"{counts['n_fibers_valid']} valid fibers"
                )
                print(
                    "mean valid ratio: "
                    f"{measurements['mean_valid_ratio']}"
                )
                print(
                    "total valid length (um): "
                    f"{measurements['total_valid_length_um']}"
                )
                print(
                    "endpoint: "
                    f"{summary['endpoint_semantics']}"
                )
                print(
                    "raw microscopy preprocessing performed: "
                    f"{scope['raw_microscopy_preprocessing_performed']}"
                )
                print(
                    "biological fidelity evaluated: "
                    f"{scope['biological_fidelity_evaluated']}"
                )
                print(
                    "KL720 hardware access performed: "
                    f"{scope['kl720_hardware_access_performed']}"
                )
                print(
                    "result packaging performed: "
                    f"{scope['result_packaging_performed']}"
                )
                print(
                    "field record: "
                    f"{summary['field_record_path']}"
                )
                print(
                    "transaction record: "
                    f"{summary['transaction_record_path']}"
                )
                print(
                    "verification: PASS"
                )
                return 0

            raise ControlPlaneError(
                "Assay application returned unsupported "
                f"summary assay_id {assay_id!r}"
            )

        if args.command == "assay-report":
            manifest_path = create_registered_assay_result_package(
                args.transaction_path,
                output_dir=args.output_dir,
            )
            print(manifest_path)
            return 0

        if args.command == "batch-plan":
            plan_path = create_batch_plan(
                manifest_path=args.manifest,
                output_dir=args.output_dir,
            )
            print(plan_path)
            return 0

        if args.command == "batch-run":
            record_path = execute_batch_plan(
                args.plan_path,
                onnx_python=args.onnx_python,
            )
            print(record_path)
            return 0

        if args.command == "batch-predictions":
            report_path = create_nasa_batch_prediction_report(
                batch_record_path=args.record_path,
                output_dir=args.output_dir,
            )
            print(report_path)
            return 0

        if args.command == "batch-measure":
            record_path = execute_batch_measurement_transaction(
                args.plan_path,
                output_dir=args.output_dir,
                onnx_python=args.onnx_python,
            )
            print(record_path)
            return 0

        if args.command == "measure-plan":
            if args.assay != MEASUREMENT_ASSAY_ID:
                raise ControlPlaneError(
                    "Measurement planning is not implemented for assay "
                    f"{args.assay!r}"
                )
            plan_path = create_measurement_plan(
                predictions_path=args.predictions,
                burden_column=args.burden_column,
                output_dir=args.output_dir,
            )
            print(plan_path)
            return 0

        if args.command == "measure":
            record_path = execute_measurement_plan(
                args.plan_path,
            )
            print(record_path)
            return 0

        if args.command == "aggregate":
            if args.assay != NASA_ENDPOINT_ASSAY_ID:
                raise ControlPlaneError(
                    "Endpoint aggregation is not implemented for assay "
                    f"{args.assay!r}"
                )
            report_path = create_nasa_endpoint_report(
                predictions_path=args.predictions,
                burden_column=args.burden_column,
                output_dir=args.output_dir,
            )
            print(report_path)
            return 0

        if args.command == "audit-dnai-window-origin":
            report = run_scientific_window_origin_worker(
                args.fp512, args.kl720, scientific_python=args.scientific_python
            )
            if args.json:
                _dump_json(report)
            else:
                replay = report["frozen_replay"]
                print("DNAi verified frozen window-origin audit")
                print("FP512 / KL720 maximum replay error: {} / {}".format(
                    replay["fp512_max_absolute_probability_error"],
                    replay["kl720_max_absolute_probability_error"],
                ))
                summary = report["historical_instance_matching"]["primary"]["summary"]
                print("Historical valid-fiber matches: {}".format(summary["n_matched"]))
                for side, rows in report["per_fiber"].items():
                    for fiber in rows:
                        if fiber["historical_primary_matched"]:
                            continue
                        for cls in fiber["per_class"]:
                            print("{} ID={} class={} stitched_margin_delta={:.6g} "
                                  "coverage_1/2/4={}/{}/{}".format(
                                side, fiber["local_fiber_id"], cls["class_id"],
                                cls["saved_stitched_margin_delta_mean"],
                                cls["n_support_pixels_covered_by_1_window"],
                                cls["n_support_pixels_covered_by_2_windows"],
                                cls["n_support_pixels_covered_by_4_windows"],
                            ))
                print("No inference, stitching causal attribution or biological equivalence")
            return 0

        if args.command == "audit-dnai-failure-modes":
            report = run_scientific_failure_mode_worker(
                args.fp512, args.kl720, scientific_python=args.scientific_python
            )
            if args.json:
                _dump_json(report)
            else:
                boundary = report["boundary_association"]
                disappeared = report["unmatched_class_disappearance"]
                print("DNAi frozen FP512/KL720 descriptive failure-mode audit")
                print("Argmax + 3x3 morphology reproduced: both fields")
                for label in ("fp512_primary_unmatched", "fp512_primary_matched"):
                    group = boundary[label]
                    print("{}: {}/{} within 32 px of image boundary".format(
                        label, group["n_within_32px"], group["n"]
                    ))
                for label, group in disappeared.items():
                    print("{}: {} of {} unmatched source color classes absent "
                          "on source support".format(
                        label, group["n_zero_target_class_on_support"],
                        group["unmatched_source_classes_tested"]
                    ))
                print("Descriptive only; no causal or biological-fidelity conclusion")
            return 0

        if args.command == "compare-dnai-fibers":
            report = run_scientific_fiber_worker(
                args.fp512, args.kl720, scientific_python=args.scientific_python
            )
            if args.json:
                _dump_json(report)
            else:
                summary = report["primary"]["summary"]
                decomp = report["primary"]["length_decomposition_um"]
                print("Verified DNAi valid-fiber correspondence (FP512 / KL720)")
                print("Valid-fiber bbox matches: {}".format(summary["n_matched"]))
                print("FP512 unmatched: {}; KL720 unmatched: {}".format(
                    summary["n_reference_unmatched"], summary["n_candidate_unmatched"]
                ))
                print("Fiber matching F1: {}".format(summary["f1"]))
                print("Matched length MAE (um): {}".format(
                    report["primary"]["matched_length_mae_um"]
                ))
                print("Matched ratio MAE: {}".format(
                    report["primary"]["matched_ratio_mae"]
                ))
                print("Total KL720 minus FP512 valid length (um): {}".format(
                    decomp["kl720_minus_fp512_total"]
                ))
                print("Reconstructed-fiber correspondence is not biological identity")
            return 0

        if args.command == "compare-dnai-fields":
            report = compare_dnai_fields(args.fp512, args.kl720)
            if args.json:
                _dump_json(report)
            else:
                pixels = report["segmentation_metrics"]
                proxy = report["component_proxy_metrics"]
                scope = report["shared_input"]
                print("DNAi FP512 / physical KL720 paired-field audit")
                print("sample: {} / image {}".format(scope["sample_id"], scope["image_index"]))
                print("changed segmentation pixels: {}".format(pixels["changed_pixels"]))
                print("foreground Dice: {}".format(pixels["foreground_dice"]))
                print("8-connected component proxies: {} FP512 / {} KL720".format(
                    proxy["n_fp512_components"], proxy["n_kl720_components"]
                ))
                print("Component proxies are not DNA-fiber identities")
                print("Biological equivalence evaluated: NO")
            return 0

        if args.command == "acquisition-queue":
            from .acquisition_queue import run as run_queue

            try:
                report = run_queue(
                    args.schedule, args.inputs, args.data_root, args.out, physical=args.execute,
                    capacity=args.capacity, resume=args.resume, intake_only=args.intake_only,
                    verify_only=args.verify_only, verify_pair=args.verify_pair, reconcile=args.reconcile,
                    timing_report=args.timings,
                    stop_after_arrival=args.stop_after_arrival, stop_after_job=args.stop_after_job,
                )
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, IndexError, AttributeError) as exc:
                print(f"Queue halted: {exc}", file=sys.stderr)
                return 3
            _dump_json(report)
            return 3 if report["needs_reconciliation"] else 0

        if args.command == "verify-session":
            from .research_session_audit import describe, verify_session

            report = verify_session(args.paths)
            if args.json:
                _dump_json(report)
            else:
                print("\n".join(describe(report)))
            return 0 if report["ok"] else 3

        if args.command == "verify-many":
            report = verify_collection(args.paths)
            if args.json:
                _dump_json(report)
            else:
                for item in report["items"]:
                    status = "PASS" if item["ok"] else "FAIL"
                    print(f"{status}: {item['kind']} {item['path']}")
                    if "error" in item:
                        print(f"  error: {item['error']}")
                status = "PASS" if report["ok"] else "FAIL"
                print(
                    f"verification: {status} "
                    f"({report['n_pass']}/{report['n_targets']})"
                )
            return 0 if report["ok"] else 3

        if args.command == "verify":
            report = verify_target(
                args.plan_path,
                check_artifacts=not args.no_artifacts,
            )
            if args.json:
                _dump_json(report)
            else:
                print(f"kind: {report['kind']}")
                if report["kind"] in {"run_plan", "run_record"}:
                    print(f"run_id: {report['run_id']}")
                elif report["kind"] in {
                    "batch_plan",
                    "batch_record",
                }:
                    print(f"batch_id: {report['batch_id']}")
                elif report["kind"] == "nasa_batch_prediction_report":
                    print(f"prediction_id: {report['prediction_id']}")
                elif report["kind"] == "batch_measurement_transaction":
                    print(f"transaction_id: {report['transaction_id']}")
                elif report["kind"] == "assay_result_package":
                    print(f"package_id: {report['package_id']}")
                elif report["kind"] == "dnai_fiber_field_record":
                    print(f"field_id: {report['field_id']}")
                elif report["kind"] in {
                    "measurement_plan",
                    "measurement_record",
                }:
                    print(f"measurement_id: {report['measurement_id']}")
                elif report["kind"] == "nasa_endpoint_report":
                    print(f"aggregation_id: {report['aggregation_id']}")
                if report["kind"] == "run_plan":
                    status = "PASS" if report["fingerprint_ok"] else "FAIL"
                    print(f"fingerprint: {status}")
                    if report["artifact_check_performed"]:
                        status = "PASS" if report["artifacts_ok"] else "FAIL"
                        print(f"artifacts: {status}")
                elif report["kind"] == "run_record":
                    print(f"plan: {'PASS' if report['plan_ok'] else 'FAIL'}")
                    print(f"raw output: {'PASS' if report['raw_output_ok'] else 'FAIL'}")
                    print(
                        "worker manifest: "
                        f"{'PASS' if report['worker_manifest_ok'] else 'FAIL'}"
                    )
                elif report["kind"] == "batch_plan":
                    print(
                        "fingerprint: "
                        f"{'PASS' if report['fingerprint_ok'] else 'FAIL'}"
                    )
                    if report["artifact_check_performed"]:
                        print(
                            "source manifest: "
                            f"{'PASS' if report['source_manifest_ok'] else 'FAIL'}"
                        )
                        print(
                            "model: "
                            f"{'PASS' if report['model_ok'] else 'FAIL'}"
                        )
                        print(
                            "items: "
                            f"{'PASS' if report['items_ok'] else 'FAIL'}"
                        )
                        print(
                            "manifest semantics: "
                            f"{'PASS' if report['manifest_semantics_ok'] else 'FAIL'}"
                        )
                    print(f"batch items: {report['n_items']}")
                elif report["kind"] == "batch_record":
                    print(
                        "fingerprint: "
                        f"{'PASS' if report['fingerprint_ok'] else 'FAIL'}"
                    )
                    print(
                        "batch plan: "
                        f"{'PASS' if report['batch_plan_ok'] else 'FAIL'}"
                    )
                    print(
                        "child runs: "
                        f"{'PASS' if report['runs_ok'] else 'FAIL'}"
                    )
                    print(
                        "cross-artifact bindings: "
                        f"{'PASS' if report['cross_artifact_bindings_ok'] else 'FAIL'}"
                    )
                    print(
                        f"batch runs: {report['n_completed_runs']} / "
                        f"{report['n_items']}"
                    )
                elif report["kind"] == "nasa_batch_prediction_report":
                    print(
                        "fingerprint: "
                        f"{'PASS' if report['fingerprint_ok'] else 'FAIL'}"
                    )
                    if report["source_artifact_check_performed"]:
                        print(
                            "source batch record: "
                            f"{'PASS' if report['source_batch_record_ok'] else 'FAIL'}"
                        )
                        print(
                            "prediction table: "
                            f"{'PASS' if report['prediction_table_ok'] else 'FAIL'}"
                        )
                        print(
                            "derivation: "
                            f"{'PASS' if report['derivation_ok'] else 'FAIL'}"
                        )
                    print(f"prediction rows: {report['n_rows']}")
                    print(
                        f"burden column: {report['burden_column']}"
                    )
                elif report["kind"] == "batch_measurement_transaction":
                    print(
                        "transaction fingerprint: "
                        f"{'PASS' if report['transaction_fingerprint_ok'] else 'FAIL'}"
                    )
                    print(
                        "record fingerprint: "
                        f"{'PASS' if report['record_fingerprint_ok'] else 'FAIL'}"
                    )
                    print(
                        "identity bindings: "
                        f"{'PASS' if report['identity_bindings_ok'] else 'FAIL'}"
                    )
                    if report["artifact_check_performed"]:
                        print(
                            "artifacts: "
                            f"{'PASS' if report['artifacts_ok'] else 'FAIL'}"
                        )
                        print(
                            "component stages: "
                            f"{'PASS' if report['stages_ok'] else 'FAIL'}"
                        )
                        print(
                            "cross-artifact bindings: "
                            f"{'PASS' if report['cross_artifact_bindings_ok'] else 'FAIL'}"
                        )
                    print(
                        f"transaction counts: "
                        f"{report['n_items']} items / "
                        f"{report['n_prediction_rows']} predictions / "
                        f"{report['n_nuclei']} nuclei / "
                        f"{report['n_samples']} samples"
                    )
                elif report["kind"] == "assay_result_package":
                    print(
                        "fingerprint: "
                        f"{'PASS' if report['fingerprint_ok'] else 'FAIL'}"
                    )
                    print(
                        "package identity: "
                        f"{'PASS' if report['package_id_ok'] else 'FAIL'}"
                    )
                    print(
                        "files: "
                        f"{'PASS' if report['files_ok'] else 'FAIL'}"
                    )
                    print(
                        "derivation: "
                        f"{'PASS' if report['derivation_ok'] else 'FAIL'}"
                    )
                    print(
                        "scientific scope: "
                        f"{'PASS' if report['scientific_scope_ok'] else 'FAIL'}"
                    )
                    print(
                        "counts: "
                        f"{'PASS' if report['counts_ok'] else 'FAIL'}"
                    )

                    if (
                        "n_windows" in report
                        and "n_fibers_valid" in report
                    ):
                        if "csv_binding_ok" in report:
                            print(
                                "fiber table binding: "
                                f"{'PASS' if report['csv_binding_ok'] else 'FAIL'}"
                            )

                        print(
                            "result counts: "
                            f"{report['n_windows']} windows / "
                            f"{report['n_fibers_valid']} valid fibers"
                        )

                    elif (
                        "n_nuclei" in report
                        and "n_samples" in report
                    ):
                        print(
                            "result counts: "
                            f"{report['n_nuclei']} nuclei / "
                            f"{report['n_samples']} samples"
                        )

                    else:
                        raise ControlPlaneError(
                            "Unsupported assay result-package count shape"
                        )

                elif report["kind"] == "dnai_fiber_field_record":
                    print(
                        "identity semantics: "
                        f"{'PASS' if report['identity_semantics_ok'] else 'FAIL'}"
                    )
                    print(
                        "fingerprint: "
                        f"{'PASS' if report['fingerprint_ok'] else 'FAIL'}"
                    )
                    print(
                        "field identity: "
                        f"{'PASS' if report['field_id_ok'] else 'FAIL'}"
                    )
                    if report["artifact_check_performed"]:
                        print(
                            "source artifacts: "
                            f"{'PASS' if report['source_artifacts_ok'] else 'FAIL'}"
                        )
                        print(
                            "window artifacts: "
                            f"{'PASS' if report['window_artifacts_ok'] else 'FAIL'}"
                        )
                        print(
                            "derived artifacts: "
                            f"{'PASS' if report['derived_artifacts_ok'] else 'FAIL'}"
                        )
                    print(
                        "scientific scope: "
                        f"{'PASS' if report['scientific_scope_ok'] else 'FAIL'}"
                    )
                    print(
                        "measurements: "
                        f"{'PASS' if report['measurements_ok'] else 'FAIL'}"
                    )
                    print(
                        f"field counts: {report['n_windows']} windows / "
                        f"{report['n_fibers_valid']} valid fibers"
                    )
                elif report["kind"] == "measurement_plan":
                    print(
                        "fingerprint: "
                        f"{'PASS' if report['fingerprint_ok'] else 'FAIL'}"
                    )
                    if report["source_artifact_check_performed"]:
                        print(
                            "source predictions: "
                            f"{'PASS' if report['source_predictions_ok'] else 'FAIL'}"
                        )
                elif report["kind"] == "measurement_record":
                    print(
                        "fingerprint: "
                        f"{'PASS' if report['fingerprint_ok'] else 'FAIL'}"
                    )
                    print(
                        "measurement plan: "
                        f"{'PASS' if report['plan_ok'] else 'FAIL'}"
                    )
                    print(
                        "endpoint report: "
                        f"{'PASS' if report['endpoint_report_ok'] else 'FAIL'}"
                    )
                    print(
                        "sample aggregates: "
                        f"{'PASS' if report['sample_aggregates_ok'] else 'FAIL'}"
                    )
                    print(
                        "cross-artifact bindings: "
                        f"{'PASS' if report['cross_artifact_bindings_ok'] else 'FAIL'}"
                    )
                    print(
                        f"measurement counts: {report['n_nuclei']} nuclei / "
                        f"{report['n_samples']} samples"
                    )
                elif report["kind"] == "nasa_endpoint_report":
                    print(
                        "fingerprint: "
                        f"{'PASS' if report['fingerprint_ok'] else 'FAIL'}"
                    )
                    if report["source_artifact_check_performed"]:
                        print(
                            "source predictions: "
                            f"{'PASS' if report['source_predictions_ok'] else 'FAIL'}"
                        )
                    print(
                        "sample aggregates: "
                        f"{'PASS' if report['sample_aggregates_ok'] else 'FAIL'}"
                    )
                    print(
                        f"endpoint counts: {report['n_nuclei']} nuclei / "
                        f"{report['n_samples']} samples"
                    )
                else:
                    raise ControlPlaneError(
                        f"Unknown verification report kind: {report['kind']!r}"
                    )
                print(f"verification: {'PASS' if report['ok'] else 'FAIL'}")
            return 0 if report["ok"] else 3

    except ControlPlaneError as exc:
        print(f"radedge: ERROR: {exc}", file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
