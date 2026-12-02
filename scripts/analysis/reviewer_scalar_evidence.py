"""Reconcile signed sample errors and independently verify the released reviewer tables."""

import argparse
import csv
import hashlib
import io
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

BASE = "models/nasa_bps_53bp1/"
PHYSICAL = BASE + "r1_v2_deployment/kneron_nef/physical_holdout_hardware/biological_equivalence/"
SIM = BASE + "r1_v2_deployment/kneron_int8/bie_holdout_equivalence/"
DEV = "scratch/nasa_resnet_neural16_dev_20261127_v1/paired_report/"
INPUTS = {
    "native": (
        BASE + "r1_v2_final_holdout_confirmation/final_holdout_bag_predictions.csv",
        "ce317915c473192ec17cc466fbbb27fb31e1d10a1de3dc1ca5531b74e68a2998",
    ),
    "physical": (
        PHYSICAL + "physical_holdout_bag_predictions.csv",
        "61cfd195b22f9bdb427697cac75e25fe1d0d94e1b4a9beeb886eb6ad9eb8ca25",
    ),
    "simulator": (
        SIM + "bie_holdout_bag_predictions.csv",
        "aa5a725d4f9e561034c0f2b1cb1f2ac317262a9ded4d2618e4d1601728d42172",
    ),
    "development": (
        DEV + "bag_pairs.csv",
        "d7ff2ef2a3a7742c7e102ffafc0b39a14d8391f645f02abdc54fc3d0a05ffbc9",
    ),
    "nuclei": (
        DEV + "nucleus_pairs.csv",
        "5f4e1cc8001562ff488a88a8defea754ff78a1bee1e3f8249165d21f6971ebe6",
    ),
}
TABLE = "scalar_sample_errors.csv"
SUMMARY = "scalar_error_summary.csv"
ERRORS = ("native_minus_label", "converted_minus_native", "converted_minus_label")


def read_source(root, key):
    path, expected = INPUTS[key]
    content = (root / path).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Source bytes differ: {path}")
    return list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))


def by_sample(rows):
    indexed = {r["sample_name"]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate sample key")
    return indexed


def record(model, stage, row, nuclei, label, native, converted):
    return {
        "model": model,
        "stage": stage,
        "source": row["source_name"],
        "sample": row["sample_name"],
        "nuclei": nuclei,
        "particle": row["particle_type"],
        "dose_Gy": row["dose_Gy"],
        "time_h": row["hr_post_exposure"],
        "reference": label,
        "native": native,
        "converted": converted,
        "native_minus_label": native - label,
        "converted_minus_native": converted - native,
        "converted_minus_label": converted - label,
    }


def assemble(root):
    original = by_sample(read_source(root, "native"))
    rows = []
    for stage in ("simulator", "physical"):
        comp = by_sample(read_source(root, stage))
        if original.keys() != comp.keys():
            raise ValueError("R1 sample membership changed")
        for sample, ref in original.items():
            row = comp[sample]
            for key in (
                "source_name",
                "n_holdout_nuclei",
                "nasa_avg_nfoci",
                "dose_Gy",
                "particle_type",
                "hr_post_exposure",
                "strain",
                "sex",
            ):
                if row[key] != ref[key]:
                    raise ValueError(f"Inconsistent {sample} metadata: {key}")
            native = float(ref["predicted_bag_mean"])
            if float(row["fp32_reference_bag_mean"]) != native:
                raise ValueError(f"R1 comparator differs in {sample}")
            rows.append(
                record(
                    "R1",
                    stage,
                    row,
                    int(ref["n_holdout_nuclei"]),
                    float(ref["nasa_avg_nfoci"]),
                    native,
                    float(row["predicted_bag_mean"]),
                )
            )
    nuclei = read_source(root, "nuclei")
    counts = Counter((r["source_name"], r["sample_name"]) for r in nuclei)
    bags = by_sample(read_source(root, "development"))
    if len(nuclei) != len({r["sample_id"] for r in nuclei}) or len(counts) != len(bags):
        raise ValueError("Unexpected ResNet18 case membership")
    for sample, row in bags.items():
        for stage in ("standard_int8", "full_neural_int16"):
            rows.append(
                record(
                    "ResNet18",
                    stage,
                    row,
                    counts[row["source_name"], sample],
                    float(row["nasa_target"]),
                    float(row["fp32"]),
                    float(row[stage]),
                )
            )
    return rows


def summaries(rows):
    grouped = defaultdict(list)
    memberships = defaultdict(set)
    for r in rows:
        key = (r["model"], r["stage"])
        if r["sample"] in memberships[key]:
            raise ValueError(f"Duplicate sample {r['sample']} in {key}")
        memberships[key].add(r["sample"])
        native, converted, label = (float(r[k]) for k in ("native", "converted", "reference"))
        expected = (native - label, converted - native, converted - label)
        if not all(
            math.isfinite(v) and math.isclose(float(r[k]), v, abs_tol=1e-12, rel_tol=0)
            for k, v in zip(ERRORS, expected)
        ):
            raise ValueError("Signed error components disagree")
        grouped[key + ("ALL",)].append(r)
        grouped[key + (r["source"],)].append(r)
    if set(memberships) != {
        ("R1", "simulator"),
        ("R1", "physical"),
        ("ResNet18", "standard_int8"),
        ("ResNet18", "full_neural_int16"),
    }:
        raise ValueError("Unexpected measurement stages")
    results = []
    for (model, stage, source), group in sorted(grouped.items()):
        measured = {
            "model": model,
            "stage": stage,
            "source": source,
            "sources": len({r["source"] for r in group}),
            "samples": len(group),
            "nuclei": sum(int(r["nuclei"]) for r in group),
        }
        if source == "ALL":
            expected = (3, 22, 2058) if model == "R1" else (2, 24, 2400)
            if (measured["sources"], measured["samples"], measured["nuclei"]) != expected:
                raise ValueError("Population changed")
        for field in ERRORS:
            values = [float(r[field]) for r in group]
            measured[field + "_mean"] = mean(values)
            measured[field + "_mae"] = mean(map(abs, values))
        measured["change_in_label_mae"] = (
            measured["converted_minus_label_mae"] - measured["native_minus_label_mae"]
        )
        results.append(measured)
    return results


def encoded(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--data-root", type=Path, help="Rebuild from five original sealed tables")
    action.add_argument(
        "--verify", type=Path, help="Recompute summaries from the portable sample table"
    )
    parser.add_argument("--out", type=Path, help="New output directory when rebuilding")
    args = parser.parse_args()
    if args.verify:
        if args.out:
            parser.error("--out is only used with --data-root")
        with (args.verify / TABLE).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if encoded(summaries(rows)) != (args.verify / SUMMARY).read_bytes():
            raise ValueError("Published summaries differ from the paired sample data")
        print("Verified 92 sample-stage records across two distinct source panels.")
    else:
        if not args.out:
            parser.error("Supply a fresh --out directory")
        rows = assemble(args.data_root)
        tables = {TABLE: encoded(rows), SUMMARY: encoded(summaries(rows))}
        args.out.mkdir(parents=True, exist_ok=False)
        for name, content in tables.items():
            (args.out / name).write_bytes(content)


if __name__ == "__main__":
    main()
