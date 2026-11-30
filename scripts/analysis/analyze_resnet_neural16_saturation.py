"""Decompose existing development residuals for nuclei at the native scalar ceiling."""

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from math import fsum, isclose
from pathlib import Path
from statistics import mean

CAMPAIGN_SHA = "f073c717d44dc060a7dca98c840ddd7d38b2a86260c906631a12a59a46677c4f"


def digest(content):
    return hashlib.sha256(content).hexdigest()


def load_tables(campaign):
    seal = (campaign / "campaign_receipt.json").read_bytes()
    if digest(seal) != CAMPAIGN_SHA:
        raise ValueError("Development campaign receipt has changed")
    evidence = json.loads(seal)["evidence"]
    paths = {"predictions": "vendor/bie_nuclei.csv", "paired_nuclei": "paired_report/nucleus_pairs.csv",
             "paired_bags": "paired_report/bag_pairs.csv", "paired_deltas": "paired_report/matched_contrasts.csv"}
    tables = {}
    for key, relative in paths.items():
        raw = (campaign / relative).read_bytes()
        if digest(raw) != evidence[key]["sha256"]:
            raise ValueError(f"Development table identity failed for {relative}")
        tables[key] = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    return tables


def summaries(bags, contrasts):
    bag_residuals = [b["prediction"] - b["fp32"] for b in bags]
    contrast_residuals = [c["prediction"] - c["fp32"] for c in contrasts]
    return {
        "bag_signed_mean": mean(bag_residuals),
        "bag_mean_absolute_shift": mean(map(abs, bag_residuals)),
        "bag_max_absolute_shift": max(map(abs, bag_residuals)),
        "bag_mae_vs_reference": mean(abs(b["prediction"] - b["target"]) for b in bags),
        "contrast_signed_mean": mean(contrast_residuals),
        "contrast_mean_absolute_shift": mean(map(abs, contrast_residuals)),
        "contrast_max_absolute_shift": max(map(abs, contrast_residuals)),
        "positive_four_hour_contrasts": sum(c["prediction"] > 0 for c in contrasts if c["time"] == 4),
    }


def analyze(campaign):
    tables = load_tables(campaign)
    rows = {r["sample_id"]: r for r in tables["paired_nuclei"]}
    codes = tables["predictions"]
    if len(rows) != 2400 or len(codes) != 2400 or {r["sample_id"] for r in codes} != rows.keys():
        raise ValueError("Development nucleus membership mismatch")
    ceiling = (1 << 14) - 1
    hits, residuals, contributions = [], defaultdict(list), defaultdict(float)
    all_absolute_error = []
    for native in codes:
        r = rows[native["sample_id"]]
        bag, bie, fp32 = r["sample_name"], float(r["full_neural_int16"]), float(r["fp32"])
        if native["array_sha256"] != r["array_sha256"] or float(native["bie_burden"]) != bie:
            raise ValueError("Nucleus join failed")
        error = bie - fp32
        residuals[bag].append(error)
        all_absolute_error.append(abs(error))
        if int(native["bie_fixed_code"]) == ceiling:
            contributions[bag] += error
            hits.append(dict(sample_id=r["sample_id"], source=r["source_name"], bag=bag, fp32=fp32, bie=bie,
                             int8=float(r["standard_int8"]), code=ceiling, signed_residual=error))

    def measure(substitute):
        bags = {}
        for b in tables["paired_bags"]:
            name = b["sample_name"]
            count = len(residuals[name])
            original, fp = float(b["full_neural_int16"]), float(b["fp32"])
            if count != 100 or not isclose(original - fp, mean(residuals[name]), abs_tol=1e-12):
                raise ValueError("Reconstructed bag residual differs from frozen bag")
            adjustment = -contributions[name] / count if substitute else 0
            bags[name] = dict(prediction=original + adjustment, fp32=fp, target=float(b["nasa_target"]))
        contrasts = []
        for r in tables["paired_deltas"]:
            e, s = r["exposed_sample_name"], r["sham_sample_name"]
            contrast = bags[e]["prediction"] - bags[s]["prediction"]
            if not substitute and not isclose(contrast, float(r["full_neural_int16"]), abs_tol=1e-12):
                raise ValueError("Reconstructed contrast differs from frozen contrast")
            contrasts.append(dict(exposed=e, sham=s, prediction=contrast, fp32=float(r["fp32"]),
                                  time=float(r["hr_post_exposure"]), source=r["source_name"], radiation=r["particle_type"]))
        return bags, contrasts

    measured_bags, measured_contrasts = measure(False)
    hypothetical_bags, hypothetical_contrasts = measure(True)
    if len(measured_bags) != 24 or len(measured_contrasts) != 12 or len(hits) != 3:
        raise ValueError("Campaign panel shape or number at ceiling changed")
    affected = []
    for old, alt in zip(measured_contrasts, hypothetical_contrasts):
        if old["prediction"] != alt["prediction"]:
            affected.append(dict(old, fp32_substitution_contrast=alt["prediction"],
                                 signed_change=alt["prediction"] - old["prediction"]))
    for h in hits:
        b = h["bag"]
        h["nucleus_contribution_to_bag_residual"] = h["signed_residual"] / len(residuals[b])
        h["bag_residual"] = measured_bags[b]["prediction"] - measured_bags[b]["fp32"]
        h["fp32_substitution_bag"] = hypothetical_bags[b]["prediction"]
    observed = summaries(measured_bags.values(), measured_contrasts)
    hypothetical = summaries(hypothetical_bags.values(), hypothetical_contrasts)
    limit = hits[0]["bie"]
    return {"campaign_sha256": CAMPAIGN_SHA, "analysis_sha256": digest(Path(__file__).read_bytes()),
            "nuclei": len(rows), "bags": len(measured_bags), "contrasts": len(measured_contrasts),
            "native_signed_effective_width": 15, "native_radix": 12, "decoded_upper_code": limit,
            "fp32_above_decoded_upper_code": sum(float(r["fp32"]) > limit for r in rows.values()),
            "ceiling_hits": hits, "affected_contrasts": affected, "observed": observed,
            "ceiling_signed_contribution_to_overall_mean": fsum(h["signed_residual"] for h in hits) / len(rows),
            "ceiling_fraction_of_nucleus_absolute_error":
                fsum(abs(h["signed_residual"]) for h in hits) / fsum(all_absolute_error),
            "hypothetical_replace_only_three_by_original_fp32": hypothetical,
            "scope": "Known development residual decomposition. Pre-quantizer activations and true per-nucleus burden are unobserved."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Fresh external JSON file")
    args = parser.parse_args()
    report = analyze(args.campaign)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
