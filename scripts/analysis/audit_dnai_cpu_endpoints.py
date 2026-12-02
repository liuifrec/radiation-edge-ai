"""Audit the DNAi thread pilot on its one registered public training field."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.dna_fiber.matching_sensitivity import greedy_iou_matching
from radiation_edge_ai.dna_fiber.research_reference_cpu import SHAPE
from radiation_edge_ai.research_assay_batch import CPU, DNAI, GRAPHS, processing_identity
from radiation_edge_ai.research_compare import load, member

FIELD = "train_V0_1135"
INDEX = "d6e70003cabecb0a89220aded37e5ae7476230d56957f560b7dc2b7afc8b8e97"
PILOT = "5e5976b3d0ed523167ad048137380ec97eacd575c4d25e3b5fda69c07e3c06a2"
# Primary CPU block 1, period 1, from the public 213-arm table.
RESIDENT_TRIAL = "3914ae0ea48d5ac77daaf3e5d02aa7bfdc06c97c2877a1c9c1177047e6c6709f"
ORIGINS = [(y, x) for y in (0, 256, 512) for x in (0, 256, 512)]
IMAGE = "data/dnai_public_v2/extracted/zenodo/train/images/V0/1135.png"
SCALE = 0.26


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def write_json(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def write_table(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def logit_name(index):
    return f"logits/00_{index:02d}_field.npy"


def values(path):
    array = np.load(path, allow_pickle=False)
    require(array.shape == SHAPE and array.dtype == np.float32 and np.isfinite(array).all(),
            "Expected one finite float32 NCHW window")
    return array


def resident_probabilities(campaign, ref):
    folder = campaign / "trials/dnai-resident-primary-01-1-cpu"
    trial = load(member(folder, "trial.json", RESIDENT_TRIAL))
    require(trial["model"] == DNAI and trial["backend"] == "cpu" and trial["qualification"] == "contract_valid",
            "Different resident comparator")
    product = folder / "product"
    events = member(product, "events.jsonl", trial["event_journal_sha256"])
    first = json.loads(events.read_bytes().splitlines()[0])
    require(first["success"] and first["source_id"] == FIELD and first["event_id"] == "event-000000",
            "Different resident event")
    prefix = "events/event-000000/"
    require(all(first["retained"][prefix + k] == v for k, v in ref["files"].items()),
            "Resident CPU endpoints differ from archived reference")
    name = prefix + "probabilities.npy"
    return member(product, name, first["retained"][name])


def runtime(identity):
    return {k: v for k, v in identity.items() if k != "graph"}


def sources(root, campaign):
    refs = campaign / "refs01"
    index = load(member(refs, "index.json", INDEX))["dnai"]
    pilot = load(member(campaign, "pilot01/dnai_cpu_threads.json", PILOT))
    require(index["ids"] == [FIELD] and pilot["reference_sha256"] == index["cpu"], "Different pilot reference")
    cases, refs_by_arm = {}, {}
    for arm in ("cpu", "kl720"):
        journal = load(member(refs, f"dnai_{arm}.json", index[arm]))
        require(journal["model"] == DNAI and journal["backend"] == arm, "Different backend")
        ref = journal["items"][FIELD]
        receipt_file = member(root, journal["source_receipt"], journal["source_receipt_sha256"])
        receipt = load(receipt_file)
        require(receipt["status"] == "complete" and receipt["completed"] == 1, "Incomplete source field")
        item, = receipt["items"]
        case = receipt_file.parent / "case-00000"
        info = load(member(case, "case.json", item["case_sha256"]))
        require(info["input"]["item_id"] == FIELD and info["input"]["pixel_size_um"] == SCALE
                and info["input"]["image_sha256"] == ref["source_sha256"]["image"], "Different source field")
        member(root, IMAGE, ref["source_sha256"]["image"])
        windows = load(member(case, "windows.json", info["files"]["windows.json"]))
        require([(s["index"], s["y"], s["x"]) for s in windows] ==
                [(i, y, x) for i, (y, x) in enumerate(ORIGINS)], "Different window geometry")
        require([s["tensor_bytes_sha256"] for s in windows] == ref["tensor_bytes_sha256"], "Different inputs")
        for i, win in enumerate(windows):
            name = logit_name(i)
            require(win["logits_file"] == name and win["logits_sha256"] == ref["files"][name], "Different output")
        for name, hash_value in ref["files"].items():
            member(case, name, hash_value)
        if arm == "cpu":
            plan = load(member(case.parent, "plan.json", receipt["plan_sha256"]))
            require(plan["processing"] == processing_identity(DNAI), "Different reconstruction code or libraries")
            require(all(runtime(r["runtime"]) == runtime(receipt["runtime"]) for r in pilot["runs"]
                        if not r["limited"]), "Original CPU runtime differs")
        cases[arm], refs_by_arm[arm] = case, ref

    require(refs_by_arm["cpu"]["tensor_bytes_sha256"] == refs_by_arm["kl720"]["tensor_bytes_sha256"],
            "The two archives used different prepared inputs")
    require([(r["pair"], r["limited"]) for r in pilot["runs"]] ==
            [(1, False), (1, True), (2, True), (2, False)], "Unexpected pilot order")
    require(all(r["exact_windows"] == [not r["limited"]] * 9 for r in pilot["runs"]) and not pilot["admitted"],
            "Historical admission differs")
    member(root, *GRAPHS[DNAI])
    return pilot, cases, refs_by_arm


def recreate(root, out, pilot, cases, refs):
    # Only this subcommand calls ORT. Per-window identities authorize offline rescoring.
    expected = [runtime(r["runtime"]) for r in pilot["runs"] if r["limited"]]
    inputs = []
    for i, identity in enumerate(refs["cpu"]["tensor_bytes_sha256"]):
        a = values(cases["kl720"].parent / "inputs" / f"input-{i:05d}.npy")
        require(digest(a) == identity, "Prepared tensor changed")
        inputs.append(a)
    session = CPU(DNAI, root, limited_threads=True)
    require(expected == [runtime(session.identity)] * 2, "Restricted-thread CPU runtime differs")
    out.mkdir(parents=True, exist_ok=False)
    (out / "logits").mkdir()
    outputs = {}
    for i, tensor in enumerate(inputs):
        value = session.infer(tensor)
        require(value.shape == SHAPE, "Different output shape")
        name = logit_name(i)
        np.save(out / name, value, allow_pickle=False)
        outputs[name] = sha256_file(out / name)
    write_json(out / "diagnostic.json", {"field": FIELD, "kind": "fresh_restricted_thread_reconstruction",
               "pilot_sha256": PILOT, "index_sha256": INDEX, "runtime": runtime(session.identity),
               "tensor_bytes_sha256": refs["cpu"]["tensor_bytes_sha256"], "files": outputs})


def probability_metrics(reference, candidate, prefix):
    require(reference.shape == candidate.shape and np.isfinite(reference).all()
            and np.isfinite(candidate).all(), "Nonfinite values or different shapes")
    difference = np.abs(reference.astype(np.float64) - candidate)
    return {prefix + "_compared_values": difference.size,
            prefix + "_changed_values": int(np.count_nonzero(reference != candidate)),
            prefix + "_max_abs": float(difference.max()), prefix + "_mean_abs": float(difference.mean())}


def spatial_rows(arm, population, reference, candidate):
    matches = greedy_iou_matching(reference, candidate, threshold=0.5)
    left = {i for i, _, _ in matches}
    right = {j for _, j, _ in matches}
    pairs = [(i, j, iou, "matched") for i, j, iou in matches]
    pairs += [(i, None, None, "reference_only") for i in range(len(reference)) if i not in left]
    pairs += [(None, j, None, "candidate_only") for j in range(len(candidate)) if j not in right]
    results = []
    for i, j, iou, status in pairs:
        row = {"field": FIELD, "candidate": arm, "population": population, "status": status, "bbox_iou": iou}
        for side, index, objects in (("reference", i, reference), ("candidate", j, candidate)):
            obj = objects[index] if index is not None else None
            row[side + "_row_0based"] = index
            row[side + "_id"] = int(obj.fiber_id) if obj is not None else None
            row[side + "_valid"] = bool(obj.is_valid) if obj is not None else None
            row[side + "_bbox_xywh"] = " ".join(str(int(x)) for x in obj.bbox) if obj is not None else None
            row[side + "_red_um"] = SCALE * float(obj.red) if obj is not None else None
            row[side + "_green_um"] = SCALE * float(obj.green) if obj is not None else None
            row[side + "_green_red_ratio"] = float(obj.ratio) if obj is not None and np.isfinite(obj.ratio) else None
        for metric in ("red_um", "green_um", "green_red_ratio"):
            a, b = row["reference_" + metric], row["candidate_" + metric]
            row["delta_" + metric] = b - a if a is not None and b is not None else None
        results.append(row)
    return results


def reconstruct(folder, expected_mask=None, expected_table=None, expected_prob=None):
    import torch
    from dnafiber.inference import probas_to_segmentation
    from dnafiber.postprocess import refine_segmentation

    from radiation_edge_ai.dna_fiber.evaluate_bie_biological_fidelity_512 import (
        stitch_probabilities,
    )

    records = [{"window_index": i, "image_index": 0, "sample_id": "field", "y": y, "x": x}
               for i, (y, x) in enumerate(ORIGINS)]
    probs = stitch_probabilities(records, folder / "logits", "floating")
    mask = np.asarray(probas_to_segmentation(torch.from_numpy(probs)), dtype=np.uint8)
    require(mask.shape == (1024, 1024) and np.isin(mask, [0, 1, 2]).all(), "Invalid stitched field mask")
    fibers = refine_segmentation(mask)
    if expected_prob is not None:
        require(np.array_equal(probs.view(np.uint32), np.load(expected_prob, allow_pickle=False).view(np.uint32)),
                "Reconstructed probability bytes differ from archived field")
    if expected_mask is not None:
        with Image.open(expected_mask) as saved:
            require(np.array_equal(mask, np.asarray(saved)), "Reconstructed mask differs from archived field")
        exported = fibers.valid_copy().to_df(pixel_size=SCALE, img_name=FIELD).to_csv(index=False)
        require(exported.splitlines() == expected_table.read_text(encoding="utf8").splitlines(),
                "Regenerated fiber table differs from archived export")
    return probs, mask, fibers


def score(campaign, diagnostic, out, pilot, cases, refs):
    from radiation_edge_ai.dna_fiber.evaluate_bie_biological_fidelity_512 import (
        segmentation_metrics,
        softmax_np,
    )

    proof = load(diagnostic / "diagnostic.json")
    require(proof["pilot_sha256"] == PILOT and proof["index_sha256"] == INDEX and proof["field"] == FIELD
            and proof["kind"] == "fresh_restricted_thread_reconstruction"
            and proof["runtime"] == runtime(pilot["runs"][1]["runtime"])
            and proof["tensor_bytes_sha256"] == refs["cpu"]["tensor_bytes_sha256"]
            and set(proof["files"]) == {logit_name(i) for i in range(9)}, "Diagnostic identity differs")
    for name, checksum in proof["files"].items():
        member(diagnostic, name, checksum)
    cpu = cases["cpu"]
    physical = cases["kl720"]
    # The original research export did not save CPU probabilities. The first
    # resident primary CPU event kept the same logits and its full probability array.
    prob_file = resident_probabilities(campaign, refs["cpu"])
    cp, cm, cf = reconstruct(cpu, cpu / "classes.png", cpu / "fibers.csv", prob_file)
    out.mkdir(parents=True, exist_ok=False)
    windows, fields, instances = [], [], []
    for arm, folder in (("restricted_cpu_recreated", diagnostic), ("kl720_archived", physical)):
        if folder == physical:
            p, m, f = reconstruct(folder, folder / "classes.png", folder / "fibers.csv", folder / "probabilities.npy")
        else:
            p, m, f = reconstruct(folder)
            np.save(out / "restricted_probabilities.npy", p, allow_pickle=False)
            Image.fromarray(m).save(out / "restricted_classes.png")
            f.valid_copy().to_df(pixel_size=SCALE, img_name=FIELD).to_csv(out / "restricted_fibers.csv", index=False)
        for i, (y, x) in enumerate(ORIGINS):
            name = logit_name(i)
            a, b = values(cpu / name), values(folder / name)
            pa, pb = softmax_np(a), softmax_np(b)
            windows.append({"field": FIELD, "candidate": arm, "window_0based": i, "y_px": y, "x_px": x,
                            "tensor_sha256": proof["tensor_bytes_sha256"][i], "reference_npy_sha256": sha256_file(cpu / name),
                            "candidate_npy_sha256": sha256_file(folder / name), "logit_bytes_equal": digest(a) == digest(b),
                            **probability_metrics(a, b, "logit"), **probability_metrics(pa, pb, "probability"),
                            "argmax_changed_pixels": int(np.count_nonzero(pa.argmax(1) != pb.argmax(1))), "pixels": 512**2})
        valid = spatial_rows(arm, "valid", list(cf.valid_copy()), list(f.valid_copy()))
        all_fibers = spatial_rows(arm, "all", list(cf), list(f))
        instances.extend(valid + all_fibers)
        matched = [r for r in valid if r["status"] == "matched"]
        confusion = np.bincount(3 * cm.ravel() + m.ravel(), minlength=9).reshape(3, 3)
        row = {"field": FIELD, "candidate": arm, "pixels": cm.size, "pixel_size_um": SCALE,
               **probability_metrics(cp, p, "stitched_probability"),
               "stitched_argmax_changed_pixels": int(np.count_nonzero(cp.argmax(1) != p.argmax(1))),
               "class_mask_changed_pixels": int(np.count_nonzero(cm != m)), **segmentation_metrics(cm, m),
               **{f"mask_{i}_to_{j}": int(confusion[i, j]) for i in range(3) for j in range(3)},
               "reference_all": len(cf), "candidate_all": len(f), "reference_valid": len(cf.valid_copy()),
               "candidate_valid": len(f.valid_copy()), "valid_matched": len(matched),
               "valid_reference_only": sum(r["status"] == "reference_only" for r in valid),
               "valid_candidate_only": sum(r["status"] == "candidate_only" for r in valid),
               "all_matched_eligibility_changes": sum(r["reference_valid"] != r["candidate_valid"] for r in all_fibers
                                                      if r["status"] == "matched"),
               "min_valid_matched_iou": min((r["bbox_iou"] for r in matched), default=None),
               "reference_probability_sha256": sha256_file(prob_file),
               "candidate_probability_sha256": sha256_file(folder / "probabilities.npy" if folder == physical
                                                           else out / "restricted_probabilities.npy")}
        for metric in ("red_um", "green_um", "green_red_ratio"):
            differences = [abs(r["delta_" + metric]) for r in matched if r["delta_" + metric] is not None]
            row["matched_n_" + metric] = len(differences)
            row["matched_mae_" + metric] = float(np.mean(differences)) if differences else None
            row["matched_max_abs_" + metric] = max(differences, default=None)
        fields.append(row)
    historical = []
    for position, r in enumerate(pilot["runs"], 1):
        historical.append({"field": FIELD, "order": position, "block": r["pair"],
                           "setting": "restricted" if r["limited"] else "original",
                           "numerically_exact_windows": sum(r["exact_windows"]), "windows": 9,
                           "wall_s": r["wall_s"], "process_cpu_s": r["process_cpu_s"]})
    for metric in ("wall_s", "process_cpu_s"):
        ratios = []
        for block in (1, 2):
            by_setting = {r["setting"]: r[metric] for r in historical if r["block"] == block}
            ratios.append(by_setting["restricted"] / by_setting["original"])
        require(median(ratios) == pilot["paired_median_ratios"][metric], "Historical paired ratio differs")
    for name, rows in (("windows", windows), ("fields", fields), ("instances", instances), ("pilot_arms", historical)):
        write_table(out / (name + ".csv"), rows)
    write_json(out / "audit.json", {"field": FIELD, "unique_fields": 1, "unique_windows": 9,
               "pilot_sha256": PILOT, "index_sha256": INDEX, "diagnostic_sha256": sha256_file(diagnostic / "diagnostic.json"),
               "source_image_sha256": refs["cpu"]["source_sha256"]["image"],
               "runtime": proof["runtime"], "historical_admission": False,
               "historical_paired_median_ratios": pilot["paired_median_ratios"],
               "comparison_reference": "archived registered FP512 CPU",
               "new_inference": "one restricted CPU forward per window for nine windows; no device calls",
               "products": {p.name: sha256_file(p) for p in sorted(out.iterdir())}})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("recreate", "score"))
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--campaign", type=Path, required=True, help="Original efficiency evidence directory")
    p.add_argument("--diagnostic", type=Path, required=True)
    p.add_argument("--out", type=Path, help="New directory for the offline score")
    a = p.parse_args()
    root = a.data_root.resolve(strict=True)
    pilot, cases, refs = sources(root, a.campaign.resolve(strict=True))
    if a.action == "recreate":
        recreate(root, a.diagnostic, pilot, cases, refs)
    else:
        if a.out is None:
            p.error("score requires --out")
        score(a.campaign, a.diagnostic, a.out, pilot, cases, refs)


if __name__ == "__main__":
    main()
