"""One training-only diagnostic. Pass the measured v5 layer 42 through the FP32
interior, round only layer 87 to its emitted grid, then run the unchanged heads.

Use the four original witnesses and frozen field limits. A shared failure can
show that this combination reproduces a discrepancy, never which operator
caused it. No outcome changes the failed v5 training decision.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import score_stardist_aligned_features as prior
import stardist_aligned as v5
import stardist_aligned_features as capture
from stardist_bie import POLICY_HASH, load_tensor, policy, read, sha, write
from stardist_stem_equalize import require

CONTROL = "d24dc458c0f7ef626b4860235dd213978e2eb3266eeee98cbd701fbaea612cca"
FIRST, LAST = prior.TAPS[42], prior.TAPS[87]


def signed(case, layer, tap):
    """Decode the authenticated compact signed capture in its own channel units."""
    stats = tap["activation"]
    blob = (case / f"tap-{layer['index']:02d}.bin").read_bytes()
    require(
        layer["index"] == tap["index"] == stats["index"]
        and stats["bits"] == 8
        and stats["dtype"] == "|i1"
        and hashlib.sha256(blob).hexdigest() == stats["native_signed_sha256"],
        "Changed signed activation",
    )
    words = np.frombuffer(blob, np.int8).reshape(layer["shape"])
    step = np.exp2(-np.asarray(stats["radix_per_channel"], np.float64)) / np.asarray(
        stats["scale_per_channel"], np.float64
    )
    require(
        step.shape == (words.shape[1],) and np.isfinite(step).all() and (step > 0).all(),
        "Different activation grid",
    )
    return words, step[None, :, None, None]


def distance(rounded, step, observed):
    """Compare integer codes so a one-step error cannot cross the boundary by rounding."""
    predicted = np.rint(rounded / step)
    require(
        predicted.shape == observed.shape
        and (predicted >= -128).all()
        and (predicted <= 127).all()
        and np.array_equal((predicted * step).astype(np.float32), rounded),
        "Off-grid replay",
    )
    delta = np.abs(predicted.astype(np.int16) - observed)
    return {
        "elements": delta.size,
        "mean_absolute_steps": float(delta.mean()),
        "peak_absolute_steps": int(delta.max()),
        "outside_one_step_count": int(np.count_nonzero(delta > 1)),
    }


def coupled(middle, direct, tail, pristine, measured, heads, control, grid):
    clean42, clean87 = pristine
    (unmodified,) = middle.run([LAST], {FIRST: clean42})
    require(
        unmodified.shape == clean87.shape
        and unmodified.dtype == clean87.dtype == np.float32
        and np.isfinite(unmodified).all()
        and unmodified.tobytes() == clean87.tobytes(),
        "Unmodified interior changed layer 87",
    )
    prior.exact(tail.run(heads, {LAST: unmodified}), control)
    (intermediate,) = middle.run([LAST], {FIRST: measured})
    baseline = direct.run(heads, {FIRST: measured})
    prior.exact(tail.run(heads, {LAST: intermediate}), baseline)
    rounded = prior.nearest_activation(intermediate, grid)
    return baseline, tail.run(heads, {LAST: rounded}), rounded


def bindings(campaign, root, follow, release):
    from radiation_edge_ai.mnfinder_screen import STAR_FILES

    control = follow / "stem-v5-features-control.json"
    folder = follow / "stem-v5-features"
    graph = root / "stem-v5/optimized.onnx"
    thresholds = release / "stardist-fluo/thresholds.json"
    require(sha(control) == CONTROL, "Changed historical control")
    old = read(control)
    require(
        sha(folder / "launch.json") == old["capture_launch_sha256"]
        and sha(folder / "mapping.json") == old["mapping_sha256"]
        and sha(Path(prior.__file__)) == old["script_sha256"]
        and sha(thresholds) == old["thresholds_sha256"] == STAR_FILES["thresholds.json"]
        and old["policy_sha256"] == POLICY_HASH
        and old["training_screen_passed"] is False,
        "Different replay, thresholds or policy",
    )
    plan = capture.verify(campaign, root, folder)
    parent, inputs, rows, _, _, descriptor = v5.training(campaign, root / "shared-step.json")
    prior.panel(plan, rows)
    require(
        sha(parent) == old["parent_sha256"]
        and sha(graph) == old["graph_sha256"] == plan["graph_sha256"]
        and all(
            plan[k] == old[k]
            for k in ("candidate", "training_sha256", "bie_sha256", "descriptor_sha256")
        )
        and [f["training_index"] for f in old["fields"]] == prior.INDICES,
        "Different v5 source or training panel",
    )
    return plan, old, graph, parent, inputs, descriptor, read(thresholds), folder


def run(campaign, release, root, follow):
    import onnx
    import onnxruntime as ort
    from check_stardist_kl720 import runtime
    from score_stardist_features import PUBLIC_HEADS, sessions
    from stardist_training_precision import nearest

    plan, old, graph, parent, inputs, desc, thresholds, folder = bindings(
        campaign, root, follow, release
    )
    heads = list(PUBLIC_HEADS)
    model = onnx.shape_inference.infer_shapes(onnx.load(str(graph)))
    middle, mid_sha = prior.suffix(model, FIRST, [LAST])
    direct, direct_sha = prior.suffix(model, FIRST, heads)
    tail, tail_sha = prior.suffix(model, LAST, heads)
    ancestor, names = runtime(parent)
    original, taps = sessions(graph, plan["layers"])
    limits = policy()["quantized"]
    fields = []
    for i, (row, previous) in enumerate(zip(plan["members"], old["fields"])):
        case = folder / f"case-{i:02d}"
        require(
            sha(case / "receipt.json") == previous["receipt_sha256"]
            and all(row[k] == previous[k] for k in ("id", "input_sha256", "source_group")),
            "Different captured field",
        )
        raw = load_tensor(inputs, row)
        projected, _ = nearest(raw, desc)
        feed = {desc["name"]: projected}
        expected = ancestor.run(names, {desc["name"]: raw})
        control = original.run(heads, feed)
        prior.exact(control, ancestor.run(names, feed))
        a, b, *observed = taps.run([FIRST, LAST, *heads], feed)
        prior.exact(observed, control)
        first, last = previous["taps"]
        code42, step42 = signed(case, plan["layers"][0], first)
        code87, step87 = signed(case, plan["layers"][1], last)
        baseline, joint, rounded = coupled(
            middle,
            direct,
            tail,
            (a, b),
            (code42 * step42).astype(np.float32),
            heads,
            control,
            last["activation"],
        )
        before = prior.compare(baseline, expected, control, thresholds, limits)
        require(all(first[k] == v for k, v in before.items()), "Prior tap-42 measures changed")
        result = prior.compare(joint, expected, control, thresholds, limits)
        failed = [k for k, ok in result["vs_unprojected_ancestor"]["checks"].items() if not ok]
        prior_checks = last["vs_unprojected_ancestor"]["checks"]
        fields.append(
            {
                "id": row["id"],
                "training_index": row["training_index"],
                "source_group": row["source_group"],
                "input_sha256": row["input_sha256"],
                "coupled": result,
                "failed_limits": failed,
                "shared_with_captured_87": [k for k in failed if not prior_checks[k]],
                "vs_captured_87": distance(rounded, step87, code87),
            }
        )
    return {
        "candidate": old["candidate"],
        "phase": "training_only_coupled_42_87",
        "scope": "Signed 42, FP32 interior, ideal grid at 87, FP32 heads. Four calibration fields.",
        "prior_control_sha256": CONTROL,
        "capture_launch_sha256": old["capture_launch_sha256"],
        "training_sha256": old["training_sha256"],
        "policy_sha256": POLICY_HASH,
        "thresholds_sha256": old["thresholds_sha256"],
        "graph_sha256": old["graph_sha256"],
        "script_sha256": sha(Path(__file__)),
        "onnxruntime": ort.__version__,
        "interior_sha256": mid_sha,
        "direct_sha256": direct_sha,
        "tail_sha256": tail_sha,
        "unmodified_controls_bitwise": True,
        "prior_42_reproduced": True,
        "fields": fields,
        "all_four_meet_field_limits": not any(f["failed_limits"] for f in fields),
        "training_screen_passed": old["training_screen_passed"],
        "qualified": False,
        "physical_execution": False,
        "bie_inference": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign", "release", "root", "follow", "output"):
        parser.add_argument(key, type=Path)
    args = vars(parser.parse_args())
    output = args.pop("output")
    require(output.parent.is_dir() and not output.exists(), "Choose a fresh output file")
    report = run(**args)
    write(output, report)
    for field in report["fields"]:
        print(field["training_index"], field["failed_limits"], field["vs_captured_87"])
