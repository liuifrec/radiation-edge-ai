"""Run the two gated vendor stages for the released 320-pixel StarDist FP32 candidate."""

import argparse
import json
import sys
import time
from pathlib import Path

ORIGINAL = "ef02de5ea8d40441a6a644f5c877eb331b56ea73a05bb664ed98f07afe7f8382"
ORIGINAL_PARITY = "02fd233f4f6259c3172f4c40b163f7e9db4b83d346f5a710d8ff96b55b31340a"
POLICY = "641fd146e61c7c402712fbcbfabef001b021bbd3a0e5918efc6d1e80910da9f0"
NATIVE = "5a42e053191a7efcc41dc6ae202c4464dfdd5e818662d0145dae43d3044201af"
PANEL = "6c878446db29ef1b095c31f32bf61aac67a2890de92c9d15e97549cdae9632a2"
WEIGHTS = "42202bd269c8106782316f1a2c75afb3f5ffa65e525c2e155ee0ced3a95da349"
REPEAT = "0a022e61a450b4e627809938bc8ecad6177c9394c197231215a510e420ea90d3"
REPEAT_PARITY = "c33115488529405f928061db1600908e87e1a5c24a2d70f2e2495e129abeb3c9"
QUALIFIED = {ORIGINAL_PARITY: ORIGINAL, REPEAT_PARITY: REPEAT}


def read(path):
    return json.loads(path.read_bytes())


def worker(mode, model_id):
    from radiation_edge_ai.nasa_bps import kneron_candidate_screen as sdk

    root = Path("/evidence")
    report = {
        "stage": "load vendor modules",
        "support_status": "unknown",
        "physical_execution": False,
    }
    try:
        onnx, ktc, optimizer = sdk._load_runtime()
        if mode == "optimize":
            report["stage"] = "check original ONNX"
            graph = onnx.load("/source/stardist.onnx")
            onnx.checker.check_model(graph)
            report["stage"] = "vendor optimizer"
            transform = optimizer.optimize if optimizer else ktc.onnx_optimizer.onnx2onnx_flow
            graph = transform(graph)
            onnx.checker.check_model(graph)
            onnx.save(graph, str(root / "optimized.onnx"))
            report.update(stage="optimized", graph=sdk.graph_summary(graph))
            return 0
        report["stage"] = "load parity-checked optimized graph"
        graph = onnx.load("/source/optimized.onnx")
        onnx.checker.check_model(graph)
        context = sdk.graph_cpu_context(graph, onnx)
        roots = [
            root / "work",
            Path("/data1/kneron_flow"),
            Path("/data1/compiler"),
            Path("/workspace/.tmp"),
            Path("/tmp"),
        ]
        before, started_ns = sdk.snapshot_artifacts(roots), time.time_ns()
        report["stage"] = "KL720 IP evaluation"
        with sdk._vendor_log(root / "evaluation.log"):
            result = ktc.ModelConfig(model_id, "0001", "720", onnx_model=graph).evaluate()
            print(result, flush=True)
        artifacts, rejected = sdk.harvest_artifacts(roots, before, started_ns, root / "artifacts")
        report.update(rejected_artifacts=rejected)
        report.update(
            sdk.classify_evidence(
                (root / "evaluation.log").read_text(errors="replace"), artifacts, context
            )
        )
        return sdk.EXIT_CODES[report["support_status"]]
    finally:
        if sys.exc_info()[1] is not None:
            report["error"] = repr(sys.exc_info()[1])
        (root / "vendor.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def screen(source, output, phase, optimized_parity):
    from screen_mndino_kl720 import IMAGE, run_screen, sha

    source, output = source.resolve(), output.resolve()
    if phase == "optimize":
        receipt, graph = source / "parity.json", source / "stardist.onnx"
        source_key = sha(receipt)
        if source_key not in QUALIFIED or sha(graph) != QUALIFIED[source_key]:
            raise ValueError("Expected the registered native-to-ONNX parity result and graph")
        stage = "KL720 vendor ONNX optimizer"
    else:
        receipt, graph = optimized_parity.resolve(), source / "optimized.onnx"
        provenance = read(source / "screen.json")
        source_key = provenance["export_receipt_sha256"]
        if not (
            provenance["stage"] == "KL720 vendor ONNX optimizer"
            and provenance["returncode"] == 0
            and provenance["image"] == IMAGE
            and source_key in QUALIFIED
            and provenance["onnx_sha256"] == QUALIFIED[source_key]
            and provenance["artifacts"]["optimized.onnx"] == sha(graph)
        ):
            raise ValueError("Expected the optimizer output from the registered original graph")
        stage = "KL720 IP screen"
    verified = read(receipt)
    fields = verified["fields"]
    if not (
        verified["passed"] is True
        and verified["policy_sha256"] == POLICY
        and verified["phase"] == ("onnx_fp32" if phase == "optimize" else "optimized_fp32")
        and verified["panel_sha256"] == PANEL
        and verified["native_sha256"] == NATIVE
        and verified["weight_sha256"] == WEIGHTS
        and verified["graph_sha256"] == sha(graph)
        and (source_key != REPEAT_PARITY or verified.get("ancestor_graph_sha256") == ORIGINAL)
        and len(fields) == 16
        and len({r["field"] for r in fields}) == 16
        and all(
            r["passed"]
            and set(r["heads"]) == {"probability", "distance"}
            and all(h["allclose"] for h in r["heads"].values())
            and r["original_vs_archive"]["passed"]
            and r["converted_vs_archive"]["passed"]
            for r in fields
        )
    ):
        raise ValueError("Incomplete StarDist neural-head or instance fidelity evidence")
    mode = "place-repeat-worker" if phase == "place" and source_key == REPEAT_PARITY else phase + "-worker"
    return run_screen(source, output, mode, sha(graph), receipt, script=__file__, stage=stage)


if __name__ == "__main__":
    if sys.argv[1:] in (["optimize-worker"], ["place-worker"], ["place-repeat-worker"]):
        sys.exit(worker(sys.argv[1].split("-")[0], 32804 if "repeat" in sys.argv[1] else 32803))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["optimize", "place"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--optimized-parity", type=Path)
    args = parser.parse_args()
    if (args.phase == "place") != bool(args.optimized_parity):
        parser.error("Only placement requires --optimized-parity PATH")
    sys.exit(screen(args.source, args.output, args.phase, args.optimized_parity))
