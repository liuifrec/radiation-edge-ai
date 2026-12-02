"""Quantize the admitted deepBlink graph once and export its disjoint engineering outputs."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


IMAGE = "sha256:2207d99c9f78deef90647a3da3047ec3f7942ec689385a586fee476f77e89041"
INPUTS_SHA256 = "42586d94b2b4797712743ec4ad7ab2fb4a4b9475af26e4a4a8b07b083123bdbf"
REGISTERED_BIE = "6e12319b2339de44aa7fc4f72d5fc5ca4c3d1cf90321304dfef7e372e9ea9cb6"
POLICY = Path(__file__).resolve().parent.parent / "docs/DEEPBLINK_FIXED_POOLING_PTQ_V1.json"


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def inputs(directory, expected_digest, policy_file):
    path = directory / "receipt.json"
    if expected_digest != INPUTS_SHA256 or sha(path) != expected_digest:
        raise ValueError("Prepared input and native parity receipt changed")
    receipt, policy = read(path), read(policy_file)
    policy_sha = hashlib.sha256(policy_file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if (receipt["status"] != "passed" or receipt["policy_sha256"] != policy_sha
            or receipt["archive_sha256"] != policy["archive"]["sha256"]):
        raise ValueError("Missing source, policy or native FP32 admission")
    seen = set()
    for role in ("calibration", "engineering"):
        split = policy[role]
        expected = [f"{split['split']}_{((2*i+1)*split['size'])//(2*split['count']):03d}" for i in range(split["count"])]
        if [r["id"] for r in receipt[role]] != expected:
            raise ValueError("Unexpected calibration or development split membership")
        for r in receipt[role]:
            if r["source_sha256"] in seen:
                raise ValueError("Repeated source image across pilot groups")
            seen.add(r["source_sha256"])
    if [r["id"] + ".npz" for r in receipt["radiation"]] != policy["radiation_witnesses"]:
        raise ValueError("Historical transfer membership changed")
    return receipt, policy


def tensor(directory, entry):
    path = directory / (entry["id"] + ".npy")
    if sha(path) != entry["input_sha256"]:
        raise ValueError("Prepared input differs: " + entry["id"])
    arr = np.load(str(path), allow_pickle=False)
    if arr.shape != (1, 256, 256, 1) or arr.dtype != np.float32 or not np.isfinite(arr).all():
        raise ValueError("Invalid fixed-shape normalized crop")
    return arr


def worker(digest, resume_sha=None):
    import ktc
    import onnx

    source, out = Path("/inputs"), Path("/evidence")
    gate, policy = inputs(source, digest, Path("/policy.json"))
    graph = Path("/model/optimized.onnx")
    if sha(graph) != policy["optimized_sha256"]:
        raise ValueError("Unrecognized optimized graph")
    report = {"model": policy["id"], "inputs_sha256": digest, "graph_sha256": sha(graph),
              "physical_execution": False, "stage": "training_calibration", "status": "started", "rows": []}
    try:
        report["calibration_ids"] = [r["id"] for r in gate["calibration"]]
        bie = out / "fixed_pooling_int8.bie"
        checkpoint = {}
        if resume_sha:
            previous = Path("/previous")
            checkpoint = read(out / "checkpoint.json")
            if (sha(out / "checkpoint.json") != resume_sha or checkpoint["inputs_sha256"] != digest
                    or sha(previous / bie.name) != checkpoint["bie_sha256"]):
                raise ValueError("Changed readout checkpoint or BIE")
            shutil.copyfile(str(previous / bie.name), str(bie))
            (out / "kneron_flow").mkdir()
            for name in ("model_fx_report.json", "input.kdp720.scaled.bie"):
                shutil.copyfile(str(previous/"kneron_flow"/name), str(out/"kneron_flow"/name))
            report["resumed_from_checkpoint_sha256"] = resume_sha
        else:
            model = ktc.ModelConfig(32796, "0002", "720", onnx_model=onnx.load(str(graph)))
            calibration = [tensor(source, r) for r in gate["calibration"]]
            produced = model.analysis({"image": calibration}, threads=2, output_dir=str(out / "kneron_flow"))
            if not produced or not Path(produced).is_file():
                raise ValueError("Vendor analysis returned no BIE")
            shutil.copyfile(str(produced), str(bie))
        report.update(stage="bie_readout", bie_sha256=sha(bie))
        for entry in gate["engineering"] + gate["radiation"]:
            item = {"id": entry["id"], "input_sha256": entry["input_sha256"]}
            report["rows"].append(item)
            arr = tensor(source, entry)
            for kind in ("float", "fixed"):
                path = out / (entry["id"] + "_" + kind + ".npy")
                if path.name in checkpoint.get("files", {}):
                    old = Path("/previous") / path.name
                    if sha(old) != checkpoint["files"][path.name]:
                        raise ValueError("Changed prior simulator output")
                    shutil.copyfile(str(old), str(path))
                    value = np.load(str(path), allow_pickle=False)
                else:
                    result, = ktc.kneron_inference([arr], input_names=["image"], bie_file=str(bie), platform=720, data_type=kind)
                    value = np.asarray(result)
                    np.save(str(path), value, allow_pickle=False)
                item[kind + "_shape"] = list(value.shape)
                item[kind + "_dtype"] = str(value.dtype)
                item[kind + "_sha256"] = sha(path)
        report["status"] = "complete"
    except (Exception, SystemExit) as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        (out/"worker.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


def run(args):
    gate, _ = inputs(args.inputs, args.inputs_sha256, POLICY)
    if bool(args.resume) != bool(args.bie_sha256):
        raise ValueError("Supply the prior directory and exact BIE digest together")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "work").mkdir()
    cmd = ["docker","run","--rm","--pull","never","--network","none","--cpus","2","--memory","3g",
           "--memory-swap","3g","-v",f"{args.placement.resolve()}:/model:ro",
           "-v",f"{args.inputs.resolve()}:/inputs:ro","-v",f"{Path(__file__).resolve()}:/pilot.py:ro",
           "-v",f"{POLICY}:/policy.json:ro","-v",f"{out}:/evidence","-w","/evidence/work",
           "--entrypoint","/usr/bin/timeout",IMAGE,"-k","10","900","/workspace/miniconda/bin/python",
           "-B","-u","/pilot.py","--worker",args.inputs_sha256]
    if args.resume:
        previous = args.resume.resolve(strict=True)
        prior = read(previous / "launch.json")
        if (prior["returncode"] == 0 or prior["inputs_sha256"] != args.inputs_sha256
                or sha(previous / "fixed_pooling_int8.bie") != args.bie_sha256
                or args.bie_sha256 != REGISTERED_BIE):
            raise ValueError("Resume requires an interrupted readout for the same BIE and inputs")
        saved = {}
        for row in gate["engineering"] + gate["radiation"]:
            for kind in ("float", "fixed"):
                path = previous / (row["id"] + "_" + kind + ".npy")
                if path.is_file():
                    value = np.load(path, allow_pickle=False)
                    if value.shape != (1,64,64,3) or not np.isfinite(value).all():
                        raise ValueError("Unfinished prior simulator output: " + path.name)
                    saved[path.name] = sha(path)
        checkpoint = {"inputs_sha256": args.inputs_sha256, "bie_sha256": args.bie_sha256,
                      "prior_launch_sha256": sha(previous/"launch.json"), "files": saved}
        destination = out / "checkpoint.json"
        destination.write_text(json.dumps(checkpoint, indent=2)+"\n", encoding="utf-8")
        cmd[3:3] = ["-v",f"{previous}:/previous:ro"]
        cmd.append(sha(destination))
    with (out/"vendor.log").open("xb") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    report = {"command": cmd, "returncode": rc, "inputs_sha256": args.inputs_sha256,
              "worker_sha256": sha(out/"worker.json") if (out/"worker.json").is_file() else None,
              "log_sha256": sha(out/"vendor.log")}
    (out/"launch.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return rc


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for key in ("placement", "inputs", "output"):
            parser.add_argument(key, type=Path)
        parser.add_argument("--inputs-sha256", required=True)
        parser.add_argument("--resume", type=Path, help="Reuse complete outputs and skip PTQ after a readout timeout")
        parser.add_argument("--bie-sha256", help="Expected exact BIE in the interrupted run")
        raise SystemExit(run(parser.parse_args()))
