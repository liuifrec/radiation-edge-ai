"""Time two previously qualified training cases in the pinned KL720 CSIM process scheduler."""
import hashlib
import json
import shutil
import tempfile
import threading
import time
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def claim_output(out):
    if any(out.iterdir()):
        raise FileExistsError(f"Use a fresh, empty benchmark directory: {out}")
    # Exclusive creation also arbitrates two launches that both observed an empty directory.
    with (out / "benchmark.started").open("x") as marker:
        marker.write("Two-witness CSIM probe\n")


def measure_resources(binary, done, measurements):
    while not done.is_set():
        count = 0
        for process in Path("/proc").glob("[0-9]*/exe"):
            try:
                count += process.resolve(strict=True) == binary
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
        measurements["peak_simulator_processes"] = max(measurements["peak_simulator_processes"], count)
        done.wait(1)


def main():
    out = Path("/out")
    claim_output(out)
    import jinja2
    from sys_flow import csim_utils, flow_constants
    from sys_flow.compiler_v2 import unpack_nefs

    from radiation_edge_ai.nasa_bps import kneron_verify_r1_v2_nef_vs_bie as scalar_parser

    sim_path = Path("/sim.json")
    if digest(sim_path) != "1706ad42edcf401b055077534e6839e63597449f783a0422ab70ebce4d60d59b":
        raise ValueError("Training reference receipt changed")
    sim = json.loads(sim_path.read_bytes())
    ids = ("BPSR1V2D_01501", "BPSR1V2D_06324")
    refs = {r["sample_id"]: r for r in sim["rows"]}
    nef = Path("/model.nef")
    if digest(nef) != sim["nef_sha256"] or not sim["passed"]:
        raise ValueError("Qualified NEF required")
    binary = Path(flow_constants.BIN_SET["csim"][720]).resolve(strict=True)
    if digest(binary) != sim["csim_binary_sha256"]:
        raise ValueError("CSIM executable changed")
    result = dict(passed=False, cases=[], training_cases=list(ids), nef_sha256=digest(nef),
                  sim_sha256=digest(sim_path), csim_sha256=digest(binary), program_sha256=digest(Path(__file__)),
                  scheduler_source_sha256=digest(Path(csim_utils.__file__)), peak_simulator_processes=0)
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        shutil.copyfile(str(nef), str(temp / "model.nef"))
        scalar_parser._install_nef_scalar_output_parser_compatibility()
        models, _ = unpack_nefs(temp / "model.nef", 720)
        (model_id, (folder, _)), = models.items()
        if int(model_id) != 32783:
            raise ValueError("Unexpected model ID")
        template = jinja2.Environment(loader=jinja2.FileSystemLoader(
            str(flow_constants.P_FLOW) + "/template")).get_template("run_csim_720.ini")
        jobs = {}
        for i, sid in enumerate(ids):
            sample = temp / sid
            sample.mkdir()
            packed = Path("/inputs") / (sid + ".bin")
            if digest(packed) != refs[sid]["sdk_input_sha256"]:
                raise ValueError("Training case packed input changed")
            ini = sample / "run_csim.ini"
            csim_utils.gen_csim_ini([packed], folder, 720, template=template, fn_ini=ini)
            jobs[i] = (sample, ini)
        done = threading.Event()
        sampler = threading.Thread(target=measure_resources, args=(binary, done, result), daemon=True)
        sampler.start()
        start = time.monotonic()
        try:
            command, completed = csim_utils.run_csim(jobs, binary, temp / "invocation.sh", n_thread=2)
        finally:
            done.set()
            sampler.join()
        result.update(pair_seconds=time.monotonic() - start, scheduler_command=command, returncode=completed.returncode)
        for name in ("stdout", "stderr"):
            data = getattr(completed, name)
            if data is not None:
                (out / (name + ".log")).write_bytes(data if isinstance(data, bytes) else data.encode())
        for sid in ids:
            row = refs[sid]
            files = {}
            for name in ("dma2seq_0.info", "dma2seq_0.seq", "dma2seq_0.seq.16B"):
                source = temp / sid / name
                if source.is_file():
                    shutil.copyfile(str(source), str(out / (sid + "_" + name)))
                    files[name] = digest(source)
            exact = len(files) == 3 and all(value == row["files"][name] for name, value in files.items())
            result["cases"].append(dict(sample_id=sid, carrier_hashes=files, raw_match=exact,
                                        historical_serial_seconds=row["simulator_seconds"]))
        result["passed"] = (completed.returncode == 0 and result["peak_simulator_processes"] == 2
                            and all(r["raw_match"] for r in result["cases"]))
        peak = Path("/sys/fs/cgroup/memory.peak")
        if peak.exists():
            result["container_peak_bytes"] = int(peak.read_text())
        with (out / "benchmark.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        if not result["passed"]:
            raise RuntimeError("Pair benchmark failed its process or carrier checks")


if __name__ == "__main__":
    main()
