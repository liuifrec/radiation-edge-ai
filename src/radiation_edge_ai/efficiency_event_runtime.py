"""Host adapters for the released CPU sessions and a single isolated PLUS worker."""
import json
import subprocess
from time import perf_counter_ns

import numpy as np

from .audit_utils import sha256_file
from .efficiency_reference import checked
from .hardware.deployment_catalogue import DNAI, SPOT
from .research_batch import _json


class Runtime:
    def __init__(self, args, events, refs, out):
        self.model = args.model
        self.out = out
        self.child = None
        self.index = 0
        self.rows = []
        self.cpu = None
        self.identity = {}
        if args.backend == "cpu":
            if args.model == SPOT:
                from .research_batch_runtime import SpotiflowCPU
                self.cpu = SpotiflowCPU(args.model, "onnx", args.data_root)
                self.threshold = self.cpu.threshold
            else:
                from .research_assay_batch import CPU
                self.cpu = (CPU(args.model, args.data_root, limited_threads=True)
                            if args.dnai_limited_threads else CPU(args.model, args.data_root))
            self.identity = self.cpu.identity
            return
        checked(args.execute and args.plus_python, "KL720 needs --execute and --plus-python")
        if args.model == SPOT:
            import yaml
            from .hardware.pretrained_models import model_record, verified_artifact
            record = model_record("spotiflow/general", variant="full_int16_transport")
            path = verified_artifact(record, "thresholds.yaml", args.data_root)
            self.threshold = record["threshold"]
            checked(yaml.safe_load(path.read_bytes())["prob_thresh_best"] == self.threshold, "Spot threshold differs")
        requests = []
        for event_id, item in events:
            ref = refs[item["item_id"]]
            for normalized, packed in zip(ref["tensor_bytes_sha256"], ref["packed_sha256"]):
                requests.append({"event_id":event_id, "tensor_bytes_sha256":normalized, "packed_sha256":packed})
        spec = out / "usb_schedule.json"
        _json(spec, {"schema":"efficiency_usb_schedule_v1", "model":args.model, "requests":requests,
                     "offline_guard":args.offline_guard,"interval_s":args.interval_s})
        cmd = [str(args.plus_python.resolve(strict=True)), "-B", "-u", "-m", "radiation_edge_ai.efficiency_plus",
               "--data-root", str(args.data_root), "--spec", str(spec), "--spec-sha256", sha256_file(spec), "--execute"]
        if args.port is not None:
            cmd += ["--port", str(args.port)]
        if args.offline_guard:
            cmd.append("--offline-guard")
        self.log = (out/"plus.log").open("x", encoding="utf-8")
        try:
            self.child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                          text=True, encoding="utf-8", bufsize=1)
            self.identity = self.read("ready")["identity"]
        except BaseException:
            self.close()
            raise

    def read(self, kind):
        for line in self.child.stdout:
            if line.startswith("EFFICIENCY "):
                value = json.loads(line[len("EFFICIENCY "):])
                checked(value["kind"] == kind, f"PLUS worker rejected request: {value}")
                return value
            self.log.write(line)
            self.log.flush()
        raise RuntimeError("PLUS worker ended before replying; see plus.log and transport/receipt.json")

    def infer(self, value):
        tick = perf_counter_ns()
        if self.cpu is not None:
            result = self.cpu.predict(value) if self.model == SPOT else self.cpu.infer(value)
            row = {"cpu_forward_ms":(perf_counter_ns()-tick)/1e6}
        else:
            folder = self.out / "transport"
            path = folder / f"input-{self.index:05d}.npy"
            np.save(path, value, allow_pickle=False)
            message = {"index":self.index, "tensor_sha256":sha256_file(path)}
            self.child.stdin.write(json.dumps(message)+"\n")
            self.child.stdin.flush()
            response = self.read("output")
            row = response["row"]
            checked(response["index"] == self.index and row["tensor_sha256"] == message["tensor_sha256"]
                    and row["output"] == f"output-{self.index:05d}.npy", "Different PLUS response or input")
            output = folder / row["output"]
            raw = folder / f"{self.index:05d}.bin"
            checked(sha256_file(output) == row["output_sha256"] and sha256_file(raw) == row["raw"]["allocation"]["sha256"],
                    "Archived PLUS output or received allocation differs")
            result = np.load(output, allow_pickle=False)
            row["transport_index"] = self.index
        self.rows.append(row)
        self.index += 1
        return result

    predict = infer

    def close(self):
        if self.child is None:
            if hasattr(self, "log") and not self.log.closed:
                self.log.close()
            return
        try:
            if self.child.poll() is None:
                try:
                    self.child.stdin.write('{"stop":true}\n')
                    self.child.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
            self.child.stdin.close()
            rc = self.child.wait(timeout=45)
        finally:
            self.child.stdout.close()
            self.log.close()
        checked(rc == 0, f"PLUS worker exited {rc}")


def scientific_event(model, row, runtime, directory):
    if model == SPOT:
        from .research_batch import _infer
        return _infer(row, runtime, directory)
    from .research_assay_batch import burden, field
    return field(row, runtime, directory, save_probabilities=True) if model == DNAI else burden(row, runtime, directory)
