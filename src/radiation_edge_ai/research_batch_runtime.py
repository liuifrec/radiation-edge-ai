"""Load the released Spotiflow checkpoint or its registered two-head ONNX graph once."""
from importlib.metadata import version
from pathlib import Path

from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.hardware import pretrained_models, spotiflow

MODEL = "spotiflow/general@full_int16_transport"


class SpotiflowCPU:
    def __init__(self, model, backend, root):
        import torch
        import yaml

        if model != MODEL or backend not in ("onnx", "pytorch"):
            raise ValueError("Select Spotiflow general and the ONNX or PyTorch CPU backend")
        name, variant = model.split("@")
        record = pretrained_models.model_record(name, variant=variant)
        if record["provenance"]["software_version"] != version("spotiflow"):
            raise ValueError("Install the registered Spotiflow release")
        paths = {}
        required = ["thresholds.yaml", "config.yaml", "best.pt"] if backend == "pytorch" else ["thresholds.yaml", "onnx"]
        for key in required:
            paths[key] = pretrained_models.verified_artifact(record, key, root)
        self.threshold = record["threshold"]
        if yaml.safe_load(paths["thresholds.yaml"].read_bytes())["prob_thresh_best"] != self.threshold:
            raise ValueError("Threshold differs from the released checkpoint")
        self.backend = backend
        self.identity = {
            "artifacts": {k: record["artifacts"][k]["sha256"] for k in paths},
            "weights_sha256": record["artifacts"]["best.pt"]["sha256"],
            "spotiflow": version("spotiflow"), "torch": torch.__version__, "numpy": version("numpy"),
            "threshold": self.threshold, "adapter_sha256": sha256_file(Path(spotiflow.__file__)),
            "loader_sha256": sha256_file(Path(__file__)), "provider": "cpu",
        }
        torch.set_num_threads(2)
        if backend == "pytorch":
            from spotiflow.model import Spotiflow

            folder = paths["best.pt"].parent
            if any(path != folder / key for key, path in paths.items()):
                raise ValueError("The registered release files must share the upstream checkpoint folder")
            self.core = spotiflow.neural_core(Spotiflow.from_folder(folder, which="best", map_location="cpu").eval())
        else:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            self.names = record["outputs"]
            self.session = ort.InferenceSession(str(paths["onnx"]), options, providers=["CPUExecutionProvider"])
            if [x.name for x in self.session.get_outputs()] != self.names:
                raise ValueError("Unexpected ONNX output descriptors")
            self.identity.update(onnxruntime=ort.__version__, provider=self.session.get_providers())

    def predict(self, tensor):
        if self.backend == "onnx":
            return spotiflow.join_heads(*self.session.run(self.names, {"input": tensor}))
        import torch

        with torch.inference_mode():
            return self.core(torch.from_numpy(tensor)).numpy()
