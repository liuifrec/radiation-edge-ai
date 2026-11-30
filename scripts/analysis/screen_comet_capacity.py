"""Inspect the released MATLAB object and measure the untrained nano architecture's size."""

import argparse
from collections import Counter
from importlib.metadata import distribution
from pathlib import Path

from radiation_edge_ai.comet_demo import file_hash, write_json
from radiation_edge_ai.comet_heads import numerical_runtime


def main():
    import scipy.io
    import torch
    from ultralytics.nn.tasks import SegmentationModel
    from ultralytics.utils import YAML

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fluorescence_mat", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    identity = file_hash(args.fluorescence_mat)
    if identity != "12a1b7540e0cbc8cfaa375422cc826700b083fa9493480c2ca251e60f873e2e5":
        raise ValueError("Unexpected released CometAnalyser checkpoint")
    runtime = numerical_runtime()
    content = scipy.io.loadmat(args.fluorescence_mat, struct_as_record=False)
    opaque = next(v[0] for v in content.values() if type(v).__name__ == "MatlabOpaque")
    workspace_bytes = content["__function_workspace__"].nbytes
    torch.manual_seed(0)
    torch.set_num_threads(1)
    path = distribution("ultralytics").locate_file("ultralytics/cfg/models/11/yolo11-seg.yaml")
    config = YAML.load(path)
    config.update(nc=2, scale="n")
    network = SegmentationModel(config, ch=3, nc=2, verbose=False).eval().fuse(verbose=False)
    count = sum(p.numel() for p in network.parameters())
    write_json(
        args.receipt,
        {
            "schema": "comet-lighter-capacity-v1",
            "runtime": runtime,
            "cometanalyser": {
                "checkpoint_sha256": identity,
                "bytes": args.fluorescence_mat.stat().st_size,
                "serialized_variable": opaque["s0"].decode(),
                "object_system": opaque["s1"].decode(),
                "class": opaque["s2"].decode(),
                "serialized_workspace_bytes": workspace_bytes,
                "native_reference": "requires MATLAB DAGNetwork inference",
            },
            "nano": {
                "source_yaml_sha256": file_hash(path),
                "scale": "n",
                "classes": 2,
                "status": "untrained architecture capacity only",
                "fused_parameter_elements": count,
                "dense_int8_parameter_bytes_scenario": count,
                "dense_int16_parameter_bytes_scenario": 2 * count,
                "modules": dict(Counter(type(module).__name__ for module in network.modules())),
                "scored_public_fields": 0,
                "assay_weight_identity": None,
                "compiled_memory": None,
            },
        },
    )


if __name__ == "__main__":
    main()
