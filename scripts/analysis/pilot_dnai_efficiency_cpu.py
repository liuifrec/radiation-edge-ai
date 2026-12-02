"""Compare two fixed ORT host-thread policies on the nine archived training windows."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
from radiation_edge_ai.audit_utils import sha256_file
from radiation_edge_ai.research_assay_batch import CPU, DNAI


def run(root, references, expected, out):
    if sha256_file(references) != expected:
        raise ValueError("CPU reference journal differs")
    ref = json.loads(references.read_bytes())["items"]["train_V0_1135"]
    src = root/"scratch/local_kl720_application_20261202_r01"
    tensors, outputs = [], []
    for i, tensor_hash in enumerate(ref["tensor_bytes_sha256"]):
        tensor = np.load(src/"dnai_training_live/inputs"/f"input-{i:05d}.npy", allow_pickle=False)
        name = f"logits/00_{i:02d}_field.npy"
        archive = src/"dnai_training_cpu/case-00000"/name
        if hashlib.sha256(tensor.tobytes()).hexdigest() != tensor_hash or sha256_file(archive) != ref["files"][name]:
            raise ValueError(f"Window {i} no longer matches its archive")
        tensors.append(tensor)
        outputs.append(np.load(archive, allow_pickle=False))
    if len(tensors) != 9:
        raise ValueError("Expected one complete field")
    rows = []
    for pair, limited in ((1,False),(1,True),(2,True),(2,False)):
        session = CPU(DNAI,root,limited_threads=limited)
        elapsed, core, exact = [], [], []
        for tensor, reference in zip(tensors,outputs):
            tic, start = time.perf_counter(), time.process_time()
            value = session.infer(tensor)
            core.append(time.process_time()-start)
            elapsed.append(time.perf_counter()-tic)
            exact.append(value.dtype == reference.dtype and np.array_equal(value,reference))
        rows.append({"pair":pair,"limited":limited,"wall_s":sum(elapsed),"process_cpu_s":sum(core),
                     "exact_windows":exact,"runtime":session.identity})
        del session
    ratios = {}
    for metric in ("wall_s","process_cpu_s"):
        paired=[]
        for pair in (1,2):
            arms={r["limited"]: r[metric] for r in rows if r["pair"] == pair}
            paired.append(arms[True]/arms[False])
        ratios[metric] = statistics.median(paired)
    admitted = (all(all(r["exact_windows"]) for r in rows)
                and min(ratios.values()) <= .90 and max(ratios.values()) <= 1.20)
    with out.open("x", encoding="utf8") as stream:
        json.dump({"reference_sha256":expected,"runs":rows,"paired_median_ratios":ratios,"admitted":admitted},stream,indent=2)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("references",type=Path)
    p.add_argument("reference_sha256")
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.root,a.references,a.reference_sha256,a.out)

