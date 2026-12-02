"""Decode, authenticate and preview a paced, masked microscopy stream alongside inference."""
import json
import threading
from pathlib import Path
from time import thread_time_ns

import numpy as np
from PIL import Image

from .audit_utils import sha256_file
from .efficiency_event_clock import clock_ns, resources
from .efficiency_reference import checked
from .hardware.pretrained_infer import read_plane
from .research_batch import _json, _plan


class Companion:
    def __init__(self, args, folder):
        path = args.companion_input.resolve(strict=True)
        checked(sha256_file(path) == args.companion_sha256, "Companion input manifest differs")
        self.items = _plan(path)
        checked(all(r["mask"] and r["channel"] == "FITC_53BP1" for r in self.items),
                "Companion requires the complete registered fluorescence and target-mask stream")
        self.args, self.folder = args, folder
        self.folder.mkdir()
        self.stop = threading.Event()
        self.thread = None
        self.error = None
        self.state = {"schema":"efficiency_companion_v1", "scope":"TIFF image and target-mask ingest and preview",
                      "manifest_sha256":args.companion_sha256,"expected":args.events,"completed":0,
                      "unique_sources":len({self.items[i%len(self.items)]["item_id"] for i in range(args.events)}),
                      "status":"started","receipts":"events.jsonl"}

    def start(self, origin):
        self.thread = threading.Thread(target=self.work, args=(origin,),name="microscopy-companion")
        self.thread.start()

    def work(self, origin):
        from .efficiency_events import utc
        cpu_start = thread_time_ns()
        self.state["origin_ns"] = origin
        try:
            with (self.folder/"events.jsonl").open("x",encoding="utf-8") as journal:
                for i in range(self.args.events):
                    scheduled = origin + round(i*self.args.interval_s*1e9)
                    if self.stop.wait(max(0,(scheduled-clock_ns())/1e9)):
                        self.state["status"] = "stopped"
                        return
                    start, arrival_utc = clock_ns(), utc()
                    row = self.items[i % len(self.items)]
                    image, image_sha = read_plane(Path(row["image"]))
                    mask, mask_sha = read_plane(Path(row["mask"]))
                    checked((image_sha,mask_sha) == (row["image_sha256"],row["mask_sha256"])
                            and image.shape == mask.shape and image.dtype.kind in "uif" and mask.dtype.kind in "ui"
                            and (mask>=0).all() and np.any(mask == row["target_label"]), "Companion input differs")
                    low,high = np.percentile(image,[1,99.8])
                    contrast = np.clip((image.astype(np.float64)-low)/max(high-low,1e-12),0,1)
                    pixels = np.repeat((contrast*255).astype(np.uint8)[...,None],3,axis=2)
                    target = mask == row["target_label"]
                    pixels[...,2] = np.maximum(pixels[...,2],target.astype(np.uint8)*160)
                    destination = self.folder/f"preview-{i:06d}.png"
                    Image.fromarray(pixels).save(destination)
                    with Image.open(destination) as saved:
                        checked(saved.mode=="RGB" and np.array_equal(np.asarray(saved),pixels),
                                "Companion preview failed exact pixel verification")
                    digest = sha256_file(destination)
                    verified = clock_ns()
                    latency = (verified-scheduled)/1e9
                    later_due = self.args.events-1 if self.args.interval_s == 0 else min(
                        self.args.events-1,int((start-origin)/(self.args.interval_s*1e9)))
                    record = {"event_id":f"companion-{i:06d}","source_id":row["item_id"],"scheduled_ns":scheduled,
                              "capture_utc":None,"start_ns":start,"start_utc":arrival_utc,"verified_ns":verified,
                              "verified_utc":utc(),"success":True,"backlog_at_start":max(0,later_due-i),
                              "latency_s":latency,"deadline_missed":None if self.args.deadline_s is None else
                              latency>self.args.deadline_s,"image_sha256":image_sha,"mask_sha256":mask_sha,
                              "target_label":row["target_label"],"preview":destination.name,"preview_sha256":digest}
                    journal.write(json.dumps(record,allow_nan=False)+"\n")
                    journal.flush()
                    self.state["completed"] += 1
            self.state["status"] = "complete"
        except BaseException as exc:
            self.error = exc
            self.state.update(status="failed",failed_ordinal=self.state["completed"],error=repr(exc))
        finally:
            self.state["end_ns"] = clock_ns()
            self.state["companion_thread_cpu_s"] = (thread_time_ns()-cpu_start)/1e9
            _json(self.folder/"receipt.json",self.state)

    def finish(self, abort=False):
        if abort:
            self.stop.set()
        if self.thread:
            self.thread.join()
        if self.error:
            raise RuntimeError("Companion ingestion failed") from self.error


def alone(args, guard):
    from .efficiency_events import synchronize
    out = args.out.resolve()
    checked(args.data_root.resolve(strict=True) in out.parents, "Choose a fresh external output")
    out.mkdir(parents=True)
    worker = Companion(args,out/"companion")
    synchronize("start")
    start = resources()
    origin = clock_ns()
    try:
        worker.start(origin)
        worker.finish()
        worker.stop.wait(max(0,(origin+round(args.observation_s*1e9)-clock_ns())/1e9))
    finally:
        end = resources()
        synchronize("end")
        _json(out/"receipt.json",dict(worker.state,resident_start_resources=start,resident_end_resources=end,
                                     python_network_guard=guard))
    return worker.state
