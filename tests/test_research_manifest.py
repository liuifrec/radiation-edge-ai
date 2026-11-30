import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from radiation_edge_ai import research_assay_batch as app
from radiation_edge_ai.research_manifest import load_acquisitions


def specimens(root):
    src=root/"microscope"
    src.mkdir()
    for name,stem in (("fitc","well1_proj"),("dapi","well1_DAPI")):
        (src/name).mkdir()
        np.save(src/name/(stem+".npy"),np.ones((24,24),np.uint16))
    (src/"acquisition.json").write_text(json.dumps(dict(sample_id="well1",source_id="donor-1",dose_gy=.2)))
    return src


def test_folder_pairs_channels_and_authenticates_files(tmp_path):
    src=specimens(tmp_path)
    (r,)=load_acquisitions(src,app.NASA)
    assert r["item_id"]=="well1" and r["fitc_sha256"] and r["dose_gy"]==.2
    np.save(src/"dapi/unpaired.npy",np.zeros((4,4)))
    with pytest.raises(ValueError,match="matching"):
        load_acquisitions(src,app.RESNET16)


def test_conflicting_source_and_missing_pixel_size(tmp_path):
    p=tmp_path/"x.csv"
    p.write_text("item_id,sample_id,source_id,image\n1,a,b,whatever.jpg\n")
    with pytest.raises(ValueError,match="0.26"):
        load_acquisitions(p,app.DNAI)
    src=specimens(tmp_path)
    pairs=load_acquisitions(src,app.NASA)
    with p.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows([pairs[0],dict(pairs[0],item_id="second",source_id="other")])
    with pytest.raises(ValueError,match="inconsistent"):
        load_acquisitions(p,app.NASA)


def test_cancel_resume_same_identified_model(tmp_path,monkeypatch):
    src=specimens(tmp_path)
    args=SimpleNamespace(model=app.NASA,input=src,data_root=tmp_path,out=tmp_path/"result",
                         resume=False,cancel_file=tmp_path/"stop")
    class Runtime:
        loads=0
        identity={"provider":"double"}
        def __init__(self,*args):
            Runtime.loads+=1
        def infer(self,x):
            return np.asarray([x.mean()],np.float32)
    monkeypatch.setattr(app,"CPU",Runtime)
    args.cancel_file.touch()
    state=app.run(args)
    assert state["status"]=="cancelled" and Runtime.loads==0
    args.resume=True
    args.cancel_file=tmp_path/"unused"
    state=app.run(args)
    assert state["status"]=="complete" and state["completed"]==Runtime.loads==1
    assert (args.out/"case-00000/overlay.png").is_file() and not state["physical_execution"]
    receipt_hash = app.sha256_file(args.out/"receipt.json")
    assert app.run(args) == state and app.sha256_file(args.out/"receipt.json") == receipt_hash
    (src/"acquisition.json").write_text(json.dumps(dict(sample_id="other",source_id="donor-1")))
    with pytest.raises(ValueError,match="changed"):
        app.run(args)
