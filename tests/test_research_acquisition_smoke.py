import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def module():
    path=Path(__file__).resolve().parents[1]/"scripts/windows/research_resnet_acquisition_smoke.py"
    spec=importlib.util.spec_from_file_location("research_smoke",path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_prepared_smoke_rechecks_membership_and_actual_packed_tensor(tmp_path,monkeypatch):
    smoke=module()
    p=tmp_path/"input-00000.npy"
    np.save(p,np.zeros(smoke.transport.SHAPE,np.float32))
    digest=smoke.sha256_file(p)
    row={"item_id":smoke.CASE,"tensor":p.name,"tensor_sha256":digest}
    monkeypatch.setattr(smoke.worker,"checked_plan",lambda *args:({"rows":[row]},b"nef"))
    with pytest.raises(ValueError,match="packing differs"):
        smoke.plan_check(tmp_path,tmp_path/"p","digest",{"input_sha256":digest})
    row["item_id"]="mismatched"
    with pytest.raises(ValueError,match="input changed"):
        smoke.plan_check(tmp_path,tmp_path/"p","digest",{"input_sha256":digest})


def test_execution_denies_unmatched_preflight_before_starting_plus(tmp_path,monkeypatch):
    from types import SimpleNamespace
    smoke=module()
    p=tmp_path/"preflight.json"
    p.write_text(json.dumps({"passed":True}))
    monkeypatch.setattr(smoke,"original",lambda *args:(tmp_path/"historical",{}))
    monkeypatch.setattr(smoke.subprocess,"run",lambda *args:pytest.fail("must not reach a subprocess"))
    args=SimpleNamespace(data_root=tmp_path,preflight_receipt=p,preflight_sha256="wrong")
    with pytest.raises(ValueError,match="Different prospective preflight receipt"):
        smoke.execute(args,{})
