"""Offline device doubles exercise resident sequencing without importing Kneron PLUS."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from radiation_edge_ai import research_usb_worker as w


class Node:
    def __init__(self, shape, layout, radix, scale):
        self.data_layout = layout
        self.tensor_shape_info = NS(v1=NS(shape_npu=shape))
        self.quantization_parameters = NS(v1=NS(quantized_fixed_point_descriptor_list=[NS(radix=radix,scale=NS(value=scale))]))

    def get_member_variable_dict(self):
        entries = self.quantization_parameters.v1.quantized_fixed_point_descriptor_list
        return {"layout": self.data_layout, "shape": list(self.tensor_shape_info.v1.shape_npu),
                "quantization_parameters": {"data": {"quantized_fixed_point_descriptor_list":
                    {i: {"radix": entry.radix, "scale": entry.scale.value} for i, entry in enumerate(entries)}}}}


class Response:
    def __init__(self, number, nodes):
        self.header = {"product_id": 0x720, "inference_number": number, "crop_number": 0, "num_output_node": nodes}


class Simulator:
    def __init__(self, selected, bad_number=False):
        self.loads = []
        self.sends = []
        self.bad_number = bad_number
        self.core = NS(load_model=self.load_model)
        self.ModelTensorDataLayout = NS(KP_MODEL_TENSOR_DATA_LAYOUT_4W4C8B=1,KP_MODEL_TENSOR_DATA_LAYOUT_1W16C8BHL=2,
                                       KP_MODEL_TENSOR_DATA_LAYOUT_8W1C16B=3, KP_MODEL_TENSOR_DATA_LAYOUT_1W16C8B=4,
                                       KP_MODEL_TENSOR_DATA_LAYOUT_16W1C8B=5)
        self.ChannelOrdering = NS(KP_CHANNEL_ORDERING_CHW=1, KP_CHANNEL_ORDERING_DEFAULT=0)
        self.GenericDataInferenceDescriptor = self.GenericInputNodeData = NS
        inp = Node(w.INPUT_SHAPES[selected],1 if selected in (w.NASA, w.DNAI) else 2,
                   {w.NASA:7,w.RESNET16:15,w.SPOT:14,w.DNAI:5}[selected],1.)
        outs = ([Node((1,1,128,128),3,10,1.8784334659576416),Node((1,3,128,128),3,14,1.7976793050765991)]
                if selected==w.SPOT else [Node(w.SINGLE,3,13,w.neural16.SCALE)])
        if selected == w.DNAI:
            outs = [Node(w.INPUT_SHAPES[selected], 5, *w.DNAI_OUTPUT_QUANTIZATION)]
        self.model = NS(id=w.MODEL_IDS[selected],version={w.NASA: 0x8b29, w.DNAI: 0x8b28}.get(selected, 1),
                        input_nodes=[inp],output_nodes=outs)
        self.smoke = json.loads(json.dumps({"input_descriptor": inp.get_member_variable_dict(),
                                            "output_descriptors": [n.get_member_variable_dict() for n in outs]}))
        self.inference = NS(generic_data_inference_send=self.send,generic_data_inference_receive=self.receive,
                            generic_inference_retrieve_float_node=self.floating,generic_inference_retrieve_fixed_node=self.fixed)

    def load_model(self, group, nef):
        self.loads.append(nef)
        return NS(models=[self.model])

    def send(self, group, req):
        self.sends.append(req.inference_number)
        assert req.model_id == self.model.id and len(req.input_node_data_list[0].buffer)>0

    def receive(self, group):
        return Response(self.sends[-1]+int(self.bad_number),len(self.model.output_nodes))

    def fixed(self,index,*_):
        if self.model.id == w.MODEL_IDS[w.DNAI]:
            return NS(ndarray=np.full(w.INPUT_SHAPES[w.DNAI], -8, np.int8))
        return NS(ndarray=np.full(w.usb.descriptor_shape(self.model.output_nodes[index]),-1234,np.int16))

    def floating(self,index,*_):
        radix,scale=w.usb.kl720_quantization(self.model.output_nodes[index])
        return NS(ndarray=self.fixed(index).ndarray.astype(np.float32)/np.float32(2**radix*scale))


@pytest.mark.parametrize("model",[w.NASA, w.RESNET16, w.SPOT])
def test_one_resident_upload_and_numbered_packets(tmp_path, monkeypatch, model):
    kp=Simulator(model)
    monkeypatch.setattr(w.usb,"record_raw_receive",lambda received,path,index:{"header":received.header})
    rows=[]
    for i in range(3):
        p=tmp_path/f"{i}.npy"
        x=np.zeros(w.INPUT_SHAPES[model],np.float32)
        x[0,0,0,0]=.25+i/8
        np.save(p,x)
        rows.append({"item_id":str(i),"tensor":p.name,"tensor_sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
    state={"rows":[]}
    w.resident(kp,object(),b"nef",{"model":model,"rows":rows},tmp_path,tmp_path,state,kp.smoke)
    assert kp.loads==[b"nef"] and kp.sends==[0,1,2] and state["model_uploads"]==1
    assert len({r["packed_sha256"] for r in state["rows"]})==3


def test_misnumbered_response_stops_before_second_input(tmp_path,monkeypatch):
    kp=Simulator(w.RESNET16,bad_number=True)
    monkeypatch.setattr(w.usb,"record_raw_receive",lambda received,path,index:{"header":received.header})
    p=tmp_path/"x.npy"
    np.save(p,np.zeros(w.neural16.SHAPE,np.float32))
    row={"item_id":"x","tensor":p.name,"tensor_sha256":w.sha256_file(p)}
    with pytest.raises(ValueError,match="header"):
        w.resident(kp,object(),b"nef",{"model":w.RESNET16,"rows":[row,row]},tmp_path,tmp_path,{"rows":[]})
    assert len(kp.loads)==len(kp.sends)==1


def test_missing_execute_defaults_offline(monkeypatch,tmp_path):
    import sys
    monkeypatch.setattr(sys,"argv",["worker","--plan","p","--out","o","--model",w.NASA,"--plan-sha256","x","--data-root","d"])
    seen=[]
    monkeypatch.setattr(w,"run",lambda args: seen.append(args))
    w.main()
    assert seen[0].execute is False and isinstance(seen[0].plan,Path)


def test_changed_descriptor_blocks_sending():
    kp = Simulator(w.RESNET16)
    kp.model.output_nodes[0].quantization_parameters.v1.quantized_fixed_point_descriptor_list[0].radix = 12
    with pytest.raises(ValueError, match="transport differs"):
        w.loaded_contract(kp, kp.model, w.RESNET16, None)
    assert not kp.sends


def test_dnai_two_ordinary_fields_use_one_resident_upload(tmp_path, monkeypatch):
    from PIL import Image
    from radiation_edge_ai import research_dnai_usb as fields
    from radiation_edge_ai import research_usb_batch as batch

    source = tmp_path / "images"
    source.mkdir()
    (source / "acquisition.json").write_text(json.dumps({"sample_id":"sample", "source_id":"source", "pixel_size_um":.26}))
    for image in ("one", "two"):
        Image.new("RGB", (1024, 1024)).save(source/(image+".png"))
    stage = tmp_path/"inputs"
    stage.mkdir()
    transport = tmp_path/"transport"
    transport.mkdir()
    nef = tmp_path/"test.nef"
    nef.write_bytes(b"fixture")
    def registered():
        return {w.DNAI: {"artifacts": {"nef": (nef.name, w.sha256_file(nef))}}}
    monkeypatch.setattr(w, "catalogue", registered)
    monkeypatch.setattr(batch, "catalogue", registered)
    shape = (1, 3, 4, 4)
    monkeypatch.setitem(w.INPUT_SHAPES, w.DNAI, shape)
    monkeypatch.setattr(fields, "processing_identity", lambda model: {"test": True})
    monkeypatch.setattr(fields, "prepared_field", lambda row: (fields.field_preview(row),
        [(y,x,np.full(shape,-1.1,np.float32)) for y,x in w.FIELD_OFFSETS]))

    def capture(resp, path, i):
        path.write_bytes(bytes([i]))
        return {"header": resp.header, "allocation": {"sha256": w.sha256_file(path)}}

    monkeypatch.setattr(w.usb, "record_raw_receive", capture)
    def checked_plan():
        return w.checked_plan(tmp_path, stage/"plan.json", w.sha256_file(stage/"plan.json"), w.DNAI)
    plan = batch.prepare(w.DNAI, source, stage, tmp_path)
    assert len(plan["fields"]) == 2 and len(plan["rows"]) == 18 and checked_plan()[0] == plan
    sdk = Simulator(w.DNAI)
    state = {"rows": [], "nef_sha256": plan["nef_sha256"]}
    w.resident(sdk, object(), b"fixture", plan, stage, transport, state)
    assert len(sdk.loads) == 1 and sdk.sends == list(range(18))
    calls = []

    def reconstruct(row, preview, base, windows, *, save_probabilities):
        assert [(r["y"], r["x"]) for r in windows] == w.FIELD_OFFSETS and save_probabilities
        for window in windows:
            logits = np.load(base/window["logits_file"])
            np.testing.assert_array_equal(logits, np.full(shape, -8/np.float32(w.DNAI_OUTPUT_QUANTIZATION[1]), np.float32))
        calls.append(row["item_id"])
        return {"files":{}, "valid_fibers":2, "windows":9, "postprocessing_ms":.1}

    monkeypatch.setattr(fields, "reconstruct_field", reconstruct)
    items, files = batch.export(w.DNAI, tmp_path, tmp_path, plan, state)
    assert calls == ["one", "two"] and [r["windows"] for r in items] == [9,9]
    assert files["sample_measurements.csv"] == w.sha256_file(tmp_path/"sample_measurements.csv")
    plan["rows"][10]["x"] = 0
    (stage/"plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="origins or order"):
        checked_plan()


def test_dnai_wrong_output_scale_stops_before_inference():
    sdk = Simulator(w.DNAI)
    sdk.model.output_nodes[0].quantization_parameters.v1.quantized_fixed_point_descriptor_list[0].scale.value = 1.0
    with pytest.raises(ValueError, match="scaling changed"):
        w.loaded_contract(sdk, sdk.model, w.DNAI, None)
    assert not sdk.sends


@pytest.mark.parametrize("change", ["extra_field", "scale", "axis", "head_order", "type"])
def test_spot_checks_complete_descriptors_and_preserves_observation(tmp_path, change):
    kp = Simulator(w.SPOT)
    original = json.loads(json.dumps(kp.smoke))
    input_node = kp.smoke["input_descriptor"]
    if change == "extra_field":
        input_node["unregistered"] = "field"
    elif change == "scale":
        input_node["quantization_parameters"]["data"]["quantized_fixed_point_descriptor_list"]["0"]["scale"] += 0.01
    elif change == "axis":
        input_node["shape"].reverse()
    elif change == "head_order":
        kp.smoke["output_descriptors"].reverse()
    else:
        input_node["layout"] = float(input_node["layout"])
    state = {"rows": []}
    with pytest.raises(ValueError, match="descriptors differ"):
        w.resident(kp, object(), b"nef", {"model": w.SPOT, "rows": []}, tmp_path, tmp_path, state, kp.smoke)
    assert state["descriptors"] == {"input": original["input_descriptor"], "outputs": original["output_descriptors"]}
    assert len(kp.loads) == 1 and kp.sends == []


@pytest.mark.parametrize("invalid", [{"quantized_fixed_point_descriptor_list": {0: "a", "0": "b"}},
                                     {2: "outside ordinal map"}, {"bad": (1, 2)}, {"bad": float("nan")}])
def test_invalid_native_descriptor_values_fail_closed(invalid):
    with pytest.raises(ValueError, match="descriptor"):
        w.descriptor_record(invalid)


def test_failure_disconnects_and_persists_receipt(monkeypatch,tmp_path):
    import sys
    import json
    from radiation_edge_ai.hardware import pretrained_models
    bridge = tmp_path/"site/kp"
    (bridge/"lib").mkdir(parents=True)
    dll = bridge/"lib/libkplus.dll"
    dll.write_bytes(b"test DLL")
    monkeypatch.setattr(w,"DLL_SHA",w.sha256_file(dll))
    device = {"product_id":0x720,"kn_number":"0x1234"}
    system = {"kn_number":"0x1234","firmware_version":"2.2.0-build.615"}
    smoke = tmp_path/"smoke.json"
    smoke.write_text(json.dumps({"device":device,"system_info":system}))
    plan = tmp_path/"plan.json"
    plan.write_text("{}")
    monkeypatch.setattr(pretrained_models,"verified_artifact",lambda *args:smoke)
    monkeypatch.setattr(w,"checked_plan",lambda *args:({"nef_sha256":"fixture","rows":[{}]}, b"nef"))
    monkeypatch.setattr(w.usb,"scan_descriptors",lambda *args:[None])
    monkeypatch.setattr(w.usb,"select_kl720",lambda *args:NS(usb_port_id=9,get_member_variable_dict=lambda:device))
    closed=[]
    group = object()
    kp=NS(__file__=str(bridge/"__init__.py"),core=NS(get_version=lambda:"3.2.0",
          connect_devices=lambda **kwargs:group, set_timeout=lambda **kwargs:None,
          get_system_info=lambda *args:NS(get_member_variable_dict=lambda:system),disconnect_devices=closed.append))
    monkeypatch.setitem(sys.modules,"kp",kp)
    def fail(*args, **kwargs):
        raise ValueError("injected inference failure")
    monkeypatch.setattr(w,"resident",fail)
    args=NS(out=tmp_path/"attempt", data_root=tmp_path, plan=plan,plan_sha256="fixture",
            model=w.RESNET16,execute=True,port=None)
    with pytest.raises(ValueError,match="injected"):
        w.run(args)
    receipt=json.loads((args.out/"receipt.json").read_bytes())
    assert closed == [group] and receipt["status"]=="failed" and "injected" in receipt["error"]

@pytest.mark.parametrize("model", [w.NASA, w.DNAI])
def test_resident_packet_matches_registered_packer_including_ties_and_clipping(model):
    kp = Simulator(model)
    node, = kp.model.input_nodes
    radix, scale = w.usb.kl720_quantization(node)
    factor = 2**radix * scale
    values = np.array([-800., -128.5, -127.5, -1.5, -.5, 0., .5, 1.5, 126.5, 127.5, 800.], np.float32)
    x = np.resize(values / np.float32(factor), w.INPUT_SHAPES[model])
    expected, _ = w.usb.pack_kl720_input(kp, node, x)
    assert w._pack_three_channels(x, factor) == expected


@pytest.mark.parametrize("prefetch", [False, True])
def test_lookahead_keeps_sdk_on_caller_and_stops_on_changed_next_tensor(tmp_path, monkeypatch, prefetch):
    import threading

    owner = threading.get_ident()
    kp = Simulator(w.NASA)
    order = []
    for method in ("generic_data_inference_send", "generic_data_inference_receive"):
        call = getattr(kp.inference, method)

        def observed(*args, call=call, method=method):
            assert threading.get_ident() == owner
            order.append(method)
            return call(*args)

        monkeypatch.setattr(kp.inference, method, observed)
    monkeypatch.setattr(w.usb, "record_raw_receive", lambda received, path, index: {"header": received.header})
    image = tmp_path / "image.npy"
    np.save(image, np.zeros(w.INPUT_SHAPES[w.NASA], np.float32))
    row = {"item_id": "one", "tensor": image.name, "tensor_sha256": w.sha256_file(image)}
    plan = {"model": w.NASA, "rows": [row, {**row, "item_id": "two", "tensor_sha256": "0"*64}]}
    state = {"rows": []}
    with pytest.raises(ValueError, match="SHA256"):
        w.resident(kp, object(), b"nef", plan, tmp_path, tmp_path, state, prefetch=prefetch)
    assert len(kp.loads) == 1 and kp.sends == [0] and len(state["rows"]) == 1
    assert order == ["generic_data_inference_send", "generic_data_inference_receive"]
    assert state["resident_loop_ms"] >= state["rows"][0]["send_receive_ms"]
    assert state["input_lookahead"] == int(prefetch)
    assert ("input_stage_service_ms" in state["rows"][0]) == prefetch


def test_failed_raw_write_blocks_next_send_even_if_input_ready(tmp_path, monkeypatch):
    kp = Simulator(w.RESNET16)
    image = tmp_path / "image.npy"
    np.save(image, np.zeros(w.INPUT_SHAPES[w.RESNET16], np.float32))
    row = {"item_id": "id", "tensor": image.name, "tensor_sha256": w.sha256_file(image)}

    def fail(*args):
        raise OSError("raw write error")

    monkeypatch.setattr(w.usb, "record_raw_receive", fail)
    with pytest.raises(OSError, match="raw write error"):
        w.resident(kp, object(), b"nef", {"model": w.RESNET16, "rows": [row, row]}, tmp_path, tmp_path, {"rows": []})
    assert kp.sends == [0]
