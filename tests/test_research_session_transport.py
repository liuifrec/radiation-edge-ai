"""Synthetic PLUS records. No vendor library, model files or device needed."""

import copy

import pytest

from radiation_edge_ai.hardware.deployment_catalogue import DNAI, NASA, RESNET16, SPOT
from radiation_edge_ai.nasa_bps.neural16_transport import SCALE
from radiation_edge_ai.research_session_transport import check_transport
from radiation_edge_ai.research_usb_worker import DNAI_OUTPUT_QUANTIZATION


def descriptors(model):
    def node(index, shape, layout, radix, scale):
        entry = dict(radix=radix, scale=dict(value=scale))
        return dict(index=index, name=f"node-{index}",
                    data_layout="ModelTensorDataLayout.KP_MODEL_TENSOR_DATA_LAYOUT_" + layout,
                    tensor_shape_info=dict(data=dict(shape_npu=shape)),
                    quantization_parameters=dict(data=dict(quantized_fixed_point_descriptor_list={"0": entry})))

    if model == SPOT:
        incoming = node(0, [1, 1, 128, 128], "1W16C8BHL", 14, 1.0)
        outputs = [node(i, [1, c, 128, 128], "8W1C16B", 5, 1.0) for i, c in enumerate((1, 3))]
    elif model == DNAI:
        incoming = node(0, [1, 3, 512, 512], "4W4C8B", 5, 1.0)
        outputs = [node(0, [1, 3, 512, 512], "16W1C8B", *DNAI_OUTPUT_QUANTIZATION)]
    elif model == RESNET16:
        incoming = node(0, [1, 3, 256, 256], "1W16C8BHL", 15, 1.0)
        outputs = [node(0, [1, 1, 1, 1], "8W1C16B", 13, SCALE)]
    else:
        incoming = node(0, [1, 3, 256, 256], "4W4C8B", 7, 1.0)
        outputs = [node(0, [1, 1, 1, 1], "16W1C8B", 4, 1.0)]
    return dict(input=incoming, outputs=outputs)


def worker(model=SPOT):
    rows = [dict(item_id=str(i), packed_sha256="a" * 64, raw=dict(header=dict(inference_number=i)))
            for i in (3, 4)]
    return dict(version={SPOT: 1, NASA: 0x8B29, DNAI: 0x8B28, RESNET16: 1}[model],
                device=dict(kn_number="0x777"), system=dict(kn_number="0x777"),
                session_id="b" * 32, inference_start=3, send_attempts=2, connection_attempts=0,
                model_upload_attempts=0, descriptors=descriptors(model), rows=rows,
                last_received=dict(index=1, item_id="4", raw=copy.deepcopy(rows[-1]["raw"])))


@pytest.mark.parametrize("model", [NASA, RESNET16, SPOT, DNAI])
def test_descriptor_binding_is_order_independent_and_detects_drift(model):
    record = worker(model)
    binding = check_transport(record, model)
    record["descriptors"] = dict(reversed(list(record["descriptors"].items())))
    assert check_transport(record, model) == binding
    record["descriptors"]["input"]["name"] = "changed"
    assert check_transport(record, model) != binding
    record["descriptors"]["outputs"][0]["tensor_shape_info"]["data"]["shape_npu"][0] = True
    with pytest.raises(ValueError, match="descriptors"):
        check_transport(record, model)


@pytest.mark.parametrize("field,value", [
    ("version", -1), ("version", True), ("connection_attempts", 2), ("model_upload_attempts", 2),
    ("send_attempts", 0), ("send_attempts", 4), ("connection_attempts", False),
])
def test_conflicting_attempts_and_version(field, value):
    record = worker()
    record[field] = value
    with pytest.raises(ValueError, match=field):
        check_transport(record, SPOT)


@pytest.mark.parametrize("field", ["connection_attempts", "model_upload_attempts", "send_attempts"])
def test_counters_mandatory_for_resident_and_checked_when_present_for_one_shot(field):
    record = worker()
    del record[field]
    with pytest.raises(ValueError, match=field):
        check_transport(record, SPOT)
    for key in ("session_id", "inference_start", "connection_attempts", "model_upload_attempts", "send_attempts"):
        record.pop(key, None)
    check_transport(record, SPOT)
    record[field] = 0
    with pytest.raises(ValueError, match=field):
        check_transport(record, SPOT)


def test_matching_negative_kn_and_malformed_packed_hash_are_rejected():
    record = worker()
    record["system"]["kn_number"] = record["device"]["kn_number"] = "-0x777"
    with pytest.raises(ValueError, match="kn_number"):
        check_transport(record, SPOT)
    record = worker()
    record["rows"][0]["packed_sha256"] = "x" * 64
    with pytest.raises(ValueError, match="packed_sha256"):
        check_transport(record, SPOT)


@pytest.mark.parametrize("key,value", [
    ("index", 4), ("index", True), ("item_id", "3"), ("raw", {"header": {"inference_number": 4.0}}),
])
def test_last_received_uses_batch_index_and_typed_final_reply(key, value):
    record = worker()
    record["last_received"][key] = value
    with pytest.raises(ValueError, match="last_received." + key):
        check_transport(record, SPOT)
