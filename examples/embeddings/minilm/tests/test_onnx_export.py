"""Graph contracts for the optional, separately pinned ONNX export toolchain."""

import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper

from archive import ArchiveError
from export import graph_contract


def graph(path, *, input_type=TensorProto.INT64, width=384, external=False):
    ids = helper.make_tensor_value_info("input_ids", input_type, [1, "tokens"])
    mask = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [1, "tokens"])
    output = helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, [1, "tokens", width])
    # A graph need not load pretrained weights just to exercise the wire shape checks.
    weight = helper.make_tensor("constant", TensorProto.FLOAT, [1, 1, width], [0.0] * width)
    if external:
        weight.data_location = TensorProto.EXTERNAL
        weight.external_data.add(key="location", value="outside.bin")
    node = helper.make_node("Identity", ["constant"], ["last_hidden_state"])
    model = helper.make_model(helper.make_graph([node], "test", [ids, mask], [output], [weight]),
                              opset_imports=[helper.make_opsetid("", 17)])
    path.write_bytes(model.SerializeToString())


@pytest.mark.parametrize("bad", ["int32", "width", "external", "without_q8_ops"])
def test_graph_refuses_wrong_input_width_external_data_or_absent_quantisation(tmp_path, bad):
    path = tmp_path / "model.onnx"
    graph(path, input_type=TensorProto.INT32 if bad == "int32" else TensorProto.INT64,
          width=383 if bad == "width" else 384, external=bad == "external")
    with pytest.raises(ArchiveError):
        graph_contract(path, quantised=bad == "without_q8_ops")


def test_graph_reports_actual_contract_without_loading_an_encoder(tmp_path):
    path = tmp_path / "model.onnx"
    graph(path)
    receipt = graph_contract(path, quantised=False)
    assert receipt["opset"] == 17
    assert receipt["input_names"] == ["input_ids", "attention_mask"]
    assert receipt["output_shape"] == [1, "tokens", 384]
    assert receipt["q8_matmul_count"] == 0
