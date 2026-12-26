import inspect

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto
from onnx import helper

from onnx2torch import convert
from tests.utils.common import convert_onnx2torch2onnx
from tests.utils.common import make_model_from_nodes


def _make_model(input_type=TensorProto.FLOAT, opset=13, **attrs):
    node = helper.make_node('RandomNormalLike', inputs=['x'], outputs=['y'], **attrs)
    return make_model_from_nodes(
        nodes=node,
        initializers={},
        inputs_info=[helper.make_tensor_value_info('x', input_type, ['batch', 'time'])],
        outputs_info=[helper.make_tensor_value_info('y', attrs.get('dtype', input_type), ['batch', 'time'])],
        opset_version=opset,
    )


@pytest.mark.parametrize('opset', [9, 13, 22])
def test_random_normal_like(opset):
    """Use the input shape at runtime, including empty dimensions."""
    if opset > onnx.defs.onnx_opset_version():
        pytest.skip('ONNX version does not support this opset')

    model = convert(_make_model(input_type=TensorProto.DOUBLE, opset=opset))
    for shape in [(2, 3), (4, 0), (1, 7)]:
        data = torch.zeros(shape, dtype=torch.float64)
        output = model(data)
        assert output.shape == data.shape
        assert output.dtype == data.dtype
        assert output.device == data.device

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        output = model(torch.zeros((256, 256), dtype=torch.float64))
        assert abs(output.mean().item()) < 0.02
        assert abs(output.std().item() - 1) < 0.02


@pytest.mark.skipif(onnx.defs.onnx_opset_version() < 22, reason='Requires opset 22')
def test_random_normal_like_bfloat16():
    """Opset 22 also accepts bfloat16 samples."""
    model = convert(_make_model(dtype=TensorProto.BFLOAT16, opset=22))
    assert model(torch.ones(2, 3)).dtype == torch.bfloat16


def test_random_normal_like_seed():
    """A seeded node advances its own random stream without consuming the global one."""
    spec = _make_model(input_type=TensorProto.INT64, dtype=TensorProto.FLOAT, mean=-2.0, scale=0.5, seed=0.0)
    first, second = convert(spec), convert(spec)
    data = torch.zeros((256, 256), dtype=torch.int64)
    rng_state = torch.random.get_rng_state()
    output = first(data)
    assert output.dtype == torch.float32
    assert abs(output.mean().item() + 2) < 0.02
    assert abs(output.std().item() - 0.5) < 0.02
    assert torch.equal(output, second(data))
    assert not torch.equal(output, first(data))
    assert torch.equal(rng_state, torch.random.get_rng_state())


def test_random_normal_like_export():
    """Preserve the random operation and its attributes when exporting back to ONNX."""
    attrs = {'dtype': TensorProto.DOUBLE, 'mean': 2.0, 'scale': 0.25, 'seed': 7.0}
    options = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
    exported = convert_onnx2torch2onnx(_make_model(**attrs), {'x': np.zeros((2, 3), dtype=np.float32)}, **options)
    onnx.checker.check_model(exported)
    node = exported.graph.node[0]
    assert node.op_type == 'RandomNormalLike'
    assert {attr.name: helper.get_attribute_value(attr) for attr in node.attribute} == attrs
