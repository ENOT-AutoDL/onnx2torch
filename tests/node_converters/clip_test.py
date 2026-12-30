from typing import Optional
from typing import Tuple

import numpy as np
import onnx
import pytest
import torch

from onnx2torch import convert
from tests.utils.common import calc_ort_outputs
from tests.utils.common import check_onnx_model
from tests.utils.common import convert_onnx2torch2onnx
from tests.utils.common import make_model_from_nodes


def _test_clip(
    input_shape: Tuple[int, int, int, int],
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    **kwargs,
) -> None:
    x_range = 2 * max_value if max_value is not None else 5
    x = np.random.uniform(low=-x_range, high=x_range, size=input_shape).astype(np.float32)
    test_inputs = {'x': x}

    initializers = {}
    if min_value is not None:
        initializers['min'] = np.array(min_value, dtype=np.float32)

    if max_value is not None:
        initializers['max'] = np.array(max_value, dtype=np.float32)

    node = onnx.helper.make_node(
        op_type='Clip',
        inputs=list(test_inputs) + list(initializers),
        outputs=['y'],
        **kwargs,
    )
    model = make_model_from_nodes(nodes=node, initializers=initializers, inputs_example=test_inputs)
    check_onnx_model(model, test_inputs)


def _test_clip_opset9(
    input_shape: Tuple[int, int, int, int],
    **kwargs,
) -> None:
    x = np.random.uniform(low=-10.0, high=10.0, size=input_shape).astype(np.float32)
    test_inputs = {'x': x}

    node = onnx.helper.make_node(
        op_type='Clip',
        inputs=list(test_inputs),
        outputs=['y'],
        **kwargs,
    )
    model = make_model_from_nodes(nodes=node, initializers={}, inputs_example=test_inputs, opset_version=9)
    check_onnx_model(model, test_inputs)


def test_clip() -> None:  # pylint: disable=missing-function-docstring
    _test_clip(input_shape=(2, 3, 16, 16), min_value=0.0, max_value=6.0)
    _test_clip(input_shape=(2, 3, 16, 16), min_value=0.0)
    _test_clip(input_shape=(2, 3, 16, 16), min_value=-1.5, max_value=2.5)
    _test_clip_opset9(input_shape=(2, 3, 16, 16), min=0.0, max=6.0)
    _test_clip_opset9(input_shape=(2, 3, 16, 16), min=0.0)
    _test_clip_opset9(input_shape=(2, 3, 16, 16), min=-1.7, max=2.8)


@pytest.mark.parametrize('opset', [11, 12, 13])
@pytest.mark.parametrize('names', [('x', 'lo'), ('x', 'lo', ''), ('x', '', 'hi'), ('x', 'lo', 'hi')])
def test_runtime_bounds(names, opset):
    """Changing a bound must affect both the converted graph and its re-export."""
    inputs = {'x': np.array([-5, -1, 0, 2, 8], dtype=np.float32)}
    for name in names[1:]:
        if name:
            inputs[name] = np.array(-2 if name == 'lo' else 4, dtype=np.float32)
    node = onnx.helper.make_node('Clip', names, ['y'])
    model = make_model_from_nodes(node, {}, inputs, opset_version=opset)
    module = convert(model)
    exported = convert_onnx2torch2onnx(model, inputs, opset_version=opset)
    onnx.checker.check_model(exported)
    for offset in (0, 2):
        feed = {k: v if k == 'x' else np.asarray(v + np.float32(offset)) for k, v in inputs.items()}
        expected = calc_ort_outputs(model, feed)[0]
        actual = module(*(torch.as_tensor(v) for v in feed.values()))
        np.testing.assert_array_equal(actual.numpy(), expected)
        np.testing.assert_array_equal(calc_ort_outputs(exported, feed)[0], expected)


@pytest.mark.parametrize('names', [('x', '', 'hi'), ('x', 'lo', ''), ('x', '', ''), ('x', '')])
def test_empty_optional_slots(names):
    """An empty ONNX input name is a missing bound, including in the middle."""
    inputs = {'x': np.array([-4, 0, 3], dtype=np.float32)}
    bounds = {'lo': np.array(-2, dtype=np.float32), 'hi': np.array(1, dtype=np.float32)}
    initializers = {name: bounds[name] for name in names[1:] if name}
    node = onnx.helper.make_node('Clip', names, ['y'])
    check_onnx_model(make_model_from_nodes(node, initializers, inputs), inputs)


@pytest.mark.parametrize('fixed', ['lo', 'hi'])
def test_mixed_bounds(fixed):
    """One initializer and one runtime input must remain in their original slots."""
    x = np.array([-7, 1, 6], dtype=np.int64)
    bounds = {'lo': np.array(-4, dtype=x.dtype), 'hi': np.array(2, dtype=x.dtype)}
    initializers = {fixed: bounds.pop(fixed)}
    inputs = {'x': x, **bounds}
    node = onnx.helper.make_node('Clip', ['x', 'lo', 'hi'], ['y'])
    model = make_model_from_nodes(node, initializers, inputs, opset_version=13)
    check_onnx_model(model, inputs)


def test_computed_maximum():
    """A scalar produced by another node must stay connected to the graph."""
    x = np.array([-3, 0, 3, 4], dtype=np.float32)
    inputs = {'x': x}
    reduce = onnx.helper.make_node('ReduceMean', ['x'], ['mean'], keepdims=0)
    clip = onnx.helper.make_node('Clip', ['x', '', 'mean'], ['y'])
    info = onnx.helper.make_tensor_value_info
    graph = onnx.helper.make_graph(
        [reduce, clip],
        'computed_clip',
        [info('x', onnx.TensorProto.FLOAT, x.shape)],
        [info('y', onnx.TensorProto.FLOAT, x.shape)],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid('', 13)])
    check_onnx_model(model, inputs)
    data = torch.tensor(x, requires_grad=True)
    convert(model)(data).sum().backward()
    assert torch.equal(data.grad, torch.tensor([1.5, 1.5, 0.5, 0.5]))


def test_large_integer_constant():
    """A constant INT64 limit must not pass through a Python float."""
    limit = 2**53 + 1
    x = np.array([limit - 1, limit, limit + 1], dtype=np.int64)
    node = onnx.helper.make_node('Clip', ['x', 'lo'], ['y'])
    model = make_model_from_nodes(node, {'lo': np.array(limit, dtype=np.int64)}, {'x': x}, opset_version=13)
    actual = convert(model)(torch.from_numpy(x))
    assert actual.dtype == torch.int64
    np.testing.assert_array_equal(actual.numpy(), [limit, limit, limit + 1])
