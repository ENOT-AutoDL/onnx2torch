import numpy as np
import onnx
import pytest
from onnx.helper import make_tensor_value_info
from onnx.mapping import NP_TYPE_TO_TENSOR_TYPE

from onnx2torch.node_converters.range import OnnxRange
from tests.utils.common import calc_torch_outputs
from tests.utils.common import check_onnx_model
from tests.utils.common import make_model_from_nodes


def _test_range(
    start: np.ndarray,
    limit: np.ndarray,
    delta: np.ndarray,
) -> None:
    test_inputs = {'start': start, 'limit': limit, 'delta': delta}
    node = onnx.helper.make_node(op_type='Range', inputs=list(test_inputs), outputs=['y'])

    num_elements = int(max(np.ceil((limit - start) / delta), 0))
    outputs_info = [
        make_tensor_value_info(
            name='y',
            elem_type=NP_TYPE_TO_TENSOR_TYPE[delta.dtype],
            shape=[num_elements],
        ),
    ]
    model = make_model_from_nodes(
        nodes=node,
        initializers={},
        inputs_example=test_inputs,
        outputs_info=outputs_info,
    )
    # An element-wise comparison alone can miss a wrong dtype or an empty result of the wrong shape.
    actual = calc_torch_outputs(model, test_inputs)
    assert actual.shape == (num_elements,)
    assert actual.dtype == start.dtype
    check_onnx_model(model, test_inputs)


@pytest.mark.filterwarnings('ignore::torch.jit._trace.TracerWarning')
def test_range() -> None:  # pylint: disable=missing-function-docstring
    _test_range(
        start=np.array(1, dtype=np.int32),
        limit=np.array(5, dtype=np.int32),
        delta=np.array(2, dtype=np.int32),
    )
    _test_range(
        start=np.array(10.0, dtype=np.float32),
        limit=np.array(6.0, dtype=np.float32),
        delta=np.array(-2.3, dtype=np.float32),
    )
    _test_range(
        start=np.array(1, dtype=np.int64),
        limit=np.array(60, dtype=np.int64),
        delta=np.array(7, dtype=np.int64),
    )
    _test_range(
        start=np.array(2.5, dtype=np.float64),
        limit=np.array(1.0, dtype=np.float64),
        delta=np.array(-0.5, dtype=np.float64),
    )


@pytest.mark.filterwarnings('ignore::torch.jit._trace.TracerWarning')
@pytest.mark.parametrize(
    'start, limit, delta, dtype',
    [
        (0, np.iinfo(np.int64).min, 1, np.int64),
        (1, 4, -1, np.int32),
        (2.5, 1.0, 0.5, np.float32),
        (1.0, 1.0, -0.5, np.float64),
    ],
)
def test_empty_range(start, limit, delta, dtype) -> None:  # pylint: disable=missing-function-docstring
    _test_range(
        start=np.array(start, dtype=dtype),
        limit=np.array(limit, dtype=dtype),
        delta=np.array(delta, dtype=dtype),
    )


def test_range_zero_step() -> None:  # pylint: disable=missing-function-docstring
    with pytest.raises(RuntimeError, match='step'):
        OnnxRange()(1, 3, 0)
