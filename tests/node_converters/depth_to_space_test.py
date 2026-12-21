# pylint: disable=missing-function-docstring
from typing import List
from typing import Optional

import numpy as np
import onnx
import pytest
import torch

from onnx2torch.node_converters.depth_to_space import OnnxDepthToSpace
from tests.utils.common import check_onnx_model
from tests.utils.common import make_model_from_nodes


def _test_depth_to_space(
    x: np.ndarray,
    blocksize: int,
    mode: Optional[str],
    opset: int,
) -> None:
    test_inputs = {'x': x}

    node = onnx.helper.make_node(  # type: ignore
        op_type='DepthToSpace',
        inputs=['x'],
        outputs=['y'],
        blocksize=blocksize,
        mode=mode,
    )
    model = make_model_from_nodes(nodes=node, initializers={}, inputs_example=test_inputs, opset_version=opset)
    check_onnx_model(model, test_inputs)


@pytest.mark.parametrize(
    'input_shape, blocksize',
    [
        ([1, 12, 3, 3], 2),
        ([5, 75, 3, 3], 5),
        ([7, 588, 3, 4], 7),
    ],
)
@pytest.mark.parametrize('opset', [11, 13])
def test_depth_to_space(input_shape: List[int], blocksize: int, opset: int) -> None:
    x = np.random.uniform(low=-1.0, high=1.0, size=input_shape).astype(np.float32)
    _test_depth_to_space(x=x, blocksize=blocksize, mode='CRD', opset=opset)


@pytest.mark.parametrize('blocksize', [2, 5, 7])
@pytest.mark.parametrize('opset, mode', [(9, None), (11, 'DCR'), (13, 'DCR'), (13, None)])
def test_depth_to_space_dcr(blocksize: int, opset: int, mode: Optional[str]) -> None:
    # Use unique values and two output channels so a CRD permutation cannot pass.
    shape = (2, 2 * blocksize**2, 2, 3)
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    _test_depth_to_space(x=x, blocksize=blocksize, mode=mode, opset=opset)


def test_depth_to_space_direct_construction() -> None:
    # The original single-argument module uses CRD, even though ONNX nodes default to DCR.
    data = torch.arange(8, dtype=torch.float32).reshape(1, 8, 1, 1)
    assert torch.equal(OnnxDepthToSpace(2)(data), torch.pixel_shuffle(data, 2))
