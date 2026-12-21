__all__ = ['OnnxDepthToSpace']

import torch
from torch import nn

from onnx2torch.node_converters.registry import add_converter
from onnx2torch.onnx_graph import OnnxGraph
from onnx2torch.onnx_node import OnnxNode
from onnx2torch.utils.common import OnnxToTorchModule
from onnx2torch.utils.common import OperationConverterResult
from onnx2torch.utils.common import onnx_mapping_from_node


class OnnxDepthToSpace(nn.Module, OnnxToTorchModule):  # pylint: disable=missing-docstring
    # Keep the one-argument constructor compatible with the original pixel shuffle module.
    def __init__(self, blocksize: int, mode: str = 'CRD'):
        super().__init__()
        if mode not in ('CRD', 'DCR'):
            raise NotImplementedError(f'Unsupported DepthToSpace mode: {mode}')

        self._upscale_factor = blocksize
        self._mode = mode

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:  # pylint: disable=missing-function-docstring
        block = self._upscale_factor
        if self._mode == 'CRD':
            return torch.pixel_shuffle(input_tensor, upscale_factor=block)

        # DCR packs the two block offsets before the output channel.
        batch, channels, height, width = input_tensor.shape
        out_channels = channels // (block * block)
        blocks = input_tensor.reshape(batch, block, block, out_channels, height, width)
        return blocks.permute(0, 3, 4, 1, 5, 2).reshape(batch, out_channels, height * block, width * block)


@add_converter(operation_type='DepthToSpace', version=1)
@add_converter(operation_type='DepthToSpace', version=11)
@add_converter(operation_type='DepthToSpace', version=13)
def _(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:
    del graph

    blocksize: int = node.attributes['blocksize']  # required
    mode: str = node.attributes.get('mode', 'DCR')

    return OperationConverterResult(
        torch_module=OnnxDepthToSpace(blocksize=blocksize, mode=mode),
        onnx_mapping=onnx_mapping_from_node(node=node),
    )
