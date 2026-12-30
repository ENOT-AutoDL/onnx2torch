__all__ = [
    'OnnxClip',
    'OnnxClipDynamic',
]

from typing import Optional

import torch
from torch import nn
from torch.types import Number

from onnx2torch.node_converters.registry import add_converter
from onnx2torch.onnx_graph import OnnxGraph
from onnx2torch.onnx_node import OnnxNode
from onnx2torch.utils.common import OnnxMapping
from onnx2torch.utils.common import OnnxToTorchModule
from onnx2torch.utils.common import OperationConverterResult
from onnx2torch.utils.common import get_const_value
from onnx2torch.utils.common import onnx_mapping_from_node


class OnnxClip(nn.Module, OnnxToTorchModule):  # pylint: disable=missing-docstring
    def __init__(
        self,
        min_val: Optional[Number] = None,
        max_val: Optional[Number] = None,
    ):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:  # pylint: disable=missing-function-docstring
        return torch.clamp(input_tensor, self.min_val, self.max_val)


class OnnxClipDynamic(nn.Module, OnnxToTorchModule):
    """Keep both bounds as tensor inputs when either one is computed at runtime."""

    def forward(
        self,
        input_tensor: torch.Tensor,
        min_val: Optional[torch.Tensor] = None,
        max_val: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Clamp using the original positional min and max inputs from ONNX."""
        return torch.clamp(input_tensor, min=min_val, max=max_val)


def _constant_bound(name: str, graph: OnnxGraph) -> Optional[Number]:
    if not name:
        return None

    value = get_const_value(name, graph)
    # Converting integer limits through float loses precision above 2**53.
    return value.item() if isinstance(value, torch.Tensor) else value


def _create_torch_module(min_val: Optional[Number], max_val: Optional[Number]) -> nn.Module:
    if min_val is None and max_val is None:
        torch_module = nn.Identity()
    elif min_val == 0 and max_val is None:
        torch_module = nn.ReLU()
    elif min_val == 0 and max_val == 6:
        torch_module = nn.ReLU6()
    else:
        torch_module = OnnxClip(min_val=min_val, max_val=max_val)

    return torch_module


@add_converter(operation_type='Clip', version=11)
@add_converter(operation_type='Clip', version=12)
@add_converter(operation_type='Clip', version=13)
def _(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:
    # Optional inputs may be absent or represented by an empty name.
    _, *bounds = node.input_values
    try:
        min_val = _constant_bound(bounds[0], graph) if bounds else None
        max_val = _constant_bound(bounds[1], graph) if len(bounds) > 1 else None
    except KeyError:
        # Let the graph wire initializers, upstream outputs and skipped slots.
        return OperationConverterResult(
            torch_module=OnnxClipDynamic(),
            onnx_mapping=onnx_mapping_from_node(node),
        )

    torch_module = _create_torch_module(min_val=min_val, max_val=max_val)

    return OperationConverterResult(
        torch_module=torch_module,
        onnx_mapping=OnnxMapping(
            inputs=(node.input_values[0],),
            outputs=node.output_values,
        ),
    )


@add_converter(operation_type='Clip', version=6)
def _(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:  # pylint: disable=unused-argument
    node_attributes = node.attributes
    min_val = node_attributes.get('min', None)
    max_val = node_attributes.get('max', None)

    torch_module = _create_torch_module(min_val=min_val, max_val=max_val)

    return OperationConverterResult(
        torch_module=torch_module,
        onnx_mapping=onnx_mapping_from_node(node),
    )
