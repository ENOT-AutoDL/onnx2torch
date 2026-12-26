__all__ = [
    'OnnxRandomNormalLike',
]

from typing import Any
from typing import Dict
from typing import Optional

import torch
from torch import nn

from onnx2torch.node_converters.registry import add_converter
from onnx2torch.onnx_graph import OnnxGraph
from onnx2torch.onnx_node import OnnxNode
from onnx2torch.utils.common import OperationConverterResult
from onnx2torch.utils.common import get_onnx_version
from onnx2torch.utils.common import onnx_mapping_from_node
from onnx2torch.utils.custom_export_to_onnx import DefaultExportToOnnx
from onnx2torch.utils.custom_export_to_onnx import OnnxToTorchModuleWithCustomExport
from onnx2torch.utils.dtype import onnx_dtype_to_torch_dtype


class OnnxRandomNormalLike(nn.Module, OnnxToTorchModuleWithCustomExport):
    """Sample Gaussian noise with the shape and device of the input."""

    def __init__(
        self,
        mean: float = 0.0,
        scale: float = 1.0,
        dtype: Optional[int] = None,
        seed: Optional[float] = None,
    ):
        super().__init__()
        self.mean = mean
        self.scale = scale
        self.dtype = dtype
        self.seed = seed
        self._generators: Dict[torch.device, torch.Generator] = {}

    def _onnx_attrs(self, opset_version: int) -> Dict[str, Any]:
        attrs: Dict[str, Any] = {'mean_f': self.mean, 'scale_f': self.scale}
        if self.dtype is not None:
            attrs['dtype_i'] = self.dtype
        if self.seed is not None:
            attrs['seed_f'] = self.seed
        return attrs

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Draw a fresh sample, using a node-local random stream if a seed was specified."""
        dtype = input_tensor.dtype if self.dtype is None else onnx_dtype_to_torch_dtype(self.dtype)
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise ValueError(f'RandomNormalLike requires a floating point output, got {dtype}')

        def _forward():
            generator = None
            if self.seed is not None:
                device = input_tensor.device
                if device not in self._generators:
                    self._generators[device] = torch.Generator(device=device).manual_seed(int(self.seed))
                generator = self._generators[device]

            return torch.normal(
                self.mean,
                self.scale,
                size=input_tensor.shape,
                device=input_tensor.device,
                dtype=dtype,
                generator=generator,
            )

        if torch.onnx.is_in_onnx_export():
            attrs = self._onnx_attrs(opset_version=get_onnx_version())
            return DefaultExportToOnnx.export(_forward, 'RandomNormalLike', input_tensor, attrs)

        return _forward()


@add_converter(operation_type='RandomNormalLike', version=1)
@add_converter(operation_type='RandomNormalLike', version=22)
def _(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:  # pylint: disable=unused-argument
    return OperationConverterResult(
        torch_module=OnnxRandomNormalLike(**node.attributes),
        onnx_mapping=onnx_mapping_from_node(node=node),
    )
