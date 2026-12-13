# pylint: disable=missing-docstring
import torch

from onnx2torch.node_converters.nonzero import OnnxNonZero


def test_nonzero_coordinates():
    values = torch.tensor([[1, 0, 2], [0, 3, 0]])
    expected = torch.tensor([[0, 0, 1], [0, 2, 1]])
    assert torch.equal(OnnxNonZero()(values), expected)


def test_nonzero_empty():
    assert OnnxNonZero()(torch.zeros(2, 3)).shape == (2, 0)
