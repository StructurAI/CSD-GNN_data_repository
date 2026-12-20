"""The structural attention accumulators must follow the layer precision."""

import unittest

import torch

from models.structural_layers import StructuralMessagePassingBlock


class StructuralMessagePassingTest(unittest.TestCase):
    def test_forward_with_nondefault_precision(self):
        dtype = torch.float64 if torch.get_default_dtype() == torch.float32 else torch.float32
        layer = StructuralMessagePassingBlock(4, 4, 4, num_heads=2).to(dtype=dtype)
        nodes = torch.ones(3, 4, dtype=dtype)
        indices = torch.tensor([[0, 0, 1], [1, 2, 0]])
        edges = torch.ones(3, 4, dtype=dtype)

        with torch.no_grad():
            updated_nodes, updated_edges = layer(nodes, indices, edges)

        for result in (updated_nodes, updated_edges):
            self.assertEqual(result.dtype, dtype)
            self.assertTrue(torch.isfinite(result).all())
