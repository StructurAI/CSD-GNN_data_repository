"""Check the fixed displacement scale on raw and previously converted graphs."""

import unittest
from unittest.mock import patch

import torch

from config import SETTINGS
from Scr.computational_module.struct_graph import StructuralGraphData
from Scr.computational_module.training_tools.flat_graph_processor import ensure_flat_matrix_graph_sample


class DisplacementScaleTest(unittest.TestCase):
    def test_label_independence_and_rescaling(self):
        frame = StructuralGraphData(
            pos=torch.tensor([[0., 0., 0.], [1., 0., 0.]]),
            edge_index=torch.tensor([[0], [1]]),
            fixed_nodes=torch.tensor([0]),
            free_nodes=torch.tensor([1]),
            mode="structural",
            dtype=torch.float64,
        )
        load = torch.arange(1, 13, dtype=torch.float64)
        solution = torch.full_like(load, 123.)

        def convert(*sample):
            return ensure_flat_matrix_graph_sample(sample, attach_cache=False)[0]

        raw = convert(frame.clone(), load)
        labelled = convert(frame.clone(), load, solution)
        with patch.dict(SETTINGS, d_gnn_displacement_scale=2.0):
            previous = convert(frame.clone(), load, solution)
        rescaled = convert(previous, load)

        scale = SETTINGS["d_gnn_displacement_scale"]
        self.assertEqual(raw.scale_x.item(), scale)
        self.assertEqual(raw.scale_A.item(), 12. / scale)
        for graph in (labelled, rescaled):
            for name in ("edge_index", "edge_attr", "matrix_value", "diag", "rhs", "scale_L"):
                torch.testing.assert_close(graph[name], raw[name])
