"""Regression tests for the frame graphs stored in the submission datasets."""

import pickle
import unittest

import torch
from torch_geometric.data import Batch

from Scr.computational_module.batch_calculators import (
    assemble_batched_stiffness_free_coo,
    assemble_batched_stiffness_full_coo,
    make_batchable,
)
from Scr.computational_module.struct_graph import StructuralGraphData


class FrameBatchTest(unittest.TestCase):
    def test_original_pickle_class_path(self):
        # The packaged PT files reference this exact protocol-2 GLOBAL.
        graph_class = pickle.loads(b"\x80\x02cScr.struct_graph\nStructuralGraphData\n.")
        self.assertIs(graph_class, StructuralGraphData)

    def test_offsets_and_reduced_stiffness(self):
        for device in ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]:
            with self.subTest(device=device):
                frame = StructuralGraphData(
                    pos=torch.tensor([[0., 0., 0.], [1., 0., 0.]]),
                    edge_index=torch.tensor([[0], [1]]),
                    fixed_nodes=torch.tensor([0]),
                    free_nodes=torch.tensor([1]),
                    mode="structural",
                    dtype=torch.float64,
                    device=device,
                )
                frame.assign = torch.tensor([0], device=device)
                frame.coarse_ei = torch.tensor([[0], [0]], device=device)
                graph = make_batchable(frame)
                batch = Batch.from_data_list([graph, graph.clone()])
                batch.dtype = torch.float64

                self.assertEqual(batch.fixed_nodes.tolist(), [0, 2])
                self.assertEqual(batch.free_nodes.tolist(), [1, 3])
                self.assertEqual(batch.assign.tolist(), [0, 1])
                self.assertEqual(batch.coarse_ei.tolist(), [[0, 1], [0, 1]])
                single = assemble_batched_stiffness_free_coo(graph).to_dense()
                reduced = assemble_batched_stiffness_free_coo(batch).to_dense()
                full = assemble_batched_stiffness_full_coo(batch).to_dense()
                free = torch.cat([torch.arange(6, 12), torch.arange(18, 24)]).to(device)
                torch.testing.assert_close(reduced, full[free][:, free])
                torch.testing.assert_close(reduced, torch.block_diag(single, single))
