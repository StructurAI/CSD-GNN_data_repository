"""D-GNN inference on a preprocessed stiffness-adjacency graph."""

from __future__ import annotations

import torch
from torch import nn

from Scr.computational_module.training_tools.flat_graph_processor import (
    MATRIX_EDGE_INPUT_DIM,
    is_flat_matrix_graph_data,
)

from .flat_core import MODEL_HIDDEN_DIM, MODEL_NUM_ITERATIONS, FlatMatrixMeshGraphNet


def enforce_single_stiffness_edge_attr(graph):
    """Select the scaled stiffness column, including for legacy two-column inputs."""
    edge_attr = getattr(graph, "edge_attr", None)
    if not isinstance(edge_attr, torch.Tensor) or edge_attr.ndim != 2:
        raise ValueError("Flat graph is missing rank-2 edge_attr")
    if edge_attr.shape[1] == 0:
        raise ValueError("Flat graph edge_attr needs a stiffness column")
    # Legacy [length, stiffness] inputs store stiffness in the last column.
    graph.edge_attr = edge_attr[:, -1:].contiguous()
    graph.matrix_stiffness_index = torch.tensor(
        [0], dtype=torch.long, device=graph.edge_attr.device
    )
    return graph


class DGNN(nn.Module):
    """Predict a sparse lower factor on the assembled free-DOF stiffness graph."""

    def __init__(
        self,
        node_in_dim=3,
        edge_in_dim=MATRIX_EDGE_INPUT_DIM,
        hidden_dim=MODEL_HIDDEN_DIM,
        hidden_layers_encoder=1,
        hidden_layers_decoder=1,
        hidden_layers_processor=1,
        num_iterations=MODEL_NUM_ITERATIONS,
        norm_type="LayerNorm",
        use_global=False,
    ):
        super().__init__()
        # These fixed-architecture fields are accepted by historical run manifests.
        del hidden_layers_encoder, hidden_layers_decoder, hidden_layers_processor, norm_type
        self.core = FlatMatrixMeshGraphNet(
            node_in_dim=node_in_dim,
            edge_in_dim=edge_in_dim,
            hidden_dim=hidden_dim,
            num_iterations=num_iterations,
            use_global=use_global,
        )

    def forward(self, graph):
        device = next(self.parameters()).device
        if not is_flat_matrix_graph_data(graph):
            raise TypeError("D-GNN expects a preprocessed flat matrix graph.")
        matrix_graph = graph.to(device)
        enforce_single_stiffness_edge_attr(matrix_graph)
        if getattr(matrix_graph, "batch", None) is None:
            matrix_graph.batch = torch.zeros(
                matrix_graph.x.shape[0], device=device, dtype=torch.long
            )
        values, indices = self.core(matrix_graph)
        n_free = matrix_graph.x.shape[0]
        return torch.sparse_coo_tensor(indices, values, (n_free, n_free)).coalesce()


# Constructor used by earlier run manifests.
HierarchicalEdgeJacobiGNN = DGNN
