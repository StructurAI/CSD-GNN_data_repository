"""Fused sparse aggregation of a frame's reduced stiffness by physical DOF."""

import torch
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import spmm


class _ReducedStiffnessProduct:
    """Cache the exact diagonal and nonzero off-diagonal couplings for K_ff x.

    Input is the assembled free-DOF stiffness in COO format. Each row denotes
    one translation or rotation. The optional shift augments its diagonal.
    """

    def __init__(self, stiffness, shift=0.0):
        super().__init__()
        if stiffness.layout != torch.sparse_coo or stiffness.ndim != 2 or stiffness.shape[0] != stiffness.shape[1]:
            raise ValueError("Expected a square COO stiffness matrix.")
        k = stiffness.coalesce()
        rows, cols = k.indices()
        values = k.values()
        diagonal = rows == cols
        self.register_buffer("diagonal", values.new_zeros(k.shape[0]))
        self.diagonal[rows[diagonal]] = values[diagonal]
        self.diagonal += shift
        keep = ~diagonal & (values != 0)
        coupling = torch.sparse_coo_tensor(
            k.indices()[:, keep], values[keep], k.shape,
            **({"is_coalesced": True} if torch.__version__ >= "2.1" else {}),
        ).to_sparse_csr()
        self.register_buffer("coupling", coupling)

    @classmethod
    def from_graph(cls, graph, shift=0.0):
        """Build once for a structural graph or batch. Rebuild after model changes.

        For a graph with free_mask, rows follow ascending free-node order.
        Otherwise rows follow the explicit free_nodes order. Each node has six
        consecutive translation/rotation DOFs.
        """
        from .batch_calculators import assemble_batched_stiffness_free_coo

        return cls(assemble_batched_stiffness_free_coo(graph), shift=shift)

    def forward(self, x):
        """Apply the operator to [n_free_dofs] or [n_free_dofs, n_rhs]."""
        if x.ndim not in (1, 2) or x.shape[0] != self.diagonal.numel():
            raise ValueError("Expected [n_free_dofs] or [n_free_dofs, n_rhs].")
        if x.dtype != self.diagonal.dtype or x.device != self.diagonal.device:
            raise ValueError("Input must match the operator dtype and device.")
        vector = x.ndim == 1
        columns = x[:, None] if vector else x
        # Keep strided column views compatible with CUDA sparse-vector multiplication.
        columns = columns.contiguous()
        result = self.diagonal[:, None] * columns
        if self.coupling._nnz() and columns.shape[1]:
            result = result + self._coupling_product(columns)
        return result[:, 0] if vector else result


class SparseGraphOperator(_ReducedStiffnessProduct, torch.nn.Module):
    """Apply the cached off-diagonal CSR directly with SpMM."""

    def _coupling_product(self, x):
        return spmm(self.coupling, x, reduce="sum")


class MemoryEfficientOperator(_ReducedStiffnessProduct, MessagePassing):
    """Apply the same CSR through PyG's fused message-passing path."""

    def _coupling_product(self, x):
        # CSR rows are destinations and columns are sources, as propagate expects.
        return self.propagate(self.coupling, x=x)

    def message_and_aggregate(self, adj_t, x):
        return spmm(adj_t, x, reduce="sum")


# Compatibility for callers of the original direct-SpMM operator.
MemoryEfficientCalculator = SparseGraphOperator
