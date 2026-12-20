"""PyG collation and sparse stiffness assembly for six-DOF frame nodes."""

from functools import partial

import torch
from torch import vmap
from torch_geometric.nn import MessagePassing

from .struct_graph import ParallelBeamCalculator, StructuralGraphData


def normalize_structural_indices(graph, *, require_edges=False):
    """Normalize supported node and edge index layouts before batching."""
    if getattr(graph, "pos", None) is None:
        raise ValueError("Graph is missing pos; cannot normalize indices.")

    num_nodes = int(graph.pos.shape[0])
    if num_nodes <= 0:
        return graph

    def _normalize_node_index_attr(attr_name):
        value = getattr(graph, attr_name, None)
        if value is None:
            return
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value, dtype=torch.long)
        value = value.flatten().long()
        if value.numel() == 0:
            setattr(graph, attr_name, value)
            return
        min_idx = int(value.min().item())
        max_idx = int(value.max().item())
        if min_idx >= 1 and max_idx == num_nodes:
            value = value - 1
        elif min_idx < 0 or max_idx >= num_nodes:
            raise ValueError(
                f"{attr_name} index out of bounds: min={min_idx}, max={max_idx}, num_nodes={num_nodes}"
            )
        setattr(graph, attr_name, value)

    edge_index = getattr(graph, "edge_index", None)
    if require_edges and edge_index is None:
        raise ValueError("Graph is missing edge_index; cannot validate batching.")
    if edge_index is not None:
        if not isinstance(edge_index, torch.Tensor):
            edge_index = torch.as_tensor(edge_index, dtype=torch.long)
        if edge_index.dim() != 2:
            raise ValueError(
                f"edge_index must be rank-2, got shape={tuple(edge_index.shape)}"
            )
        if edge_index.shape[0] != 2:
            if edge_index.shape[1] == 2:
                edge_index = edge_index.t().contiguous()
            else:
                raise ValueError(
                    f"edge_index must have shape [2, E] or [E, 2], got {tuple(edge_index.shape)}"
                )
        edge_index = edge_index.long()
        if edge_index.numel() > 0:
            min_idx = int(edge_index.min().item())
            max_idx = int(edge_index.max().item())
            if min_idx >= 1 and max_idx == num_nodes:
                edge_index = edge_index - 1
            elif min_idx < 0 or max_idx >= num_nodes:
                raise ValueError(
                    f"edge_index out of bounds: min={min_idx}, max={max_idx}, num_nodes={num_nodes}"
                )
        graph.edge_index = edge_index

    _normalize_node_index_attr("fixed_nodes")
    _normalize_node_index_attr("free_nodes")
    return graph


# Import path used by previously serialized batchable graphs.
BatchableStructuralGraphData = StructuralGraphData


def make_batchable(graph: StructuralGraphData) -> StructuralGraphData:
    """Prepare node indices, boundary masks and coarse indices for PyG collation in place."""
    n = graph.pos.size(0)
    graph.num_nodes = n  # explicit storage for PyG ptr computation

    free_idx = graph.free_nodes.flatten().to(dtype=torch.long, device=graph.pos.device)
    fixed_idx = graph.fixed_nodes.flatten().to(
        dtype=torch.long, device=graph.pos.device
    )

    # Normalize index tensors to 1D so PyG does not try to concatenate
    # heterogeneous [1, N_i] shapes across samples.
    graph.free_nodes = free_idx
    graph.fixed_nodes = fixed_idx

    free_mask = torch.zeros(n, dtype=torch.bool, device=graph.pos.device)
    fixed_mask = torch.zeros(n, dtype=torch.bool, device=graph.pos.device)
    free_mask[free_idx] = True
    fixed_mask[fixed_idx] = True

    graph.free_mask = free_mask  # [N_nodes] bool — per-node, no offset needed
    graph.fixed_mask = fixed_mask  # [N_nodes] bool — per-node, no offset needed
    if hasattr(graph, "assign") and isinstance(graph.assign, torch.Tensor):
        graph.assign = graph.assign.flatten().to(
            dtype=torch.long, device=graph.pos.device
        )
        graph.num_coarse_nodes = (
            int(graph.assign.max().item()) + 1 if graph.assign.numel() > 0 else 0
        )
    if hasattr(graph, "coarse_ei") and isinstance(graph.coarse_ei, torch.Tensor):
        graph.coarse_ei = graph.coarse_ei.to(dtype=torch.long, device=graph.pos.device)
    return graph


class BatchStiffnessAssembler(MessagePassing):
    """Assembles the global dense stiffness matrix using raw tensors.

    Mirrors StructuralGraphData.GlobalStiffnessAssembler but takes tensors
    directly so it works on a Batch-collated graph.
    """

    def __init__(
        self,
        pos,
        edge_index,
        radius,
        young_modulus,
        shear_modulus,
        poisson_ratio,
        angle_a,
        angle_b,
        dtype=torch.float32,
        device="cpu",
    ):
        super().__init__(aggr=None, flow="source_to_target")
        self._pos = pos
        self._edge_index = edge_index
        self._radius = radius
        self._young_modulus = young_modulus
        self._shear_modulus = shear_modulus
        self._poisson_ratio = poisson_ratio
        self._angle_a = angle_a
        self._angle_b = angle_b
        self._dtype = dtype
        self._device = device
        self._beam_calc = ParallelBeamCalculator(dtype=dtype, device=device)

    def assemble(self) -> torch.Tensor:
        num_nodes = self._pos.size(0)
        n_dof = 6 * num_nodes
        self.dim_size = num_nodes

        assembly_data = self.propagate(edge_index=self._edge_index, pos=self._pos)

        K_sparse = torch.sparse_coo_tensor(
            assembly_data["indices"],
            assembly_data["values"],
            (n_dof, n_dof),
            device=self._device,
            dtype=self._dtype,
        ).coalesce()

        K_dense = K_sparse.to_dense()
        return (K_dense + K_dense.T) / 2

    def message(self, pos_i, pos_j):
        T, K_local = self._beam_calc.forward(
            pos_j,
            pos_i,
            self._radius,
            self._young_modulus,
            self._shear_modulus,
            self._poisson_ratio,
            self._angle_a,
            self._angle_b,
        )
        K_global = torch.bmm(T, torch.bmm(K_local, T.transpose(1, 2)))
        return {
            "Kii": K_global[:, :6, :6],
            "Kij": K_global[:, :6, 6:],
            "Kji": K_global[:, 6:, :6],
            "Kjj": K_global[:, 6:, 6:],
            "edge_index": self._edge_index,
        }

    def aggregate(self, inputs, index, ptr, dim_size):
        row, col = inputs["edge_index"]
        indices, values = self._generate_coo_data(
            inputs["Kii"], inputs["Kij"], inputs["Kji"], inputs["Kjj"], row, col
        )
        return {"values": values, "indices": indices}

    def _generate_coo_data(self, Kii, Kij, Kji, Kjj, row, col):
        blocks = torch.stack([Kii, Kij, Kji, Kjj])
        row_offsets = torch.stack([row, row, col, col])
        col_offsets = torch.stack([row, col, row, col])

        process_block_fn = partial(self._process_block, device=row.device)
        all_values, all_indices_i, all_indices_j = vmap(process_block_fn)(
            blocks, row_offsets, col_offsets
        )

        values = all_values.reshape(-1)
        indices = torch.stack([all_indices_i.reshape(-1), all_indices_j.reshape(-1)])
        return indices, values

    @staticmethod
    def _process_block(block, r_offset, c_offset, device=None):
        if device is None:
            device = r_offset.device
        block_values = block.reshape(-1, 36)
        local_i, local_j = torch.meshgrid(
            torch.arange(6, device=device),
            torch.arange(6, device=device),
            indexing="ij",
        )
        local_i = local_i.reshape(-1)
        local_j = local_j.reshape(-1)
        global_i = 6 * r_offset.unsqueeze(1) + local_i.unsqueeze(0)
        global_j = 6 * c_offset.unsqueeze(1) + local_j.unsqueeze(0)
        return block_values, global_i, global_j


def _batch_assembler(batched_graph):
    return BatchStiffnessAssembler(
        pos=batched_graph.pos,
        edge_index=batched_graph.edge_index,
        radius=batched_graph.radius,
        young_modulus=batched_graph.young_modulus,
        shear_modulus=batched_graph.shear_modulus,
        poisson_ratio=batched_graph.poisson_ratio,
        angle_a=batched_graph.angle_a,
        angle_b=batched_graph.angle_b,
        dtype=getattr(batched_graph, "dtype", batched_graph.pos.dtype),
        device=batched_graph.pos.device,
    )


def assemble_batched_stiffness(batched_graph) -> torch.Tensor:
    """Assemble the symmetric dense stiffness matrix for a batch of frames."""
    return _batch_assembler(batched_graph).assemble()


def assemble_batched_stiffness_full_coo(batched_graph) -> torch.Tensor:
    """Assemble the full-DOF stiffness matrix (no boundary-condition filtering).

    Same kernel as assemble_batched_stiffness_free_coo but returns a sparse
    COO tensor of shape [n_dof, n_dof] covering ALL degrees of freedom.
    This is the batched equivalent of
    StructuralGraphData.assemble_global_stiffness_unbounded().

    Returns
    -------
    torch.sparse_coo_tensor, shape [n_dof, n_dof]
        Symmetrised, coalesced full stiffness matrix.
    """
    dtype = getattr(batched_graph, "dtype", batched_graph.pos.dtype)
    device = batched_graph.pos.device
    num_nodes = batched_graph.pos.size(0)
    n_dof = num_nodes * 6

    assembler = _batch_assembler(batched_graph)
    assembler.dim_size = num_nodes
    assembly_data = assembler.propagate(
        edge_index=batched_graph.edge_index,
        pos=batched_graph.pos,
    )
    raw_indices = assembly_data["indices"]  # [2, nnz]
    raw_values = assembly_data["values"]  # [nnz]

    # Symmetrise in COO: K_sym = (K + K^T) / 2
    sym_indices = torch.cat([raw_indices, raw_indices.flip(0)], dim=1)
    sym_values = torch.cat([raw_values, raw_values]) * 0.5
    return torch.sparse_coo_tensor(
        sym_indices,
        sym_values,
        (n_dof, n_dof),
        device=device,
        dtype=dtype,
    ).coalesce()


def assemble_batched_stiffness_free_coo(batched_graph) -> torch.Tensor:
    """Assemble the stiffness matrix for a batched graph, applying direct-elimination
    boundary conditions at assembly time.

    Treats the entire batched graph as one big graph (same logic as
    GlobalStiffnessAssembler in struct_graph.py).  Fixed DOFs are eliminated by
    simply discarding their rows and columns: only free-DOF entries are kept and
    remapped to [0, N_free_dofs).

    Returns
    -------
    torch.sparse_coo_tensor, shape [N_free_dofs, N_free_dofs]
        Symmetrised, coalesced stiffness matrix restricted to free DOFs.
    """
    K_full = assemble_batched_stiffness_full_coo(batched_graph)
    device = K_full.device
    n_dof = K_full.shape[0]
    num_nodes = batched_graph.pos.size(0)
    free_mask = getattr(batched_graph, "free_mask", None)
    if free_mask is not None:
        free_nodes = free_mask.nonzero(as_tuple=True)[0].to(device=device)
    elif getattr(batched_graph, "free_nodes", None) is not None:
        free_nodes = batched_graph.free_nodes.reshape(-1).to(
            device=device, dtype=torch.long
        )
    else:
        fixed = getattr(batched_graph, "fixed_nodes", None)
        if fixed is None:
            raise ValueError(
                "Supply free_mask, free_nodes or fixed_nodes for reduced assembly."
            )
        available = torch.ones(num_nodes, device=device, dtype=torch.bool)
        available[fixed.reshape(-1).to(device=device, dtype=torch.long)] = False
        free_nodes = available.nonzero(as_tuple=True)[0]
    # Each node → 6 consecutive DOFs
    free_dofs = (free_nodes.unsqueeze(1) * 6 + torch.arange(6, device=device)).reshape(
        -1
    )  # [N_free_nodes * 6]
    n_free_dofs = free_dofs.numel()

    # ── 4. Build global-DOF → free-DOF remapping ─────────────────────────────────
    dof_map = torch.full((n_dof,), -1, dtype=torch.long, device=device)
    dof_map[free_dofs] = torch.arange(n_free_dofs, device=device)

    # ── 5. Filter: keep only entries where both row and col are free DOFs ─────────
    ki = K_full.indices()
    kv = K_full.values()
    r_mapped = dof_map[ki[0]]
    c_mapped = dof_map[ki[1]]
    mask = (r_mapped >= 0) & (c_mapped >= 0)

    free_indices = torch.stack([r_mapped[mask], c_mapped[mask]])
    free_values = kv[mask]

    return torch.sparse_coo_tensor(
        free_indices,
        free_values,
        (n_free_dofs, n_free_dofs),
        device=device,
        dtype=K_full.dtype,
    ).coalesce()
