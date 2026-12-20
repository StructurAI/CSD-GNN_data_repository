"""Structural graph data and element operators used by the packaged datasets."""

from functools import partial
from typing import Optional, Tuple

import torch
from torch import vmap
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing
from torch_scatter import scatter_add

from .fem import Beam


class StructuralGraphData(Data):
    """Frame graph with separate PyG batching offsets for physical and coarse nodes."""

    def __init__(self,
                 pos: Optional[torch.Tensor] = None,
                 edge_index: Optional[torch.Tensor] = None,
                 fixed_nodes: Optional[torch.Tensor] = None,
                 mode: str = "geometric",
                 free_nodes: Optional[torch.Tensor] = None,
                 radius: Optional[torch.Tensor] = None,
                 young_modulus: Optional[torch.Tensor] = None,
                 shear_modulus: Optional[torch.Tensor] = None,
                 poisson_ratio: Optional[torch.Tensor] = None,
                 angle_a: Optional[torch.Tensor] = None,
                 angle_b: Optional[torch.Tensor] = None,
                 dtype: torch.dtype = torch.float64,
                 device="cpu"):

        super().__init__(pos=pos, edge_index=edge_index)

        # Ensure tensors are on correct device and dtype
        if self.pos is not None:
            self.pos = self.pos.to(dtype=dtype, device=device)
        if self.edge_index is not None:
            self.edge_index = self.edge_index.to(device=device)

        # Geometric properties
        self.fixed_nodes = fixed_nodes
        self.free_nodes = free_nodes
        self.mode = mode
        self.force_density = None
        self.dtype = dtype
        self.device = device

        # Base Calculators (cached instances)
        self._force_calculator = None
        self._edge_to_node = None

        # Input mode == "structural" triggers structural analysis:
        if mode == "structural" and edge_index is not None:
            self._init_fem_properties(radius, young_modulus, shear_modulus,
                                      poisson_ratio, angle_a, angle_b, edge_index.size(1))
        else:
            self._fem_initialized = False
            self.radius = None
            self.young_modulus = None
            self.shear_modulus = None
            self.poisson_ratio = None
            self.angle_a = None
            self.angle_b = None
            self.edge_stiffness = None
            self.global_stiffness = None

    def __inc__(self, key, value, *args, **kwargs):
        if key in ("free_nodes", "fixed_nodes"):
            return self.num_nodes
        if key in ("assign", "coarse_ei"):
            coarse_nodes = getattr(self, "num_coarse_nodes", None)
            if coarse_nodes is None:
                assign = getattr(self, "assign", None)
                coarse_nodes = (
                    int(assign.max().item()) + 1
                    if isinstance(assign, torch.Tensor) and assign.numel()
                    else 0
                )
            if key == "coarse_ei":
                return value.new_full((2, 1), coarse_nodes)
            return coarse_nodes
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key in ("free_nodes", "fixed_nodes", "assign"):
            return 0
        if key == "coarse_ei":
            return 1
        return super().__cat_dim__(key, value, *args, **kwargs)

    def _init_fem_properties(self, radius, young_modulus, shear_modulus,
                             poisson_ratio, angle_a, angle_b, num_edges):
        """Initialize the fem properties."""
        self.radius = self._init_param(radius, 0.1, num_edges)
        self.young_modulus = self._init_param(young_modulus, 210e6, num_edges)
        self.shear_modulus = self._init_param(shear_modulus, 80.77e6, num_edges)
        self.poisson_ratio = self._init_param(poisson_ratio, 0.3, num_edges)
        self.angle_a = self._init_param(angle_a, 0.0, num_edges)
        self.angle_b = self._init_param(angle_b, 0.0, num_edges)
        self.edge_stiffness = None

        # FEM Methods
        self._fem_initialized = True
        self._beam_calculator = None
        self._global_stiffness_assembler = None
        self._node_to_edge = None
        self._diagonal_sourcer = None

    def _init_param(self, value, default, num_edges):
        """Initialize parameters with proper device and dtype."""
        if value is None:
            return torch.full((num_edges,), float(default), dtype=self.dtype, device=self.device)
        elif isinstance(value, (int, float)):
            return torch.full((num_edges,), float(value), dtype=self.dtype, device=self.device)
        return value.to(dtype=self.dtype, device=self.device)

    def _ensure_fem_initialized(self):
        """Ensure the fem properties are initialized."""
        if not hasattr(self, '_fem_initialized') or not self._fem_initialized:
            raise ValueError("FEM operations require structural mode. "
                             "Initialize with mode='structural'")

    @staticmethod
    def graph_digital_trans(graph: 'StructuralGraphData') -> 'StructuralGraphData':
        """
        Convert all non-None tensor attributes of the graph to the current graph.dtype.
        """
        target_dtype = graph.dtype
        target_device = graph.device
        index_attributes = {'edge_index', 'fixed_nodes', 'free_nodes', 'assign', 'coarse_ei'}

        tensor_attributes = [
            'pos', 'edge_index', 'fixed_nodes', 'free_nodes',
            'assign', 'coarse_ei',
            'radius', 'young_modulus', 'shear_modulus', 'poisson_ratio',
            'angle_a', 'angle_b', 'edge_stiffness', 'global_stiffness',
            'force_density'
        ]

        for attr_name in tensor_attributes:
            if hasattr(graph, attr_name):
                attr_value = getattr(graph, attr_name)
                if attr_value is not None and isinstance(attr_value, torch.Tensor):
                    if attr_name in index_attributes:
                        setattr(graph, attr_name, attr_value.to(device=target_device, dtype=torch.long))
                    else:
                        setattr(graph, attr_name, attr_value.to(dtype=target_dtype, device=target_device))

        for key, value in graph.__dict__.items():
            if isinstance(value, torch.Tensor) and value is not None:
                if key in index_attributes:
                    setattr(graph, key, value.to(device=target_device, dtype=torch.long))
                else:
                    setattr(graph, key, value.to(dtype=target_dtype, device=target_device))

        if hasattr(graph, '_beam_calculator') and graph._beam_calculator is not None:
            graph._beam_calculator.dtype = target_dtype
            graph._beam_calculator.device = target_device

        graph._force_calculator = None
        graph._edge_to_node = None
        graph._node_to_edge = None
        graph._global_stiffness_assembler = None
        graph._diagonal_sourcer = None

        return graph

    def apply_fixed_mask(self, tensor: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            mask = torch.ones_like(tensor)
            fixed = self.fixed_nodes.flatten().long()
            mask[fixed] = 0.0
        return (tensor * mask).to(self.dtype)

    def remove_fixed_fixed_edges(self) -> int:
        """
        Remove edges whose two endpoints are both fixed nodes.

        Returns:
            Number of directed edges removed.
        """
        if self.edge_index is None or self.edge_index.numel() == 0:
            return 0
        if self.fixed_nodes is None or self.fixed_nodes.numel() == 0:
            return 0

        fixed = self.fixed_nodes.flatten().long()
        if fixed.numel() == 0:
            return 0

        n_nodes = int(self.pos.shape[0]) if self.pos is not None else 0
        fixed_mask = torch.zeros(n_nodes, dtype=torch.bool, device=self.edge_index.device)
        valid_fixed = fixed[(fixed >= 0) & (fixed < n_nodes)].to(device=self.edge_index.device)
        if valid_fixed.numel() == 0:
            return 0
        fixed_mask[valid_fixed] = True

        edge_index = self.edge_index.long()
        remove_mask = fixed_mask[edge_index[0]] & fixed_mask[edge_index[1]]
        removed = int(remove_mask.sum().item())
        if removed == 0:
            return 0

        keep_mask = ~remove_mask
        old_num_edges = int(edge_index.shape[1])
        self.edge_index = edge_index[:, keep_mask]

        edge_level_attrs = (
            'radius',
            'young_modulus',
            'shear_modulus',
            'poisson_ratio',
            'angle_a',
            'angle_b',
            'section_b',
            'section_h',
            'cross_section_type',
        )
        for attr_name in edge_level_attrs:
            value = getattr(self, attr_name, None)
            if isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == old_num_edges:
                setattr(self, attr_name, value[keep_mask.to(device=value.device)])

        self.edge_stiffness = None
        self.global_stiffness = None
        self._beam_calculator = None
        self._global_stiffness_assembler = None
        self._node_to_edge = None
        self._diagonal_sourcer = None
        self._force_calculator = None
        self._edge_to_node = None

        return removed

    def prune_isolated_fixed_nodes(self) -> int:
        """
        Remove fixed nodes with zero incident edges and reindex the graph in-place.

        Returns:
            Number of nodes removed.
        """
        if self.pos is None or self.pos.numel() == 0:
            return 0
        if self.fixed_nodes is None or self.fixed_nodes.numel() == 0:
            return 0

        n_nodes = int(self.pos.shape[0])
        if n_nodes == 0:
            return 0

        edge_device = self.edge_index.device if self.edge_index is not None else self.pos.device
        edge_index = (
            self.edge_index.long()
            if self.edge_index is not None
            else torch.empty((2, 0), dtype=torch.long, device=edge_device)
        )

        degree = torch.zeros(n_nodes, dtype=torch.long, device=edge_device)
        if edge_index.numel() > 0:
            ones = torch.ones(edge_index.shape[1], dtype=torch.long, device=edge_device)
            degree.index_add_(0, edge_index[0], ones)
            degree.index_add_(0, edge_index[1], ones)

        fixed = self.fixed_nodes
        if not isinstance(fixed, torch.Tensor):
            fixed = torch.tensor(fixed, dtype=torch.long, device=edge_device)
        fixed = fixed.flatten().long().to(edge_device)
        valid_fixed = fixed[(fixed >= 0) & (fixed < n_nodes)]
        if valid_fixed.numel() == 0:
            return 0

        isolated_fixed = valid_fixed[degree[valid_fixed] == 0]
        removed = int(isolated_fixed.numel())
        if removed == 0:
            return 0

        remove_mask = torch.zeros(n_nodes, dtype=torch.bool, device=edge_device)
        remove_mask[isolated_fixed] = True
        keep_mask = ~remove_mask

        for attr_name in ('pos', 'x', 'batch', 'b_node', 'force_density', 'free_mask'):
            value = getattr(self, attr_name, None)
            if isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == n_nodes:
                setattr(self, attr_name, value[keep_mask.to(device=value.device)])

        remap = torch.full((n_nodes,), -1, dtype=torch.long, device=edge_device)
        remap[keep_mask] = torch.arange(int(keep_mask.sum().item()), dtype=torch.long, device=edge_device)

        if edge_index.numel() > 0:
            self.edge_index = remap[edge_index.to(edge_device)]
        else:
            self.edge_index = edge_index

        def _reindex_nodes(nodes):
            if nodes is None:
                return None
            if not isinstance(nodes, torch.Tensor):
                nodes = torch.tensor(nodes, dtype=torch.long, device=edge_device)
            original_device = nodes.device
            flat = nodes.flatten().long().to(edge_device)
            valid = flat[(flat >= 0) & (flat < n_nodes)]
            if valid.numel() == 0:
                return torch.empty(0, dtype=torch.long, device=original_device)
            kept = valid[~remove_mask[valid]]
            if kept.numel() == 0:
                return torch.empty(0, dtype=torch.long, device=original_device)
            return remap[kept].to(device=original_device)

        self.fixed_nodes = _reindex_nodes(self.fixed_nodes)
        self.free_nodes = _reindex_nodes(self.free_nodes)
        assign = getattr(self, 'assign', None)
        if isinstance(assign, torch.Tensor):
            free_nodes = self.free_nodes.flatten().long() if isinstance(self.free_nodes, torch.Tensor) else torch.empty(0, dtype=torch.long, device=edge_device)
            if assign.numel() == free_nodes.numel():
                kept_assign = assign.flatten().long()
                _, kept_assign = torch.unique(kept_assign, sorted=True, return_inverse=True)
                self.assign = kept_assign.to(device=assign.device)
                coarse_ei = getattr(self, 'coarse_ei', None)
                if isinstance(coarse_ei, torch.Tensor) and coarse_ei.dim() == 2 and coarse_ei.shape[0] == 2:
                    max_coarse = int(self.assign.max().item()) + 1 if self.assign.numel() > 0 else 0
                    valid = (
                        (coarse_ei[0] >= 0) & (coarse_ei[1] >= 0) &
                        (coarse_ei[0] < max_coarse) &
                        (coarse_ei[1] < max_coarse)
                    )
                    self.coarse_ei = coarse_ei[:, valid].to(device=coarse_ei.device, dtype=torch.long)
                self.num_coarse_nodes = int(self.assign.max().item()) + 1 if self.assign.numel() > 0 else 0

        self.edge_stiffness = None
        self.global_stiffness = None
        self._beam_calculator = None
        self._global_stiffness_assembler = None
        self._node_to_edge = None
        self._diagonal_sourcer = None
        self._force_calculator = None
        self._edge_to_node = None

        return removed

    @property
    def force_calculator(self):
        if self._force_calculator is None:
            self._force_calculator = self.ForceCalculator(self)
        return self._force_calculator

    @property
    def edge_to_node(self):
        if self._edge_to_node is None:
            self._edge_to_node = self.EdgeToNode(self)
        return self._edge_to_node

    @property
    def beam_calculator(self):
        if self._beam_calculator is None:
            self._ensure_fem_initialized()
            self._beam_calculator = ParallelBeamCalculator(dtype=self.dtype, device=self.device)
        return self._beam_calculator

    @property
    def node_to_edge(self):
        if self._node_to_edge is None:
            self._ensure_fem_initialized()
            self._node_to_edge = self.NodeToEdge(self)
        return self._node_to_edge

    @property
    def global_stiffness_assembler(self):
        if self._global_stiffness_assembler is None:
            self._ensure_fem_initialized()
            self._global_stiffness_assembler = self.GlobalStiffnessAssembler(self)
        return self._global_stiffness_assembler

    @property
    def diagonal_sourcer(self):
        if self._diagonal_sourcer is None:
            self._diagonal_sourcer = self.EdgeStiffnessToNodeFlexibility()
        return self._diagonal_sourcer

    def system_assembly(self) -> torch.Tensor:
        self._ensure_fem_initialized()
        self.edge_stiffness = self.node_to_edge()
        return self.edge_stiffness

    def build_sparse_graph_operator(self, shift=0.0):
        """Build a reusable sparse operator on the free displacement DOFs."""
        from .memory_efficient_operator import SparseGraphOperator

        self._ensure_fem_initialized()
        return SparseGraphOperator.from_graph(self, shift=shift)

    def build_memory_efficient_operator(self, shift=0.0):
        """Build a reusable sparse operator on the free displacement DOFs."""
        from .memory_efficient_operator import MemoryEfficientOperator

        self._ensure_fem_initialized()
        return MemoryEfficientOperator.from_graph(self, shift=shift)

    def calculate_forces(self, x: torch.Tensor) -> torch.Tensor:
        edge_forces = self.force_calculator(x, self.edge_stiffness)
        return edge_forces

    def d_inv(self) -> torch.Tensor:
        return self.diagonal_sourcer(self.edge_index, self.edge_stiffness)

    def system_solve(self, x: torch.Tensor) -> torch.Tensor:
        edge_forces = self.force_calculator(x, self.edge_stiffness)
        return self.edge_to_node(self.edge_index, edge_forces, dofs=6)

    def apply_penalty_method(self, x, penalty=1e12):
        Ax = self.system_solve(x)
        penalty_term = torch.zeros_like(Ax)
        fixed = self.fixed_nodes.flatten().long()
        penalty_term[fixed] = penalty * x[fixed]
        return Ax + penalty_term

    def apply_direct_eliminate_graph_solve(self, x: torch.Tensor, dofs: int = 6) -> torch.Tensor:
        n_total = self.pos.size(0)
        x_full = torch.zeros(n_total, dofs, dtype=self.dtype, device=self.device)
        free = self.free_nodes.flatten().long()
        x_full[free] = x
        ax = self.system_solve(x_full)
        ax_ff = ax[free]
        return ax_ff

    def fdm_solve(self, x: torch.Tensor) -> torch.Tensor:
        edge_forces = self.force_calculator(x, self.force_density)
        return self.edge_to_node(self.edge_index, edge_forces, dofs=3)

    def assemble_global_stiffness(self) -> torch.Tensor:
        self._ensure_fem_initialized()
        global_stiffness = self.global_stiffness_assembler()
        return global_stiffness

    def assemble_global_stiffness_unbounded(self) -> torch.Tensor:
        self._ensure_fem_initialized()
        dense_stiffness_matrix = self.global_stiffness_assembler.assemble_dense_matrix()
        return dense_stiffness_matrix

    def to_dtype(self, dtype: Optional[torch.dtype] = None) -> 'StructuralGraphData':
        if dtype is not None:
            self.dtype = dtype
        return StructuralGraphData.graph_digital_trans(self)


    class NodeToEdge(MessagePassing):
        def __init__(self, outer):
            super().__init__(aggr='add', flow='source_to_target')
            self.outer = outer

        def forward(self):
            return self.propagate(
                self.outer.edge_index.to(torch.long),
                pos=self.outer.pos,
            )

        def message(self, pos_i, pos_j):
            T, K = self.outer.beam_calculator.forward(
                pos_j, pos_i,
                self.outer.radius, self.outer.young_modulus,
                self.outer.shear_modulus, self.outer.poisson_ratio,
                self.outer.angle_a, self.outer.angle_b
            )
            return torch.bmm(T, torch.bmm(K, T.transpose(1, 2)))

        def aggregate(self, inputs, index, ptr=None, dim_size=None):
            return inputs

    class ForceCalculator(torch.nn.Module):
        """Apply each element stiffness matrix to its two endpoint displacements."""

        def __init__(self, outer: 'StructuralGraphData'):
            super().__init__()
            self.outer = outer

            edge_index = outer.edge_index.to(torch.long)
            self.register_buffer("src", edge_index[0])
            self.register_buffer("dst", edge_index[1])

        def forward(self, x: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
            # Gather both endpoints and stack into [E, 12, 1] — single GEMM kernel
            u = torch.cat([x[self.src], x[self.dst]], dim=-1).unsqueeze(-1)
            return K.bmm(u).squeeze(-1)  # [E, 12]

    class EdgeToNode(torch.nn.Module):
        """Accumulate the two endpoint forces of each element at its nodes."""

        def __init__(self, outer: 'StructuralGraphData'):
            super().__init__()
            self.num_nodes = int(outer.pos.size(0))

            edge_index = outer.edge_index.to(torch.long)
            dofs = 6
            # Pre-expand to [E, 6] — avoids recomputing unsqueeze/expand every forward call
            src_idx = edge_index[0].unsqueeze(1).expand(-1, dofs).contiguous()
            dst_idx = edge_index[1].unsqueeze(1).expand(-1, dofs).contiguous()
            self.register_buffer("src_idx", src_idx)
            self.register_buffer("dst_idx", dst_idx)

        def forward(self, edge_index: torch.Tensor, edge_attr: torch.Tensor, dofs: int) -> torch.Tensor:
            """Use the endpoint indices cached when this operator was constructed."""
            return (
                scatter_add(edge_attr[:, :dofs],  self.src_idx, dim=0, dim_size=self.num_nodes) +
                scatter_add(edge_attr[:, dofs:],  self.dst_idx, dim=0, dim_size=self.num_nodes)
            )

    class EdgeStiffnessToNodeFlexibility(MessagePassing):
        def __init__(self):
            super().__init__(aggr='add', flow='target_to_source')

        def forward(self, edge_index, edge_stiffness):
            edge_diagonals = torch.diagonal(edge_stiffness, dim1=1, dim2=2)
            node_aggregated = self._bidirectional_propagate(edge_index, edge_diagonals)
            epsilon = torch.tensor(1e-8, device=node_aggregated.device, dtype=node_aggregated.dtype)
            node_flexibility = 1.0 / (node_aggregated + epsilon)
            return node_flexibility

        def _bidirectional_propagate(self, edge_index, edge_diagonals):
            edge_attr_forward = edge_diagonals[:, :6]
            edge_attr_backward = edge_diagonals[:, 6:]

            forward_index = edge_index
            backward_index = torch.stack([edge_index[1], edge_index[0]], dim=0)

            full_index = torch.cat([forward_index, backward_index], dim=1)
            full_edge_attr = torch.cat([edge_attr_forward, edge_attr_backward], dim=0)

            return self.propagate(full_index, x=full_edge_attr)

        def message(self, x):
            return x

        def update(self, aggr_out):
            return aggr_out

    class GlobalStiffnessAssembler(MessagePassing):
        def __init__(self, outer):
            super().__init__(aggr=None, flow='source_to_target')
            self.outer = outer

        def forward(self):
            num_nodes = self.outer.pos.size(0)
            self.dim_size = num_nodes
            assembly_data = self.propagate(
                edge_index=self.outer.edge_index,
                pos=self.outer.pos
            )
            return self._apply_boundary_conditions(
                assembly_data['values'],
                assembly_data['indices'],
                assembly_data['fixed_dofs']
            )

        def message(self, pos_i, pos_j):
            T, K_local = self.outer.beam_calculator.forward(
                pos_j, pos_i,
                self.outer.radius,
                self.outer.young_modulus,
                self.outer.shear_modulus,
                self.outer.poisson_ratio,
                self.outer.angle_a,
                self.outer.angle_b
            )
            K_global = torch.bmm(T, torch.bmm(K_local, T.transpose(1, 2)))
            return {
                'Kii': K_global[:, :6, :6],
                'Kij': K_global[:, :6, 6:],
                'Kji': K_global[:, 6:, :6],
                'Kjj': K_global[:, 6:, 6:],
                'edge_index': self.outer.edge_index
            }

        def aggregate(self, inputs, index, ptr, dim_size):
            row, col = inputs['edge_index']
            indices, values = self._generate_coo_data(
                inputs['Kii'], inputs['Kij'],
                inputs['Kji'], inputs['Kjj'],
                row, col
            )
            fixed_dofs = self._get_fixed_dofs()
            return {
                'values': values,
                'indices': indices,
                'fixed_dofs': fixed_dofs
            }

        def _generate_coo_data(self, Kii, Kij, Kji, Kjj, row, col):
            blocks = torch.stack([Kii, Kij, Kji, Kjj])
            row_offsets = torch.stack([row, row, col, col])
            col_offsets = torch.stack([row, col, row, col])

            process_block_fn = partial(self.process_block, device=row.device)
            all_values, all_indices_i, all_indices_j = vmap(process_block_fn)(blocks, row_offsets, col_offsets)

            values = all_values.reshape(-1)
            indices_i = all_indices_i.reshape(-1)
            indices_j = all_indices_j.reshape(-1)
            indices = torch.stack([indices_i, indices_j])

            return indices, values

        @staticmethod
        def process_block(block, r_offset, c_offset, device=None):
            if device is None:
                device = r_offset.device

            block_values = block.reshape(-1, 36)
            local_i, local_j = torch.meshgrid(
                torch.arange(6, device=device),
                torch.arange(6, device=device),
                indexing='ij'
            )
            local_i = local_i.reshape(-1)
            local_j = local_j.reshape(-1)

            global_i = 6 * r_offset.unsqueeze(1) + local_i.unsqueeze(0)
            global_j = 6 * c_offset.unsqueeze(1) + local_j.unsqueeze(0)

            return block_values, global_i, global_j

        def assemble_dense_matrix(self) -> torch.Tensor:
            num_nodes = self.outer.pos.size(0)
            n_dof = 6 * num_nodes

            self.dim_size = num_nodes
            assembly_data = self.propagate(
                edge_index=self.outer.edge_index,
                pos=self.outer.pos
            )

            values = assembly_data['values']
            indices = assembly_data['indices']

            K_sparse = torch.sparse_coo_tensor(
                indices, values, (n_dof, n_dof),
                device=values.device, dtype=self.outer.dtype
            ).coalesce()

            K_dense = K_sparse.to_dense()
            K_dense = (K_dense + K_dense.T) / 2
            return K_dense

        def assemble_dense_matrix_without_bcs(self) -> torch.Tensor:
            return self.assemble_dense_matrix()

        def assemble_full_system(self) -> Tuple[torch.Tensor, torch.Tensor]:
            K_dense = self.assemble_dense_matrix()

            num_nodes = self.outer.pos.size(0)
            n_dof = 6 * num_nodes
            f_dense = torch.zeros(n_dof, dtype=self.outer.dtype, device=self.outer.device)

            if hasattr(self.outer, 'f_external') and self.outer.f_external is not None:
                if self.outer.f_external.dim() == 2 and self.outer.f_external.shape[1] == 6:
                    f_dense = self.outer.f_external.view(-1)
                else:
                    raise ValueError(f"Invalid f_external shape: {self.outer.f_external.shape}")

            return K_dense, f_dense

        def get_dof_info(self) -> dict:
            num_nodes = self.outer.pos.size(0)
            n_dof = 6 * num_nodes

            fixed_dofs = self._get_fixed_dofs()

            all_dofs = torch.arange(n_dof, device=self.outer.device)
            free_mask = torch.ones(n_dof, dtype=torch.bool, device=self.outer.device)
            if len(fixed_dofs) > 0:
                free_mask[fixed_dofs] = False
            free_dofs = all_dofs[free_mask]

            return {
                'n_nodes': num_nodes,
                'n_dof': n_dof,
                'fixed_dofs': fixed_dofs,
                'free_dofs': free_dofs,
                'fixed_nodes': self.outer.fixed_nodes if hasattr(self.outer, 'fixed_nodes') else torch.tensor([])
            }

        def _apply_boundary_conditions(self, values, indices, fixed_dofs):
            size = 6 * self.dim_size
            K_sparse = torch.sparse_coo_tensor(
                indices, values, (size, size),
                device=values.device
            ).coalesce()

            if len(fixed_dofs) > 0:
                mask = torch.isin(K_sparse.indices()[0], fixed_dofs) | \
                       torch.isin(K_sparse.indices()[1], fixed_dofs)
                keep_mask = ~mask
                new_indices = K_sparse.indices()[:, keep_mask]
                new_values = K_sparse.values()[keep_mask]

                fixed_values = torch.cat([
                    torch.ones(len(fixed_dofs), device=values.device) * 1e10,
                    new_values
                ])
                fixed_indices = torch.cat([
                    torch.stack([fixed_dofs, fixed_dofs]),
                    new_indices
                ], dim=1)

                K_sparse = torch.sparse_coo_tensor(
                    fixed_indices, fixed_values, (size, size)
                ).coalesce()

            reg_values = torch.ones(size, device=values.device) * 1e-6
            reg_indices = torch.stack([torch.arange(size), torch.arange(size)]).to(values.device)
            if len(fixed_dofs) > 0:
                reg_values[fixed_dofs] = 0

            K_reg = torch.sparse_coo_tensor(reg_indices, reg_values, (size, size))
            return (K_sparse + K_reg).to(self.outer.dtype)

        def _get_fixed_dofs(self):
            if not hasattr(self.outer, 'fixed_nodes') or self.outer.fixed_nodes.numel() == 0:
                return torch.tensor([], dtype=torch.long, device=self.outer.device)
            nodes = self.outer.fixed_nodes.flatten()  # (1, N) or (N,) → (N,)
            return torch.cat([
                torch.arange(6 * int(n), 6 * int(n) + 6, device=self.outer.device)
                for n in nodes
            ])


class ParallelBeamCalculator:
    def __init__(self, dtype=torch.float32, device="cpu"):
        self.dtype = dtype
        self.device = device
        self._vectorized_beam = vmap(self._calculate_single_beam)

    def _calculate_single_beam(self, pi, pj, r, ym, sm, pr, aa, ab):
        beam = Beam(
            node_coordinates=torch.stack([pi, pj]),
            radius=r, young_modulus=ym, shear_modulus=sm,
            poisson_ratio=pr, beta_a=aa, beta_b=ab,
            dtype=self.dtype,
            device=self.device
        )
        return beam.system_transform(), beam.get_element_stiffness_matrix()

    def forward(self, pos_i, pos_j, radius, young_modulus,
                shear_modulus, poisson_ratio, angle_a, angle_b):
        if pos_i.numel() == 0:
            shape = (0, 12, 12)
            return (torch.empty(shape, dtype=self.dtype, device=self.device),
                    torch.empty(shape, dtype=self.dtype, device=self.device))
        return self._vectorized_beam(
            pos_i, pos_j, radius, young_modulus,
            shear_modulus, poisson_ratio, angle_a, angle_b
        )
