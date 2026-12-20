"""Hierarchical structural and degree-of-freedom graph preconditioner."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import Batch

from config import SETTINGS
from Scr.computational_module.batch_calculators import (
    make_batchable,
    normalize_structural_indices,
)
from Scr.computational_module.free_only_propagation import (
    build_free_node_local_index,
    filter_free_free_edges,
    get_structural_free_nodes,
)
from Scr.computational_module.training_tools.dof_subgraph_connectivity import (
    DOFLevelConnectivityNew,
)
from Scr.computational_module.training_tools.feature_processing import (
    get_block_scales,
    get_structural_edge_features,
    get_structural_node_features,
)

from .structural_layers import StructuralMessagePassingBlock

COUPLING_TYPE = {
    "translation-translation": 0,
    "rotation-rotation": 1,
    "translation-rotation": 2,
    "self-loop": 3,
}

FEATURE_MODE_STRUCTURAL_INPUT = "pinns_material"
STRUCTURAL_NODE_INPUT_DIM = 4
STRUCTURAL_EDGE_INPUT_DIM = 7
MODEL_HIDDEN_DIM = 128
MODEL_NUM_STRUCTURAL_LAYERS = 1
MODEL_NUM_HEADS = 4
MODEL_DROPOUT = 0.03
MODEL_DOF_EDGE_DIM = 32
MODEL_DECODER_HEAD_DIM_1 = 64
MODEL_DECODER_HEAD_DIM_2 = 32
DOF_PAIR_EMBED_DIM = 32
DOF_PATTERN_EMBED_DIM = 32

# The evaluation driver uses this hook when preparing a structural model batch.
_normalize_structural_graph_indices_inplace = normalize_structural_indices


def _validate_batched_graph_indices(graph, label="batched_graph"):
    """Validate batch offsets, graph separation, and fixity index agreement."""
    if getattr(graph, "pos", None) is None or getattr(graph, "edge_index", None) is None:
        raise ValueError(f"{label} is missing pos or edge_index.")
    num_nodes = int(graph.pos.shape[0])
    edge_index = graph.edge_index
    if edge_index.dim() != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"{label}.edge_index must be [2, E], got {tuple(edge_index.shape)}")
    if edge_index.numel() > 0:
        min_idx = int(edge_index.min().item())
        max_idx = int(edge_index.max().item())
        if min_idx < 0 or max_idx >= num_nodes:
            raise ValueError(
                f"{label}.edge_index out of bounds after batching: min={min_idx}, max={max_idx}, num_nodes={num_nodes}"
            )

    batch_idx = getattr(graph, "batch", None)
    if batch_idx is not None:
        batch_idx = batch_idx.to(device=edge_index.device, dtype=torch.long).flatten()
        if batch_idx.numel() != num_nodes:
            raise ValueError(
                f"{label}.batch must have one graph id per node: "
                f"got {batch_idx.numel()} for {num_nodes} nodes"
            )
        if edge_index.numel() > 0:
            src, dst = edge_index
            if (batch_idx[src] != batch_idx[dst]).any():
                raise ValueError(f"{label}.edge_index contains a cross-sample structural edge.")

    masks = {}
    for attr_name in ("free_mask", "fixed_mask"):
        value = getattr(graph, attr_name, None)
        if value is not None:
            value = value.to(device=edge_index.device, dtype=torch.bool).flatten()
            if value.numel() != num_nodes:
                raise ValueError(
                    f"{label}.{attr_name} must have length {num_nodes}, got {value.numel()}"
                )
            masks[attr_name] = value

    if "free_mask" in masks and "fixed_mask" in masks:
        if (masks["free_mask"] & masks["fixed_mask"]).any():
            raise ValueError(f"{label} has nodes marked both free and fixed.")

    for attr_name in ("free_nodes", "fixed_nodes"):
        value = getattr(graph, attr_name, None)
        if isinstance(value, torch.Tensor) and value.numel() > 0:
            value = value.to(device=edge_index.device, dtype=torch.long).flatten()
            min_idx = int(value.min().item())
            max_idx = int(value.max().item())
            if min_idx < 0 or max_idx >= num_nodes:
                raise ValueError(
                    f"{label}.{attr_name} out of bounds after batching: min={min_idx}, max={max_idx}, num_nodes={num_nodes}"
                )

            mask_name = "free_mask" if attr_name == "free_nodes" else "fixed_mask"
            if mask_name in masks:
                if value.numel() != int(masks[mask_name].sum().item()):
                    raise ValueError(
                        f"{label}.{attr_name} and {label}.{mask_name} have different cardinalities."
                    )
                if not bool(masks[mask_name][value].all().item()):
                    raise ValueError(f"{label}.{attr_name} disagrees with {label}.{mask_name}.")


def _rebuild_batched_fixity_indices_from_masks(graph):
    """Make batched global node-index lists agree with the collated masks."""
    if getattr(graph, "free_mask", None) is not None:
        graph.free_nodes = graph.free_mask.nonzero(as_tuple=True)[0].long()
    if getattr(graph, "fixed_mask", None) is not None:
        graph.fixed_nodes = graph.fixed_mask.nonzero(as_tuple=True)[0].long()
    return graph


def build_structural_batch(graphs, _device):
    """Collate device-resident graphs and validate global free-node indices."""

    def _clear_batch_incompatible_graph_tensors(graph_obj):
        for attr in (
            "edge_stiffness",
            "global_stiffness",
            "force_density",
        ):
            if hasattr(graph_obj, attr):
                setattr(graph_obj, attr, None)
        for attr in (
            "_beam_calculator",
            "_global_stiffness_assembler",
            "_node_to_edge",
            "_diagonal_sourcer",
            "_force_calculator",
            "_edge_to_node",
        ):
            if hasattr(graph_obj, attr):
                setattr(graph_obj, attr, None)
        for attr in (
            "assign",
            "coarse_ei",
            "coarse_edge_attr",
            "num_coarse_nodes",
            "coarsening_version",
            "coarsening_target_ratio",
        ):
            if hasattr(graph_obj, attr):
                delattr(graph_obj, attr)

    batchable_graphs = []
    for graph in graphs:
        _clear_batch_incompatible_graph_tensors(graph)
        make_batchable(graph)
        batchable_graphs.append(graph)

    batched_graph = Batch.from_data_list(batchable_graphs)
    _rebuild_batched_fixity_indices_from_masks(batched_graph)
    _validate_batched_graph_indices(batched_graph, label="structural_batch")
    return batched_graph


class DOFCouplingSemantics(nn.Module):
    """Shared local semantics for DOF pairs and structural patterns.

    This module deliberately contains no graph-level pooling and no virtual
    global node.  Both decoder paths use the same semantic table, so a given
    DOF pair has the same meaning for every sample.
    """

    def __init__(
        self, coupling_embedding_dim=DOF_PAIR_EMBED_DIM, pattern_embedding_dim=DOF_PATTERN_EMBED_DIM
    ):
        super().__init__()
        self.dof_embedding = nn.Embedding(6, coupling_embedding_dim)
        self.coupling_embedding = nn.Embedding(4, coupling_embedding_dim)
        self.pattern_embedding = nn.Embedding(7, pattern_embedding_dim)

    @property
    def pair_dim(self):
        return int(3 * self.coupling_embedding.embedding_dim)

    @property
    def pattern_dim(self):
        return int(self.pattern_embedding.embedding_dim)

    def pair_features(self, src_dof_idx, dst_dof_idx):
        """Return an embedding for each local DOF pair."""
        coupling_type = torch.full_like(src_dof_idx, COUPLING_TYPE["translation-rotation"])
        src_translation = src_dof_idx < 3
        dst_translation = dst_dof_idx < 3
        coupling_type = torch.where(
            src_translation & dst_translation,
            torch.full_like(coupling_type, COUPLING_TYPE["translation-translation"]),
            coupling_type,
        )
        coupling_type = torch.where(
            (~src_translation) & (~dst_translation),
            torch.full_like(coupling_type, COUPLING_TYPE["rotation-rotation"]),
            coupling_type,
        )
        coupling_type = torch.where(
            src_dof_idx == dst_dof_idx,
            torch.full_like(coupling_type, COUPLING_TYPE["self-loop"]),
            coupling_type,
        )
        return torch.cat(
            [
                self.dof_embedding(src_dof_idx.long()),
                self.dof_embedding(dst_dof_idx.long()),
                self.coupling_embedding(coupling_type.long()),
            ],
            dim=-1,
        )

    def pattern_features(self, pattern_indices):
        return self.pattern_embedding(pattern_indices.long())


class DOFLevelDecoder(nn.Module):
    """DOF decoder: nodes predict diagonal entries, edges predict off-diagonal entries."""

    def __init__(
        self,
        input_dim,
        dof_edge_dim,
        hidden_dim,
        dropout=0.05,
        with_feedback=True,
        semantics=None,
        use_message_passing=True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.with_feedback = with_feedback
        self.use_message_passing = bool(use_message_passing)
        self.semantics = semantics if semantics is not None else DOFCouplingSemantics()
        self.edge_chunk_size = SETTINGS["dof_edge_chunk_size"]
        self.dense_memory_fraction = SETTINGS["dof_dense_memory_fraction"]

        # The structural/DOF features are augmented with the pattern embedding
        # for the associated structural block before entering this decoder.
        self.input_dim = input_dim + self.semantics.pattern_dim
        self.edge_feature_dim = dof_edge_dim + self.semantics.pair_dim
        self.input_norm = nn.LayerNorm(self.input_dim)
        self.node_encoder = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_encoder_norm = nn.LayerNorm(hidden_dim)
        self.edge_processor = nn.Sequential(
            nn.Linear(hidden_dim * 2 + self.edge_feature_dim, hidden_dim),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_processor_norm = nn.LayerNorm(hidden_dim)
        self.node_updater = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_updater_norm = nn.LayerNorm(hidden_dim)
        self.diag_head = nn.Sequential(
            nn.Linear(hidden_dim, MODEL_DECODER_HEAD_DIM_1),
            nn.ReLU(inplace=True),
            nn.Linear(MODEL_DECODER_HEAD_DIM_1, MODEL_DECODER_HEAD_DIM_2),
            nn.ReLU(inplace=True),
            nn.Linear(MODEL_DECODER_HEAD_DIM_2, 1),
        )
        self.offdiag_head = nn.Sequential(
            nn.Linear(hidden_dim, MODEL_DECODER_HEAD_DIM_1),
            nn.ReLU(inplace=True),
            nn.Linear(MODEL_DECODER_HEAD_DIM_1, MODEL_DECODER_HEAD_DIM_2),
            nn.ReLU(inplace=True),
            nn.Linear(MODEL_DECODER_HEAD_DIM_2, 1),
        )
        if self.with_feedback:
            self.feedback_extractor = nn.Sequential(
                nn.Linear(36, hidden_dim // 2),
                nn.LeakyReLU(negative_slope=0.3, inplace=True),
                nn.Linear(hidden_dim // 2, hidden_dim),
            )
            self.feedback_norm = nn.LayerNorm(hidden_dim)

    def _assemble_blocks(self, diag_values, dof_edge_index, offdiag_values):
        num_struct_edges = diag_values.shape[0] // 6
        device = diag_values.device
        dtype = diag_values.dtype
        blocks = torch.zeros(num_struct_edges, 6, 6, device=device, dtype=dtype)
        d = torch.arange(6, device=device)
        blocks[:, d, d] = diag_values.view(num_struct_edges, 6)

        if dof_edge_index.shape[1] > 0:
            row, col = dof_edge_index
            block_idx = row // 6
            local_row = row % 6
            local_col = col % 6
            blocks[block_idx, local_row, local_col] = offdiag_values
        return blocks

    def _should_use_dense_path(self, num_dof_nodes, num_edges, dof_edge_dim, device, dtype):
        if num_edges == 0:
            return True
        if device.type != "cuda" or not torch.cuda.is_available():
            return True
        free_bytes, _ = torch.cuda.mem_get_info(device)
        hidden_dim = self.hidden_dim
        elem_size = torch.tensor([], device=device, dtype=dtype).element_size()
        est_bytes = elem_size * (
            num_edges * (5 * hidden_dim + dof_edge_dim + 1) + num_dof_nodes * (3 * hidden_dim + 1)
        )
        return est_bytes <= self.dense_memory_fraction * float(free_bytes)

    def forward(
        self,
        dof_features,
        dof_edge_index,
        dof_edge_attr=None,
        block_pattern_context=None,
        use_message_passing=None,
    ):
        device = dof_features.device
        num_dof_nodes = dof_features.shape[0]
        if use_message_passing is None:
            use_message_passing = self.use_message_passing
        use_message_passing = bool(use_message_passing)

        if num_dof_nodes % 6 != 0:
            raise ValueError(
                f"DOF decoder expects 6 DOFs per structural block, got {num_dof_nodes}."
            )
        num_blocks = num_dof_nodes // 6
        if block_pattern_context is None:
            pattern_context = dof_features.new_zeros(num_blocks, self.semantics.pattern_dim)
        else:
            if block_pattern_context.ndim != 2 or block_pattern_context.shape != (
                num_blocks,
                self.semantics.pattern_dim,
            ):
                raise ValueError(
                    "block_pattern_context must have shape "
                    f"[{num_blocks}, {self.semantics.pattern_dim}], got "
                    f"{tuple(block_pattern_context.shape)}"
                )
            pattern_context = block_pattern_context.to(device=device, dtype=dof_features.dtype)
        pattern_per_dof = (
            pattern_context.unsqueeze(1)
            .expand(-1, 6, -1)
            .reshape(num_dof_nodes, self.semantics.pattern_dim)
        )
        dof_features = torch.cat([dof_features, pattern_per_dof], dim=1)

        dof_features = self.input_norm(dof_features)
        node_hidden = self.node_encoder_norm(self.node_encoder(dof_features))

        updated_nodes = node_hidden
        offdiag_values = torch.zeros((0,), device=device, dtype=node_hidden.dtype)
        if dof_edge_index.shape[1] > 0:
            row, col = dof_edge_index
            num_edges = int(dof_edge_index.shape[1])
            if dof_edge_attr is None:
                src_dofs = (row % 6).to(dtype=dof_features.dtype) / 5.0
                dst_dofs = (col % 6).to(dtype=dof_features.dtype) / 5.0
                dof_edge_attr = torch.stack(
                    [
                        src_dofs,
                        dst_dofs,
                        torch.zeros(len(row), device=device, dtype=dof_features.dtype),
                    ],
                    dim=1,
                )
            pair_attr = self.semantics.pair_features(row % 6, col % 6)
            decoder_edge_attr = torch.cat([dof_edge_attr, pair_attr], dim=1)
            decoder_edge_dim = int(decoder_edge_attr.shape[1])
            agg = torch.zeros(
                num_dof_nodes, self.hidden_dim, device=device, dtype=node_hidden.dtype
            )
            msg_count = torch.zeros(num_dof_nodes, 1, device=device, dtype=node_hidden.dtype)
            offdiag_values = torch.empty((num_edges,), device=device, dtype=node_hidden.dtype)

            if self._should_use_dense_path(
                num_dof_nodes, num_edges, decoder_edge_dim, device, node_hidden.dtype
            ):
                src_hidden = node_hidden[row]
                dst_hidden = node_hidden[col]
                edge_input = torch.cat([src_hidden, dst_hidden, decoder_edge_attr], dim=1)
                edge_hidden = self.edge_processor_norm(self.edge_processor(edge_input))
                if use_message_passing:
                    agg.index_add_(0, row, edge_hidden)
                    agg.index_add_(0, col, edge_hidden)
                    ones = torch.ones((num_edges, 1), device=device, dtype=node_hidden.dtype)
                    msg_count.index_add_(0, row, ones)
                    msg_count.index_add_(0, col, ones)
                offdiag_values.copy_(self.offdiag_head(edge_hidden).squeeze(-1))
            else:
                for start in range(0, num_edges, self.edge_chunk_size):
                    end = min(start + self.edge_chunk_size, num_edges)
                    row_chunk = row[start:end]
                    col_chunk = col[start:end]
                    edge_input = torch.cat(
                        [
                            node_hidden[row_chunk],
                            node_hidden[col_chunk],
                            decoder_edge_attr[start:end],
                        ],
                        dim=1,
                    )
                    edge_hidden_chunk = self.edge_processor_norm(self.edge_processor(edge_input))
                    if use_message_passing:
                        agg.index_add_(0, row_chunk, edge_hidden_chunk)
                        agg.index_add_(0, col_chunk, edge_hidden_chunk)
                        ones = torch.ones((end - start, 1), device=device, dtype=node_hidden.dtype)
                        msg_count.index_add_(0, row_chunk, ones)
                        msg_count.index_add_(0, col_chunk, ones)
                    offdiag_values[start:end] = self.offdiag_head(edge_hidden_chunk).squeeze(-1)

            if use_message_passing:
                msg_count = torch.clamp(msg_count, min=1.0)
                node_update_input = torch.cat([node_hidden, agg / msg_count], dim=1)
                updated_nodes = node_hidden + self.node_updater_norm(
                    self.node_updater(node_update_input)
                )

        diag_values = self.diag_head(updated_nodes).squeeze(-1)
        block_matrices = self._assemble_blocks(diag_values, dof_edge_index, offdiag_values)

        if not self.with_feedback:
            return block_matrices

        block_flattened = block_matrices.reshape(block_matrices.shape[0], -1)
        feedback_info = self.feedback_norm(self.feedback_extractor(block_flattened))
        return block_matrices, feedback_info


class NodeDOFDecoder(nn.Module):
    """Node-block decoder with node->diagonal and edge->off-diagonal outputs."""

    def __init__(
        self,
        structural_dim,
        dof_node_dim=9,
        dof_edge_dim=MODEL_DOF_EDGE_DIM,
        hidden_dim=MODEL_HIDDEN_DIM,
        dropout=0.05,
        semantics=None,
        use_message_passing=True,
    ):
        super().__init__()
        self.semantics = semantics if semantics is not None else DOFCouplingSemantics()
        input_dim = structural_dim + dof_node_dim
        self.decoder = DOFLevelDecoder(
            input_dim=input_dim,
            dof_edge_dim=dof_edge_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            with_feedback=False,
            semantics=self.semantics,
            use_message_passing=use_message_passing,
        )

    def forward(
        self,
        h_dof,
        dof_node_features,
        node_dof_edge_index,
        node_dof_edge_attr,
        node_pattern_context=None,
        use_message_passing=None,
    ):
        dof_features = torch.cat([h_dof, dof_node_features], dim=1)
        return self.decoder(
            dof_features,
            node_dof_edge_index,
            node_dof_edge_attr,
            block_pattern_context=node_pattern_context,
            use_message_passing=use_message_passing,
        )


class DOFFineGraphBlock(nn.Module):
    """Fine-graph smoother on the global DOF graph."""

    def __init__(self, hidden_dim, dof_edge_dim=4):
        super().__init__()
        self.edge_chunk_size = SETTINGS["dof_edge_chunk_size"]
        self.dense_memory_fraction = SETTINGS["dof_dense_memory_fraction"]
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + dof_edge_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update_norm = nn.LayerNorm(hidden_dim)

    def _should_use_dense_path(self, num_dof_nodes, num_edges, dof_edge_dim, device, dtype):
        if num_edges == 0:
            return True
        if device.type != "cuda" or not torch.cuda.is_available():
            return True
        free_bytes, _ = torch.cuda.mem_get_info(device)
        hidden_dim = self.node_norm.normalized_shape[0]
        elem_size = torch.tensor([], device=device, dtype=dtype).element_size()
        est_bytes = elem_size * (
            num_edges * (6 * hidden_dim + dof_edge_dim + 1) + num_dof_nodes * (4 * hidden_dim + 1)
        )
        return est_bytes <= self.dense_memory_fraction * float(free_bytes)

    def forward(self, h, dof_edge_index, dof_edge_attr, use_message_passing=True):
        """Update DOFs using neighbour messages or local node features."""
        if not use_message_passing:
            h_norm = self.node_norm(h)
            zero_agg = torch.zeros_like(h)
            update_input = torch.cat([h_norm, zero_agg], dim=1)
            return h + self.update_norm(self.node_mlp(update_input))
        if dof_edge_index.shape[1] == 0:
            return h
        row, col = dof_edge_index
        h_norm = self.node_norm(h)
        num_edges = int(dof_edge_index.shape[1])
        agg = torch.zeros_like(h)
        cnt = torch.zeros(h.shape[0], 1, device=h.device, dtype=h.dtype)
        dof_edge_dim = int(dof_edge_attr.shape[1]) if dof_edge_attr.dim() > 1 else 0

        if self._should_use_dense_path(int(h.shape[0]), num_edges, dof_edge_dim, h.device, h.dtype):
            msg_input = torch.cat([h_norm[row], h_norm[col], dof_edge_attr], dim=1)
            msg = self.edge_norm(self.edge_mlp(msg_input))
            ones = torch.ones((num_edges, 1), device=h.device, dtype=h.dtype)
            agg.index_add_(0, row, msg)
            agg.index_add_(0, col, msg)
            cnt.index_add_(0, row, ones)
            cnt.index_add_(0, col, ones)
        else:
            for start in range(0, num_edges, self.edge_chunk_size):
                end = min(start + self.edge_chunk_size, num_edges)
                row_chunk = row[start:end]
                col_chunk = col[start:end]
                edge_attr_chunk = dof_edge_attr[start:end]

                msg_input = torch.cat(
                    [h_norm[row_chunk], h_norm[col_chunk], edge_attr_chunk], dim=1
                )
                msg = self.edge_norm(self.edge_mlp(msg_input))
                ones = torch.ones((end - start, 1), device=h.device, dtype=h.dtype)

                agg.index_add_(0, row_chunk, msg)
                agg.index_add_(0, col_chunk, msg)
                cnt.index_add_(0, row_chunk, ones)
                cnt.index_add_(0, col_chunk, ones)

        update_input = torch.cat([h, agg / cnt.clamp(min=1.0)], dim=1)
        return h + self.update_norm(self.node_mlp(update_input))


class CSDGNN(nn.Module):
    """Predict a sparse lower factor from the structural graph and its free DOFs."""

    def __init__(
        self,
        structural_node_dim=STRUCTURAL_NODE_INPUT_DIM,
        structural_edge_dim=STRUCTURAL_EDGE_INPUT_DIM,
        dof_edge_dim=MODEL_DOF_EDGE_DIM,
        hidden_dim=MODEL_HIDDEN_DIM,
        num_structural_layers=MODEL_NUM_STRUCTURAL_LAYERS,
        num_heads=MODEL_NUM_HEADS,
        dropout=MODEL_DROPOUT,
        enable_dof_message_passing=True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.enable_dof_message_passing = bool(enable_dof_message_passing)
        self.dof_connectivity = DOFLevelConnectivityNew()
        self.dof_node_dim = 9
        self.coupling_semantics = DOFCouplingSemantics()

        self.dof_node_embedding = nn.Embedding(6, self.dof_node_dim)
        self.dof_edge_embedding = nn.Embedding(4, dof_edge_dim)
        self._init_subgraph_embeddings()

        self.structural_node_encoder = nn.Sequential(
            nn.Linear(structural_node_dim, hidden_dim), nn.ReLU(inplace=True)
        )
        self.node_encoder_norm = nn.LayerNorm(hidden_dim)

        self.structural_edge_encoder = nn.Sequential(
            nn.Linear(structural_edge_dim, hidden_dim), nn.ReLU(inplace=True)
        )
        self.edge_encoder_norm = nn.LayerNorm(hidden_dim)

        self.structural_layers = nn.ModuleList(
            [
                StructuralMessagePassingBlock(
                    node_dim=hidden_dim,
                    edge_dim=hidden_dim,
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                )
                for _ in range(num_structural_layers)
            ]
        )

        self.edge_channel = DOFLevelDecoder(
            input_dim=hidden_dim * 2 + self.dof_node_dim,
            dof_edge_dim=dof_edge_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            with_feedback=False,
            semantics=self.coupling_semantics,
            use_message_passing=self.enable_dof_message_passing,
        )

        self.node_channel = NodeDOFDecoder(
            structural_dim=hidden_dim,
            dof_node_dim=self.dof_node_dim,
            dof_edge_dim=dof_edge_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            semantics=self.coupling_semantics,
            use_message_passing=self.enable_dof_message_passing,
        )

        self.struct_from_dof = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.struct_from_dof_norm = nn.LayerNorm(hidden_dim)
        # Both module paths are present in the distributed checkpoint.
        self.structural_pre_layers = nn.ModuleList(self.structural_layers)
        self.structural_assim_layer = StructuralMessagePassingBlock(
            node_dim=hidden_dim,
            edge_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
        )
        self.dof_seed_lift = nn.Sequential(
            nn.Linear(hidden_dim + self.dof_node_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.dof_seed_lift_norm = nn.LayerNorm(hidden_dim)
        self.fine_lift = nn.Sequential(
            nn.Linear(hidden_dim * 2 + self.dof_node_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fine_lift_norm = nn.LayerNorm(hidden_dim)
        self.fine_dof_block = DOFFineGraphBlock(hidden_dim, dof_edge_dim)

    def _init_subgraph_embeddings(self):
        with torch.no_grad():
            nn.init.normal_(self.dof_node_embedding.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.dof_edge_embedding.weight, mean=0.0, std=0.02)

            base_translation = torch.randn(self.dof_node_dim) * 0.05
            base_rotation = torch.randn(self.dof_node_dim) * 0.05
            small_noise = 0.01 * torch.randn(3, self.dof_node_dim)

            self.dof_node_embedding.weight[0:3] = base_translation.unsqueeze(0) + small_noise
            self.dof_node_embedding.weight[3:6] = base_rotation.unsqueeze(0) + small_noise

    @staticmethod
    def _coupling_type_ids(src_dof_idx, dst_dof_idx):
        same = src_dof_idx == dst_dof_idx
        src_is_translation = src_dof_idx < 3
        dst_is_translation = dst_dof_idx < 3
        src_is_rotation = ~src_is_translation
        dst_is_rotation = ~dst_is_translation

        coupling_type = torch.full_like(src_dof_idx, COUPLING_TYPE["translation-rotation"])
        coupling_type = torch.where(
            src_is_translation & dst_is_translation,
            torch.full_like(coupling_type, COUPLING_TYPE["translation-translation"]),
            coupling_type,
        )
        coupling_type = torch.where(
            src_is_rotation & dst_is_rotation,
            torch.full_like(coupling_type, COUPLING_TYPE["rotation-rotation"]),
            coupling_type,
        )
        coupling_type = torch.where(
            same,
            torch.full_like(coupling_type, COUPLING_TYPE["self-loop"]),
            coupling_type,
        )
        return coupling_type.long()

    def _embed_coupling_types(self, src_dof_idx, dst_dof_idx):
        coupling_type = self._coupling_type_ids(src_dof_idx, dst_dof_idx)
        return self.dof_edge_embedding(coupling_type)

    def _repeat_dof_node_embeddings(self, n_items, device):
        dof_ids = torch.arange(6, device=device, dtype=torch.long)
        return self.dof_node_embedding(dof_ids).unsqueeze(0).expand(n_items, -1, -1)

    def _create_batch_dof_graph(self, h_dof, structural_edge_index, raw_diff_vectors, device):
        num_edges = structural_edge_index.shape[1]
        pattern_indices = self.dof_connectivity.classify_edge_pattern(raw_diff_vectors)
        h_dof_nodes = h_dof.view(-1, 6, self.hidden_dim)
        src_expanded = h_dof_nodes[structural_edge_index[0]]
        dst_expanded = h_dof_nodes[structural_edge_index[1]]
        dof_features = torch.cat(
            [src_expanded, dst_expanded, self._repeat_dof_node_embeddings(num_edges, device)],
            dim=2,
        )
        dof_features_flat = dof_features.view(-1, dof_features.shape[-1])
        dof_edge_index = self.dof_connectivity.get_batch_edge_indices(
            pattern_indices, device, include_diag=False
        )
        dof_edge_attr = self._embed_coupling_types(dof_edge_index[0] % 6, dof_edge_index[1] % 6)
        return dof_features_flat, dof_edge_index, dof_edge_attr, pattern_indices

    def _build_node_pattern_context(
        self, pattern_indices, structural_edge_index, n_free_nodes, device
    ):
        """Pool incident structural coupling patterns for each free node."""
        pattern_features = self.coupling_semantics.pattern_features(pattern_indices)
        context_sum = pattern_features.new_zeros(n_free_nodes, self.coupling_semantics.pattern_dim)
        context_count = pattern_features.new_zeros(n_free_nodes, 1)
        if structural_edge_index.shape[1] > 0:
            src, dst = structural_edge_index
            context_sum.index_add_(0, src, pattern_features)
            context_sum.index_add_(0, dst, pattern_features)
            ones = pattern_features.new_ones(pattern_indices.shape[0], 1)
            context_count.index_add_(0, src, ones)
            context_count.index_add_(0, dst, ones)
        return context_sum / context_count.clamp_min(1.0)

    def _build_node_dof_edge_index(
        self, raw_diff_vectors, structural_edge_index, n_free_nodes, device
    ):
        src_fi = structural_edge_index[0]
        dst_fi = structural_edge_index[1]
        pattern_indices = self.dof_connectivity.classify_edge_pattern(raw_diff_vectors)
        # Union of all off-diagonal DOF connections induced by incident structural edges.
        mask_table = self.dof_connectivity.pattern_offdiag_mask_table.to(device)
        edge_dof_masks = mask_table[pattern_indices].to(dtype=raw_diff_vectors.dtype)
        node_dof_masks_f = torch.zeros(
            n_free_nodes, 30, device=device, dtype=raw_diff_vectors.dtype
        )
        node_dof_masks_f.index_add_(0, src_fi, edge_dof_masks)
        node_dof_masks_f.index_add_(0, dst_fi, edge_dof_masks)
        node_dof_masks = node_dof_masks_f > 0
        full_src = self.dof_connectivity.full_pattern[0].to(device)
        full_dst = self.dof_connectivity.full_pattern[1].to(device)
        node_idx, dof_e_idx = node_dof_masks.nonzero(as_tuple=True)
        dof_src = node_idx * 6 + full_src[dof_e_idx]
        dof_dst = node_idx * 6 + full_dst[dof_e_idx]
        return torch.stack([dof_src, dof_dst], dim=0)

    def _expand_to_dof(self, h_nodes_stage1, h_nodes_stage2):
        if h_nodes_stage1.shape != h_nodes_stage2.shape:
            raise ValueError(
                f"Expected structural features with matching shapes, got "
                f"{tuple(h_nodes_stage1.shape)} vs {tuple(h_nodes_stage2.shape)}"
            )
        n, D, device = h_nodes_stage2.shape[0], h_nodes_stage2.shape[1], h_nodes_stage2.device
        h_stage1_exp = h_nodes_stage1.unsqueeze(1).expand(-1, 6, -1).reshape(n * 6, D)
        h_stage2_exp = h_nodes_stage2.unsqueeze(1).expand(-1, 6, -1).reshape(n * 6, D)
        dof_node_embed = self._repeat_dof_node_embeddings(n, device).reshape(
            n * 6, self.dof_node_dim
        )
        return torch.cat([h_stage1_exp, h_stage2_exp, dof_node_embed], dim=1)

    def _expand_single_to_dof(self, h_nodes):
        n, D, device = h_nodes.shape[0], h_nodes.shape[1], h_nodes.device
        h_exp = h_nodes.unsqueeze(1).expand(-1, 6, -1).reshape(n * 6, D)
        dof_node_embed = self._repeat_dof_node_embeddings(n, device).reshape(
            n * 6, self.dof_node_dim
        )
        return torch.cat([h_exp, dof_node_embed], dim=1)

    def _aggregate_dof_to_structural(self, h_struct_free, h_dof):
        h_dof_nodes = h_dof.view(-1, 6, h_dof.shape[-1])
        dof_summary = h_dof_nodes.mean(dim=1)
        return self.struct_from_dof_norm(
            self.struct_from_dof(torch.cat([h_struct_free, dof_summary], dim=-1))
        )

    def _apply_Gs_operator(
        self,
        h_nodes_full,
        h_edges_full,
        structural_edge_index_full,
        free_nodes,
        h_nodes_pre,
        h_dof_pre,
    ):
        """Composite G^(s): DOF->structural restriction followed by one structural MGN block."""
        h_nodes_local = self._aggregate_dof_to_structural(h_nodes_pre, h_dof_pre)
        h_nodes_gs_full = h_nodes_full.clone()
        h_nodes_gs_full[free_nodes] = h_nodes_local
        h_nodes_gs_full, h_edges_gs = self.structural_assim_layer(
            h_nodes_gs_full, structural_edge_index_full, h_edges_full
        )
        return h_nodes_gs_full, h_edges_gs, h_nodes_gs_full[free_nodes]

    def _build_global_fine_dof_graph(
        self, raw_diff_vectors, structural_edge_index, n_free_nodes, device
    ):
        intra_edge_index = self._build_node_dof_edge_index(
            raw_diff_vectors, structural_edge_index, n_free_nodes, device
        )
        pattern_indices = self.dof_connectivity.classify_edge_pattern(raw_diff_vectors)
        edge_masks = self.dof_connectivity.pattern_offdiag_mask_table.to(device)[pattern_indices]
        base_src = self.dof_connectivity.full_pattern[0].to(device)
        base_dst = self.dof_connectivity.full_pattern[1].to(device)

        src_nodes = structural_edge_index[0].unsqueeze(1)
        dst_nodes = structural_edge_index[1].unsqueeze(1)
        inter_mask = edge_masks.reshape(-1)

        inter_src_fwd = (src_nodes * 6 + base_src.unsqueeze(0)).reshape(-1)[inter_mask]
        inter_dst_fwd = (dst_nodes * 6 + base_dst.unsqueeze(0)).reshape(-1)[inter_mask]
        inter_src_bwd = (dst_nodes * 6 + base_dst.unsqueeze(0)).reshape(-1)[inter_mask]
        inter_dst_bwd = (src_nodes * 6 + base_src.unsqueeze(0)).reshape(-1)[inter_mask]

        intra_src, intra_dst = intra_edge_index
        intra_attr = self._embed_coupling_types(intra_src % 6, intra_dst % 6)

        inter_src_local = (
            base_src.unsqueeze(0).expand(pattern_indices.shape[0], -1).reshape(-1)[inter_mask]
        )
        inter_dst_local = (
            base_dst.unsqueeze(0).expand(pattern_indices.shape[0], -1).reshape(-1)[inter_mask]
        )
        inter_attr_fwd = self._embed_coupling_types(inter_src_local, inter_dst_local)
        inter_attr_bwd = self._embed_coupling_types(inter_dst_local, inter_src_local)

        fine_edge_index = torch.cat(
            [
                intra_edge_index,
                torch.stack([inter_src_fwd, inter_dst_fwd], dim=0),
                torch.stack([inter_src_bwd, inter_dst_bwd], dim=0),
            ],
            dim=1,
        )
        fine_edge_attr = torch.cat([intra_attr, inter_attr_fwd, inter_attr_bwd], dim=0)
        return fine_edge_index, fine_edge_attr

    def _apply_layer_stack(self, layers, h_nodes, h_edges, structural_edge_index):
        for layer in layers:
            h_nodes, h_edges = layer(h_nodes, structural_edge_index, h_edges)
        return h_nodes, h_edges

    def _finalize_edge_blocks(self, block_raw):
        return block_raw

    def _finalize_node_blocks(self, block_raw):
        block = block_raw
        block = (block + block.transpose(1, 2)) / 2.0
        block = torch.tril(block)
        d = torch.arange(6, device=block.device)
        block = block.clone()
        block[:, d, d] = torch.exp(block[:, d, d].clamp(min=-20.0, max=20.0))
        return block

    def build_lower_triangular_matrix_hierarchical(
        self, edge_blocks_tensor, i_indices, j_indices, node_blocks, n_free_nodes
    ):
        device = node_blocks.device
        dtype = node_blocks.dtype
        n_dof = n_free_nodes * 6

        lr_flat = torch.arange(6, device=device).unsqueeze(1).expand(6, 6).reshape(-1)
        lc_flat = torch.arange(6, device=device).unsqueeze(0).expand(6, 6).reshape(-1)

        N = node_blocks.shape[0]
        offsets = torch.arange(N, device=device) * 6
        global_r_nodes = (offsets.unsqueeze(1) + lr_flat.unsqueeze(0)).reshape(-1)
        global_c_nodes = (offsets.unsqueeze(1) + lc_flat.unsqueeze(0)).reshape(-1)
        node_vals = node_blocks.reshape(-1)

        rows_list = [global_r_nodes]
        cols_list = [global_c_nodes]
        vals_list = [node_vals]

        if edge_blocks_tensor.shape[0] > 0:
            keys = i_indices * n_free_nodes + j_indices
            perm = torch.argsort(keys, stable=True)
            sorted_keys = keys[perm]
            is_first = torch.ones(len(sorted_keys), dtype=torch.bool, device=device)
            is_first[1:] = sorted_keys[1:] != sorted_keys[:-1]
            keep_t = perm[is_first]

            unique_blocks = edge_blocks_tensor[keep_t]
            i_t = i_indices[keep_t]
            j_t = j_indices[keep_t]

            row_off = j_t * 6
            col_off = i_t * 6
            global_r_edges = (row_off.unsqueeze(1) + lr_flat.unsqueeze(0)).reshape(-1)
            global_c_edges = (col_off.unsqueeze(1) + lc_flat.unsqueeze(0)).reshape(-1)
            edge_vals = unique_blocks.reshape(-1)

            rows_list.append(global_r_edges)
            cols_list.append(global_c_edges)
            vals_list.append(edge_vals)

        all_rows = torch.cat(rows_list)
        all_cols = torch.cat(cols_list)
        all_vals = torch.cat(vals_list)

        is_lower = all_rows > all_cols
        all_vals = torch.where(is_lower, torch.clamp(all_vals, min=-1e7, max=1e7), all_vals)

        return torch.sparse_coo_tensor(
            torch.stack([all_rows, all_cols]),
            all_vals,
            (n_dof, n_dof),
            device=device,
            dtype=dtype,
        ).coalesce()

    def forward(self, graph):
        device = next(self.parameters()).device
        free_nodes = get_structural_free_nodes(graph, device)
        n_free_nodes = len(free_nodes)

        structural_features_full = get_structural_node_features(
            graph, free_nodes, device=device, feature_mode=FEATURE_MODE_STRUCTURAL_INPUT
        )
        structural_edge_features_full, structural_edge_index_full, S_u_per_graph, _raw_diff_full = (
            get_structural_edge_features(
                graph, free_nodes, device=device, feature_mode=FEATURE_MODE_STRUCTURAL_INPUT
            )
        )
        if structural_edge_features_full.shape[0] == 0:
            n_dof = n_free_nodes * 6
            return torch.sparse_coo_tensor(
                torch.zeros((2, 0), device=device, dtype=torch.long),
                torch.zeros((0,), device=device, dtype=structural_features_full.dtype),
                (n_dof, n_dof),
                device=device,
                dtype=structural_features_full.dtype,
            ).coalesce()

        if structural_edge_index_full.numel() > 0:
            full_node_count = int(structural_features_full.shape[0])
            edge_min = int(structural_edge_index_full.min().item())
            edge_max = int(structural_edge_index_full.max().item())
            if edge_min < 0 or edge_max >= full_node_count:
                raise ValueError(
                    "structural_edge_index_full out of bounds before structural MGN: "
                    f"min={edge_min}, max={edge_max}, full_node_count={full_node_count}"
                )

        if hasattr(graph, "batch") and graph.batch is not None:
            full_batch_idx = graph.batch.to(device)
        else:
            full_batch_idx = torch.zeros(graph.pos.shape[0], dtype=torch.long, device=device)

        h_nodes_full = self.node_encoder_norm(
            self.structural_node_encoder(structural_features_full)
        )
        h_edges_full = self.edge_encoder_norm(
            self.structural_edge_encoder(structural_edge_features_full)
        )
        h_nodes_full, h_edges_full = self._apply_layer_stack(
            self.structural_pre_layers, h_nodes_full, h_edges_full, structural_edge_index_full
        )

        free_idx_map = build_free_node_local_index(int(graph.pos.shape[0]), free_nodes, device)
        free_edge_view = filter_free_free_edges(graph.edge_index.to(device), free_idx_map)
        keep = free_edge_view["keep"]
        if keep.sum() == 0:
            n_dof = n_free_nodes * 6
            return torch.sparse_coo_tensor(
                torch.zeros((2, 0), device=device, dtype=torch.long),
                torch.zeros((0,), device=device, dtype=structural_features_full.dtype),
                (n_dof, n_dof),
                device=device,
                dtype=structural_features_full.dtype,
            ).coalesce()

        edge_idx = keep.nonzero(as_tuple=True)[0]
        structural_edge_index = torch.stack(
            [free_edge_view["src_fi"][edge_idx], free_edge_view["dst_fi"][edge_idx]],
            dim=0,
        )
        raw_diff = (
            graph.pos.to(device)[free_edge_view["src"][edge_idx]]
            - graph.pos.to(device)[free_edge_view["dst"][edge_idx]]
        )
        batch_idx = full_batch_idx[free_nodes]

        h_nodes_pre = h_nodes_full[free_nodes]

        node_dof_edge_index = self._build_node_dof_edge_index(
            raw_diff, structural_edge_index, n_free_nodes, device
        )
        node_dof_edge_attr = (
            self._embed_coupling_types(node_dof_edge_index[0] % 6, node_dof_edge_index[1] % 6)
            if node_dof_edge_index.shape[1] > 0
            else self.dof_edge_embedding.weight.new_zeros(
                (0, self.dof_edge_embedding.embedding_dim)
            )
        )
        fine_dof_edge_index, fine_dof_edge_attr = self._build_global_fine_dof_graph(
            raw_diff, structural_edge_index, n_free_nodes, device
        )
        h_dof_seed = self.dof_seed_lift_norm(
            self.dof_seed_lift(self._expand_single_to_dof(h_nodes_pre))
        )
        h_dof_pre = self.fine_dof_block(
            h_dof_seed,
            fine_dof_edge_index,
            fine_dof_edge_attr,
            use_message_passing=self.enable_dof_message_passing,
        )

        # G^(s)
        h_nodes_gs_full, h_edges_gs, h_nodes_gs = self._apply_Gs_operator(
            h_nodes_full,
            h_edges_full,
            structural_edge_index_full,
            free_nodes,
            h_nodes_pre,
            h_dof_pre,
        )

        # G^(d)
        h_dof = self.fine_lift_norm(self.fine_lift(self._expand_to_dof(h_nodes_pre, h_nodes_gs)))
        h_dof = self.fine_dof_block(
            h_dof,
            fine_dof_edge_index,
            fine_dof_edge_attr,
            use_message_passing=self.enable_dof_message_passing,
        )

        # DOF processing after G(s)->G(d)->G(s)->G(d)
        src_indices = structural_edge_index[0]
        dst_indices = structural_edge_index[1]
        dof_features_flat, dof_edge_index_flat, dof_edge_attr_flat, pattern_indices = (
            self._create_batch_dof_graph(h_dof, structural_edge_index, raw_diff, device)
        )
        edge_blocks_raw = self.edge_channel(
            dof_features_flat,
            dof_edge_index_flat,
            dof_edge_attr_flat,
            block_pattern_context=self.coupling_semantics.pattern_features(pattern_indices),
            use_message_passing=self.enable_dof_message_passing,
        )
        edge_blocks_tensor = self._finalize_edge_blocks(edge_blocks_raw)

        mask_swap = src_indices > dst_indices
        i_indices = torch.where(mask_swap, dst_indices, src_indices)
        j_indices = torch.where(mask_swap, src_indices, dst_indices)

        dof_node_features = self._repeat_dof_node_embeddings(n_free_nodes, device).reshape(
            n_free_nodes * 6, self.dof_node_dim
        )
        node_blocks_raw = self.node_channel(
            h_dof,
            dof_node_features,
            node_dof_edge_index,
            node_dof_edge_attr,
            node_pattern_context=self._build_node_pattern_context(
                pattern_indices, structural_edge_index, n_free_nodes, device
            ),
            use_message_passing=self.enable_dof_message_passing,
        )
        node_triangular_blocks = self._finalize_node_blocks(node_blocks_raw)

        # Scale single-decoder outputs back into physical units using
        # per-graph material scales.
        S_nodes, S_edges = get_block_scales(
            S_u_per_graph,
            batch_idx,
            src_indices,
            node_triangular_blocks.dtype,
            edge_blocks_tensor.dtype,
        )
        node_triangular_blocks = node_triangular_blocks * S_nodes
        edge_blocks_tensor = edge_blocks_tensor * S_edges

        L = self.build_lower_triangular_matrix_hierarchical(
            edge_blocks_tensor, i_indices, j_indices, node_triangular_blocks, n_free_nodes
        )
        return L


# Constructor used by earlier run manifests.
HierarchicalEdgeJacobiGNN = CSDGNN
