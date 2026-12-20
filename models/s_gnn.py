"""Structural graph preconditioner with a masked block decoder."""

from __future__ import annotations

import torch
import torch.nn as nn

from config import SETTINGS
from Scr.computational_module.batch_calculators import normalize_structural_indices
from Scr.computational_module.free_only_propagation import (
    build_free_node_local_index,
    filter_free_free_edges,
    get_structural_free_nodes,
)
from Scr.computational_module.training_tools.dof_subgraph_connectivity import (
    DOFLevelConnectivityNew,
)
from Scr.computational_module.training_tools.feature_processing import (
    get_structural_edge_features,
    get_structural_node_features,
)

from .structural_layers import StructuralMessagePassingBlock

FEATURE_MODE_STRUCTURAL_INPUT = "pinns_material"
STRUCTURAL_NODE_INPUT_DIM = 4
STRUCTURAL_EDGE_INPUT_DIM = 7
MODEL_HIDDEN_DIM = 128
MODEL_NUM_STRUCTURAL_LAYERS = 1
MODEL_NUM_HEADS = 4
MODEL_DROPOUT = 0.03
MODEL_DOF_SLOT_DIM = 9
LOCAL_MLP_LAYERS = 6
BLOCK_DECODER_HIDDEN_DIM = 256
BLOCK_DECODER_HIDDEN_LAYERS = 3


def _normalize_structural_graph_indices_inplace(graph):
    return normalize_structural_indices(graph, require_edges=True)


def _make_decoder_mlp(
    input_dim: int, output_dim: int, hidden_dim: int, num_hidden_layers: int
) -> nn.Sequential:
    layers = [nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.ReLU(inplace=True)]
    for _ in range(max(0, int(num_hidden_layers) - 1)):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)]
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)


class FixedBlockSparsityMask:
    """Map structural edge directions to the allowed entries of each 6 x 6 block."""

    def __init__(self):
        self.templates = DOFLevelConnectivityNew()

    def edge_mask(self, raw_diff_vectors, dtype):
        device = raw_diff_vectors.device
        pattern_indices = self.templates.classify_edge_pattern(raw_diff_vectors)
        pattern_masks = self.templates.pattern_offdiag_mask_table.to(device)[pattern_indices]
        base_src = self.templates.full_pattern[0].to(device)
        base_dst = self.templates.full_pattern[1].to(device)
        mask = torch.zeros(
            raw_diff_vectors.shape[0],
            6,
            6,
            dtype=torch.bool,
            device=device,
        )
        edge_ids, pattern_ids = pattern_masks.nonzero(as_tuple=True)
        if edge_ids.numel() > 0:
            mask[edge_ids, base_src[pattern_ids], base_dst[pattern_ids]] = True
        return mask.to(dtype=dtype)

    def node_mask(self, raw_diff_vectors, structural_edge_index, n_free_nodes, dtype):
        device = raw_diff_vectors.device
        pattern_indices = self.templates.classify_edge_pattern(raw_diff_vectors)
        edge_masks = self.templates.pattern_offdiag_mask_table.to(device)[pattern_indices]
        pattern_union = torch.zeros(
            n_free_nodes,
            self.templates.max_edges,
            dtype=dtype,
            device=device,
        )
        src, dst = structural_edge_index
        edge_masks = edge_masks.to(dtype=dtype)
        pattern_union.index_add_(0, src, edge_masks)
        pattern_union.index_add_(0, dst, edge_masks)
        pattern_union = pattern_union > 0

        base_src = self.templates.full_pattern[0].to(device)
        base_dst = self.templates.full_pattern[1].to(device)
        mask = torch.zeros(n_free_nodes, 6, 6, dtype=torch.bool, device=device)
        d = torch.arange(6, device=device)
        mask[:, d, d] = True
        node_ids, pattern_ids = pattern_union.nonzero(as_tuple=True)
        if node_ids.numel() > 0:
            mask[node_ids, base_src[pattern_ids], base_dst[pattern_ids]] = True
        return torch.tril(mask | mask.transpose(1, 2)).to(dtype=dtype)


class IndependentDOFMLP(nn.Module):
    """Apply the same residual MLP independently to every free DOF."""

    def __init__(self, hidden_dim, num_layers=LOCAL_MLP_LAYERS):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        layers = []
        for layer_index in range(max(1, int(num_layers))):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            if layer_index < max(1, int(num_layers)) - 1:
                layers.append(nn.ReLU(inplace=True))
        self.mlp = nn.Sequential(*layers)
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, h_dof):
        return h_dof + self.output_norm(self.mlp(self.norm(h_dof)))


class DenseBlockMLPDecoder(nn.Module):
    """Predict diagonal and supported off-diagonal blocks with separate MLPs."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.pair_chunk_size = SETTINGS["structural_pair_chunk_size"]

        self.node_mlp = _make_decoder_mlp(
            hidden_dim,
            36,
            BLOCK_DECODER_HIDDEN_DIM,
            BLOCK_DECODER_HIDDEN_LAYERS,
        )
        self.edge_mlp = _make_decoder_mlp(
            hidden_dim * 2,
            36,
            BLOCK_DECODER_HIDDEN_DIM,
            BLOCK_DECODER_HIDDEN_LAYERS,
        )

    def _decode_edges(self, h_struct, rows, cols):
        pair_features = torch.cat([h_struct[rows], h_struct[cols]], dim=1)
        return self.edge_mlp(pair_features).view(-1, 6, 6)

    def forward(self, h_struct, graph_batch, support_pairs):
        """Decode node blocks and supported edge blocks without DOF graph MP.

        ``support_pairs`` contains local indices in the free structural-node
        graph.  Fixed nodes never appear here: they are removed by
        ``free_idx_map`` before this decoder is called.  The decoder therefore
        performs one batched lookup/MLP evaluation per supported structural
        edge chunk instead of searching through every possible node pair.
        """
        device = h_struct.device
        n_struct = h_struct.shape[0]
        if support_pairs.ndim != 2 or support_pairs.shape[0] != 2:
            raise ValueError(
                f"support_pairs must have shape [2, E_structural], got {tuple(support_pairs.shape)}"
            )
        support_pairs = support_pairs.to(device=device, dtype=torch.long)
        num_support_edges = support_pairs.shape[1]
        node_blocks = self.node_mlp(h_struct).view(-1, 6, 6)
        if num_support_edges == 0:
            return node_blocks, torch.zeros((0, 6, 6), device=device, dtype=h_struct.dtype)

        rows, cols = support_pairs[0], support_pairs[1]

        # These are local free-node indices.  Keeping this check here makes a
        # bad global-vs-free index conversion fail early instead of silently
        # decoding a block for the wrong node.
        if ((rows < 0) | (cols < 0) | (rows >= n_struct) | (cols >= n_struct)).any():
            raise RuntimeError(
                "support_pairs contains an index outside the free structural "
                f"node range [0, {n_struct})."
            )

        if graph_batch is None:
            graph_batch = torch.zeros(n_struct, dtype=torch.long, device=device)
        else:
            graph_batch = graph_batch.to(device=device, dtype=torch.long)
            if graph_batch.numel() != n_struct:
                raise RuntimeError(
                    "graph_batch must contain one graph id per free structural "
                    f"node: got {graph_batch.numel()} for {n_struct} nodes."
                )

        # A batched structural graph must not contain cross-sample support
        # edges.  This also confirms that the free-node local indexing is
        # consistent with the structural graph batching.
        if (graph_batch[rows] != graph_batch[cols]).any():
            raise RuntimeError(
                "support_pairs contains an edge connecting two different "
                "graphs after free-node indexing."
            )

        # Vectorized over the true support list.  Chunking is retained only as
        # a memory guard for unusually large structural edge sets.
        edge_chunks = []
        for start in range(0, num_support_edges, self.pair_chunk_size):
            stop = min(start + self.pair_chunk_size, num_support_edges)
            edge_chunks.append(self._decode_edges(h_struct, rows[start:stop], cols[start:stop]))
        edge_blocks = torch.cat(edge_chunks, dim=0)
        return node_blocks, edge_blocks


class SGNN(nn.Module):
    """Predict a sparse lower factor from structural edges and six DOFs per node."""

    def __init__(
        self,
        structural_node_dim=STRUCTURAL_NODE_INPUT_DIM,
        structural_edge_dim=STRUCTURAL_EDGE_INPUT_DIM,
        hidden_dim=MODEL_HIDDEN_DIM,
        num_structural_layers=MODEL_NUM_STRUCTURAL_LAYERS,
        num_heads=MODEL_NUM_HEADS,
        dropout=MODEL_DROPOUT,
    ):
        super().__init__()
        del dropout  # Construction signature remains aligned with T2.
        self.hidden_dim = hidden_dim
        self.dof_node_dim = MODEL_DOF_SLOT_DIM
        self.fixed_sparsity = FixedBlockSparsityMask()

        self.structural_node_encoder = nn.Sequential(
            nn.Linear(structural_node_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.node_encoder_norm = nn.LayerNorm(hidden_dim)
        self.structural_edge_encoder = nn.Sequential(
            nn.Linear(structural_edge_dim, hidden_dim),
            nn.ReLU(inplace=True),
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
        self.structural_assim_layer = StructuralMessagePassingBlock(
            node_dim=hidden_dim,
            edge_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
        )

        # DOF level: local slot identity plus shared independent MLP.
        self.dof_node_embedding = nn.Embedding(6, self.dof_node_dim)
        self.dof_seed_lift = nn.Sequential(
            nn.Linear(hidden_dim + self.dof_node_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.dof_seed_lift_norm = nn.LayerNorm(hidden_dim)
        self.dof_local_block = IndependentDOFMLP(hidden_dim)
        self.fine_lift = nn.Sequential(
            nn.Linear(hidden_dim * 2 + self.dof_node_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fine_lift_norm = nn.LayerNorm(hidden_dim)

        # Explicit DOF -> structural hierarchy readout.
        self.struct_from_dof = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.struct_from_dof_norm = nn.LayerNorm(hidden_dim)

        self.block_decoder = DenseBlockMLPDecoder(hidden_dim)

    def _repeat_dof_slot_embeddings(self, n_items, device):
        dof_ids = torch.arange(6, device=device, dtype=torch.long)
        return self.dof_node_embedding(dof_ids).unsqueeze(0).expand(n_items, -1, -1)

    def _expand_single_to_dof(self, h_nodes):
        n_nodes = h_nodes.shape[0]
        h_expanded = h_nodes.unsqueeze(1).expand(-1, 6, -1).reshape(n_nodes * 6, -1)
        slots = self._repeat_dof_slot_embeddings(n_nodes, h_nodes.device).reshape(
            n_nodes * 6, self.dof_node_dim
        )
        return torch.cat([h_expanded, slots], dim=1)

    def _expand_to_dof(self, h_stage1, h_stage2):
        if h_stage1.shape != h_stage2.shape:
            raise ValueError(
                f"Structural stages must have the same shape, got "
                f"{tuple(h_stage1.shape)} and {tuple(h_stage2.shape)}."
            )
        n_nodes = h_stage2.shape[0]
        h1 = h_stage1.unsqueeze(1).expand(-1, 6, -1).reshape(n_nodes * 6, -1)
        h2 = h_stage2.unsqueeze(1).expand(-1, 6, -1).reshape(n_nodes * 6, -1)
        slots = self._repeat_dof_slot_embeddings(n_nodes, h_stage2.device).reshape(
            n_nodes * 6, self.dof_node_dim
        )
        return torch.cat([h1, h2, slots], dim=1)

    def _aggregate_dof_to_structural(self, h_structural, h_dof):
        dof_summary = h_dof.view(-1, 6, self.hidden_dim).mean(dim=1)
        return self.struct_from_dof_norm(
            self.struct_from_dof(torch.cat([h_structural, dof_summary], dim=1))
        )

    @staticmethod
    def _empty_sparse_matrix(n_dof, dtype, device):
        return torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.long, device=device),
            torch.zeros((0,), dtype=dtype, device=device),
            (n_dof, n_dof),
            device=device,
            dtype=dtype,
        ).coalesce()

    @staticmethod
    def _canonical_support(structural_edge_index, raw_diff, n_struct):
        src, dst = structural_edge_index
        low = torch.minimum(src, dst)
        high = torch.maximum(src, dst)
        nonself = low != high
        if not nonself.any():
            return (
                torch.zeros((2, 0), dtype=torch.long, device=src.device),
                raw_diff[:0],
            )

        keys = high[nonself] * n_struct + low[nonself]
        order = torch.argsort(keys, stable=True)
        sorted_keys = keys[order]
        first = torch.ones(sorted_keys.shape[0], dtype=torch.bool, device=src.device)
        if sorted_keys.numel() > 1:
            first[1:] = sorted_keys[1:] != sorted_keys[:-1]
        keep = order[first]
        support_pairs = torch.stack([high[nonself][keep], low[nonself][keep]], dim=0)
        return support_pairs, raw_diff[nonself][keep]

    @staticmethod
    def _finalize_node_blocks(raw_blocks):
        symmetric = (raw_blocks + raw_blocks.transpose(1, 2)) / 2.0
        lower = torch.tril(symmetric)
        d = torch.arange(6, device=raw_blocks.device)
        lower = lower.clone()
        lower[:, d, d] = torch.exp(symmetric[:, d, d].clamp(min=-20.0, max=20.0))
        return lower

    @staticmethod
    def _assemble_sparse_lower(node_blocks, edge_blocks, support_pairs):
        n_struct = node_blocks.shape[0]
        n_dof = n_struct * 6
        device = node_blocks.device
        dtype = node_blocks.dtype
        local_rows = torch.arange(6, device=device).view(1, 6, 1).expand(1, 6, 6)
        local_cols = torch.arange(6, device=device).view(1, 1, 6).expand(1, 6, 6)

        node_offsets = torch.arange(n_struct, device=device).view(-1, 1, 1) * 6
        rows = [(node_offsets + local_rows).reshape(-1)]
        cols = [(node_offsets + local_cols).reshape(-1)]
        vals = [node_blocks.reshape(-1)]

        if support_pairs.shape[1] > 0:
            row_offsets = support_pairs[0].view(-1, 1, 1) * 6
            col_offsets = support_pairs[1].view(-1, 1, 1) * 6
            rows.append((row_offsets + local_rows).reshape(-1))
            cols.append((col_offsets + local_cols).reshape(-1))
            vals.append(edge_blocks.reshape(-1))

        rows = torch.cat(rows)
        cols = torch.cat(cols)
        vals = torch.cat(vals)
        lower = rows >= cols
        vals = torch.where(lower, torch.clamp(vals, min=-1e7, max=1e7), vals)
        return torch.sparse_coo_tensor(
            torch.stack([rows, cols]),
            vals,
            (n_dof, n_dof),
            device=device,
            dtype=dtype,
        ).coalesce()

    def forward(self, graph):
        device = next(self.parameters()).device
        free_nodes = get_structural_free_nodes(graph, device)
        n_free_nodes = int(free_nodes.numel())
        n_dof = n_free_nodes * 6

        structural_features_full = get_structural_node_features(
            graph, free_nodes, device=device, feature_mode=FEATURE_MODE_STRUCTURAL_INPUT
        )
        structural_edge_features_full, structural_edge_index_full, S_u_per_graph, _ = (
            get_structural_edge_features(
                graph, free_nodes, device=device, feature_mode=FEATURE_MODE_STRUCTURAL_INPUT
            )
        )
        if structural_edge_features_full.shape[0] == 0:
            return self._empty_sparse_matrix(n_dof, structural_features_full.dtype, device)

        h_nodes_full = self.node_encoder_norm(
            self.structural_node_encoder(structural_features_full)
        )
        h_edges_full = self.edge_encoder_norm(
            self.structural_edge_encoder(structural_edge_features_full)
        )
        for layer in self.structural_layers:
            h_nodes_full, h_edges_full = layer(
                h_nodes_full, structural_edge_index_full, h_edges_full
            )

        # ``free_idx_map`` is the single source of truth for fixity handling:
        # free global node id -> local free-node id, fixed global node id -> -1.
        # Consequently, ``filter_free_free_edges`` removes both fixed-free and
        # fixed-fixed edges from the block-output support before decoding.
        free_idx_map = build_free_node_local_index(int(graph.pos.shape[0]), free_nodes, device)
        free_edge_view = filter_free_free_edges(graph.edge_index.to(device), free_idx_map)
        keep = free_edge_view["keep"]
        if not keep.any():
            return self._empty_sparse_matrix(n_dof, structural_features_full.dtype, device)

        edge_idx = keep.nonzero(as_tuple=True)[0]
        if (free_edge_view["src_fi"][edge_idx] < 0).any() or (
            free_edge_view["dst_fi"][edge_idx] < 0
        ).any():
            raise RuntimeError(
                "Free-edge indexing retained an edge incident to a fixed structural node."
            )
        structural_edge_index = torch.stack(
            [free_edge_view["src_fi"][edge_idx], free_edge_view["dst_fi"][edge_idx]],
            dim=0,
        )
        raw_diff = (
            graph.pos.to(device)[free_edge_view["src"][edge_idx]]
            - graph.pos.to(device)[free_edge_view["dst"][edge_idx]]
        )
        h_nodes_pre = h_nodes_full[free_nodes]

        h_dof_pre = self.dof_seed_lift_norm(
            self.dof_seed_lift(self._expand_single_to_dof(h_nodes_pre))
        )
        h_dof_pre = self.dof_local_block(h_dof_pre)
        h_nodes_gs_full = h_nodes_full.clone()
        h_nodes_gs_full[free_nodes] = self._aggregate_dof_to_structural(h_nodes_pre, h_dof_pre)
        h_nodes_gs_full, _ = self.structural_assim_layer(
            h_nodes_gs_full, structural_edge_index_full, h_edges_full
        )
        h_nodes_gs = h_nodes_gs_full[free_nodes]

        h_dof = self.fine_lift_norm(self.fine_lift(self._expand_to_dof(h_nodes_pre, h_nodes_gs)))
        h_dof = self.dof_local_block(h_dof)
        h_struct_final = self._aggregate_dof_to_structural(h_nodes_gs, h_dof)

        batch_idx = (
            graph.batch.to(device)[free_nodes]
            if hasattr(graph, "batch") and graph.batch is not None
            else torch.zeros(n_free_nodes, dtype=torch.long, device=device)
        )
        support_pairs, support_diff = self._canonical_support(
            structural_edge_index, raw_diff, n_free_nodes
        )
        node_raw, edge_raw = self.block_decoder(h_struct_final, batch_idx, support_pairs)

        # The fixed physical mask is applied after dense candidate decoding.
        node_blocks = self._finalize_node_blocks(node_raw)
        node_blocks = node_blocks * self.fixed_sparsity.node_mask(
            raw_diff, structural_edge_index, n_free_nodes, node_blocks.dtype
        )
        edge_blocks = edge_raw
        if support_pairs.shape[1] > 0:
            edge_blocks = edge_blocks * self.fixed_sparsity.edge_mask(
                support_diff, edge_blocks.dtype
            )

        node_scales = S_u_per_graph[batch_idx].to(dtype=node_blocks.dtype).view(-1, 1, 1)
        if support_pairs.shape[1] > 0:
            edge_batch_idx = batch_idx[support_pairs[1]]
            edge_scales = S_u_per_graph[edge_batch_idx].to(dtype=edge_blocks.dtype).view(-1, 1, 1)
        else:
            edge_scales = edge_blocks.new_zeros((0, 1, 1))
        node_blocks = node_blocks * node_scales
        edge_blocks = edge_blocks * edge_scales

        return self._assemble_sparse_lower(node_blocks, edge_blocks, support_pairs)


# Constructor used by earlier run manifests.
StructuralGraphBaselineGNN = SGNN
