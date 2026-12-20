"""Message passing and scalar factor decoding for the D-GNN stiffness graph."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from config import SETTINGS
from Scr.computational_module.training_tools.flat_graph_processor import (
    MATRIX_EDGE_INPUT_DIM,
)

MODEL_HIDDEN_DIM = 128
MODEL_NUM_HEADS = 4
MODEL_NUM_ITERATIONS = 4
MODEL_USE_GLOBAL_EDGE_READOUT = False
MODEL_USE_GRADIENT_CHECKPOINTING = False
MODEL_OFFDIAG_OUTPUT_LIMIT = 0.25
MODEL_DOF_EMBED_DIM = 9
MODEL_EDGE_DECODER_LAST_STD = 1e-3
MODEL_EDGE_CHUNK_SIZE = SETTINGS["model_edge_chunk_size"]


class MatrixMessagePassingBlock(nn.Module):
    """Aggregate stiffness-edge messages with per-receiver multi-head attention."""

    def __init__(self, node_dim=128, edge_dim=128, hidden_dim=128, num_heads=MODEL_NUM_HEADS):
        super().__init__()
        if edge_dim % num_heads != 0:
            raise ValueError(f"edge_dim={edge_dim} must be divisible by num_heads={num_heads}")
        self.num_heads = int(num_heads)
        self.head_dim = edge_dim // self.num_heads
        self.edge_chunk_size = max(1, int(MODEL_EDGE_CHUNK_SIZE))

        self.edge_pre_norm = nn.LayerNorm(edge_dim)
        self.node_pre_norm_e = nn.LayerNorm(node_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, edge_dim),
        )
        self.agg_pre_norm = nn.LayerNorm(edge_dim)
        self.attn_linear = nn.Linear(edge_dim, self.num_heads, bias=False)
        self.node_pre_norm_n = nn.LayerNorm(node_dim)
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + edge_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, node_dim),
        )

    def forward(self, x, edge_index, edge_feature):
        if edge_feature.numel() == 0:
            return x, edge_feature

        # The first edge index identifies the receiving DOF.
        row, col = edge_index
        n_nodes = x.shape[0]
        n_edges = edge_feature.shape[0]

        node_norm = self.node_pre_norm_e(x)
        edge_count = self.edge_chunk_size

        if n_edges <= edge_count:
            edge_input = torch.cat(
                [
                    node_norm[row],
                    node_norm[col],
                    self.edge_pre_norm(edge_feature),
                ],
                dim=-1,
            )
            edge_feature = edge_feature + self.edge_mlp(edge_input)

            edge_for_aggregation = self.agg_pre_norm(edge_feature)
            scores = self.attn_linear(edge_for_aggregation)
            score_max = torch.full(
                (n_nodes, self.num_heads),
                torch.finfo(scores.dtype).min,
                device=x.device,
                dtype=scores.dtype,
            )
            expanded_row = row.unsqueeze(1).expand(-1, self.num_heads)
            score_max.scatter_reduce_(0, expanded_row, scores, reduce="amax", include_self=True)
            score_shifted = (scores - score_max[row]).exp()
            score_sum = torch.zeros_like(score_max)
            score_sum.scatter_add_(0, expanded_row, score_shifted)
            attention = score_shifted / (score_sum[row] + 1e-12)

            edge_by_head = edge_for_aggregation.view(n_edges, self.num_heads, self.head_dim)
            weighted_messages = (attention.unsqueeze(-1) * edge_by_head).reshape(
                n_edges, edge_feature.shape[1]
            )
            aggregate = torch.zeros(
                n_nodes,
                edge_feature.shape[1],
                device=x.device,
                dtype=edge_feature.dtype,
            )
            aggregate.scatter_add_(
                0,
                row.unsqueeze(1).expand(-1, edge_feature.shape[1]),
                weighted_messages,
            )
        else:
            # First update edge states in bounded edge panels.  Concatenating
            # the results is required for the next layer, but avoids the
            # much larger temporary [E, 2*node_dim+edge_dim] tensor.
            edge_feature_parts = []
            for start in range(0, n_edges, edge_count):
                end = min(start + edge_count, n_edges)
                edge_input = torch.cat(
                    [
                        node_norm[row[start:end]],
                        node_norm[col[start:end]],
                        self.edge_pre_norm(edge_feature[start:end]),
                    ],
                    dim=-1,
                )
                edge_feature_parts.append(edge_feature[start:end] + self.edge_mlp(edge_input))
            edge_feature = torch.cat(edge_feature_parts, dim=0)

            # Compute the same edge-wise attention normalization as the dense
            # path, but never retain score/attention tensors for all edges.
            score_max = torch.full(
                (n_nodes, self.num_heads),
                torch.finfo(edge_feature.dtype).min,
                device=x.device,
                dtype=edge_feature.dtype,
            )
            for start in range(0, n_edges, edge_count):
                end = min(start + edge_count, n_edges)
                edge_for_chunk = self.agg_pre_norm(edge_feature[start:end])
                scores_chunk = self.attn_linear(edge_for_chunk)
                rows_chunk = row[start:end]
                expanded_rows = rows_chunk.unsqueeze(1).expand(-1, self.num_heads)
                chunk_max = torch.full_like(score_max, torch.finfo(scores_chunk.dtype).min)
                chunk_max = chunk_max.scatter_reduce(
                    0, expanded_rows, scores_chunk, reduce="amax", include_self=True
                )
                score_max = torch.maximum(score_max, chunk_max)

            score_sum = torch.zeros_like(score_max)
            for start in range(0, n_edges, edge_count):
                end = min(start + edge_count, n_edges)
                edge_for_chunk = self.agg_pre_norm(edge_feature[start:end])
                scores_chunk = self.attn_linear(edge_for_chunk)
                rows_chunk = row[start:end]
                expanded_rows = rows_chunk.unsqueeze(1).expand(-1, self.num_heads)
                score_shifted = (scores_chunk - score_max[rows_chunk]).exp()
                chunk_sum = torch.zeros_like(score_sum)
                chunk_sum = chunk_sum.scatter_add(0, expanded_rows, score_shifted)
                score_sum = score_sum + chunk_sum

            aggregate = torch.zeros(
                n_nodes,
                edge_feature.shape[1],
                device=x.device,
                dtype=edge_feature.dtype,
            )
            for start in range(0, n_edges, edge_count):
                end = min(start + edge_count, n_edges)
                edge_for_chunk = self.agg_pre_norm(edge_feature[start:end])
                scores_chunk = self.attn_linear(edge_for_chunk)
                rows_chunk = row[start:end]
                attention_chunk = (scores_chunk - score_max[rows_chunk]).exp() / (
                    score_sum[rows_chunk] + 1e-12
                )
                edge_by_head = edge_for_chunk.view(end - start, self.num_heads, self.head_dim)
                weighted_messages = (attention_chunk.unsqueeze(-1) * edge_by_head).reshape(
                    end - start, edge_feature.shape[1]
                )
                aggregate = aggregate.scatter_add(
                    0,
                    rows_chunk.unsqueeze(1).expand(-1, edge_feature.shape[1]),
                    weighted_messages,
                )

        node_input = torch.cat(
            [
                self.node_pre_norm_n(x),
                aggregate,
            ],
            dim=-1,
        )
        x = x + self.node_mlp(node_input)
        return x, edge_feature


class ScalarEdgeDecoder(nn.Module):
    """Decode an edge embedding into one off-diagonal factor entry."""

    def __init__(self, in_dim: int, hidden_widths=(256, 560, 256, 128, 64, 32)):
        super().__init__()
        widths = [in_dim, *hidden_widths, 1]
        layers: list[nn.Module] = []
        for layer_idx, (width_in, width_out) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(width_in, width_out))
            if layer_idx < len(widths) - 2:
                # The last hidden layer has no LayerNorm in the checkpoint.
                layers.append(nn.GELU())
                if layer_idx < len(widths) - 3:
                    layers.append(nn.LayerNorm(width_out))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class FlatMatrixMeshGraphNet(nn.Module):
    """Encode a free-DOF matrix graph and decode its sparse lower factor."""

    def __init__(
        self,
        node_in_dim=3,
        edge_in_dim=MATRIX_EDGE_INPUT_DIM,
        hidden_dim=MODEL_HIDDEN_DIM,
        num_iterations=MODEL_NUM_ITERATIONS,
        use_global=MODEL_USE_GLOBAL_EDGE_READOUT,
        use_gradient_checkpointing=MODEL_USE_GRADIENT_CHECKPOINTING,
    ):
        super().__init__()
        self.use_global = use_global
        self.hidden_dim = hidden_dim
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.node_in_dim = int(node_in_dim)
        self.edge_in_dim = edge_in_dim
        self.edge_chunk_size = max(1, int(MODEL_EDGE_CHUNK_SIZE))
        self.dof_node_dim = MODEL_DOF_EMBED_DIM

        self.dof_node_embedding = nn.Embedding(6, self.dof_node_dim)
        self._init_dof_embeddings()

        self.node_encoder = nn.Sequential(
            nn.Linear(self.node_in_dim + self.dof_node_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(hidden_dim),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(hidden_dim),
        )

        self.mp_layers = nn.ModuleList(
            [
                MatrixMessagePassingBlock(
                    node_dim=hidden_dim,
                    edge_dim=hidden_dim,
                    hidden_dim=hidden_dim,
                    num_heads=MODEL_NUM_HEADS,
                )
                for _ in range(num_iterations)
            ]
        )
        edge_decoder_dim = hidden_dim * 2 if use_global else hidden_dim
        self.edge_decoder_L = ScalarEdgeDecoder(edge_decoder_dim)
        self._init_output_heads()

    def _init_dof_embeddings(self):
        with torch.no_grad():
            nn.init.normal_(self.dof_node_embedding.weight, mean=0.0, std=0.02)
            base_translation = torch.randn(self.dof_node_dim) * 0.05
            base_rotation = torch.randn(self.dof_node_dim) * 0.05
            small_noise = 0.01 * torch.randn(3, self.dof_node_dim)
            self.dof_node_embedding.weight[0:3] = base_translation.unsqueeze(0) + small_noise
            self.dof_node_embedding.weight[3:6] = base_rotation.unsqueeze(0) + small_noise

    def _init_output_heads(self):
        final_linear = None
        for module in reversed(self.edge_decoder_L.model):
            if isinstance(module, nn.Linear):
                final_linear = module
                break

        with torch.no_grad():
            if final_linear is not None:
                nn.init.normal_(final_linear.weight, mean=0.0, std=MODEL_EDGE_DECODER_LAST_STD)
                nn.init.zeros_(final_linear.bias)

    def _global_edge_context(self, edge_feature, edge_batch, num_graphs):
        """Broadcast the mean edge embedding of each graph to its edges."""
        if edge_feature.numel() == 0:
            return edge_feature.new_zeros((0, edge_feature.shape[1]))
        pooled = torch.zeros(
            num_graphs,
            edge_feature.shape[1],
            device=edge_feature.device,
            dtype=edge_feature.dtype,
        )
        pooled.index_add_(0, edge_batch, edge_feature)
        counts = (
            torch.bincount(edge_batch, minlength=num_graphs)
            .to(device=edge_feature.device, dtype=edge_feature.dtype)
            .clamp_min(1.0)
            .unsqueeze(1)
        )
        pooled = pooled / counts
        return pooled[edge_batch]

    def _postprocess_decoder_output(
        self,
        decoded_values: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Bound the predicted entries before averaging the two edge directions."""
        del edge_index
        return torch.tanh(decoded_values) * MODEL_OFFDIAG_OUTPUT_LIMIT

    def _apply_diagonal_output(
        self,
        decoded_values: torch.Tensor,
        edge_index: torch.Tensor,
        diagonal_values: torch.Tensor,
    ) -> torch.Tensor:
        """Insert the analytical square-root stiffness diagonal."""
        diag_mask = edge_index[0] == edge_index[1]
        if diag_mask.any():
            diag_base = torch.sqrt(
                diagonal_values[edge_index[0][diag_mask]].clamp_min(1e-12)
            ).unsqueeze(1)
            decoded_values[diag_mask] = diag_base
        return decoded_values

    @staticmethod
    def _normalize_node_positions_per_graph(
        node_attr: torch.Tensor, batch_idx: torch.Tensor, num_graphs: int
    ) -> torch.Tensor:
        if node_attr.numel() == 0:
            return node_attr
        pos = node_attr[:, :3]
        pos_norm = torch.zeros_like(pos)
        for gi in range(num_graphs):
            mask = batch_idx == gi
            if not mask.any():
                continue
            p = pos[mask]
            p_min = p.min(dim=0).values
            p_max = p.max(dim=0).values
            pos_norm[mask] = (p - p_min) / (p_max - p_min).clamp_min(1e-12)
        return pos_norm

    def forward(
        self,
        matrix_graph: Data,
        batch_idx=None,
        use_global=None,
    ):
        if use_global is None:
            use_global = self.use_global

        node_attr = matrix_graph.x
        edge_attr = matrix_graph.edge_attr
        edge_index = matrix_graph.edge_index
        matrix_value = getattr(matrix_graph, "matrix_value", None)

        if batch_idx is None:
            batch_idx = matrix_graph.batch
        num_graphs = int(batch_idx.max().item()) + 1 if batch_idx.numel() > 0 else 1

        model_dtype = next(self.parameters()).dtype
        node_attr = node_attr.to(dtype=model_dtype)
        if node_attr.shape[1] > self.node_in_dim:
            node_attr = node_attr[:, : self.node_in_dim]
        elif node_attr.shape[1] < self.node_in_dim:
            raise ValueError(
                f"Flat matrix graph node feature width {node_attr.shape[1]} is smaller than expected {self.node_in_dim}"
            )
        edge_attr = edge_attr.to(dtype=model_dtype)
        if isinstance(matrix_value, torch.Tensor):
            matrix_value = matrix_value.to(device=edge_attr.device, dtype=model_dtype)
            if matrix_value.dim() == 1:
                matrix_value = matrix_value.unsqueeze(1)
            matrix_value = matrix_value[:, :1]
        else:
            matrix_value = edge_attr[:, -1:].clone()
        if self.edge_in_dim == 1 and edge_attr.shape[1] > 1:
            edge_attr = edge_attr[:, -1:]
        elif edge_attr.shape[1] > self.edge_in_dim:
            edge_attr = edge_attr[:, : self.edge_in_dim]
        pos_norm = self._normalize_node_positions_per_graph(node_attr, batch_idx, num_graphs)
        dof_ids = getattr(matrix_graph, "dof_id", None)
        if dof_ids is None:
            dof_ids = torch.arange(
                node_attr.shape[0], device=node_attr.device, dtype=torch.long
            ).remainder(6)
        else:
            dof_ids = dof_ids.to(device=node_attr.device, dtype=torch.long).reshape(-1)
        raw_scalar = (
            node_attr[:, 3:4]
            if self.node_in_dim >= 4
            else node_attr.new_zeros((node_attr.shape[0], 0))
        )
        node_encoder_input = torch.cat(
            [pos_norm, raw_scalar, self.dof_node_embedding(dof_ids)],
            dim=-1,
        )
        node_encoder_feature = self.node_encoder(node_encoder_input)
        edge_encoder_feature = self.edge_encoder(edge_attr)

        # The graph converter supplies coalesced, bidirectional stiffness edges.
        edge_batch = batch_idx[edge_index[0]]
        diag_edge_mask = edge_index[0] == edge_index[1]
        diag_values = matrix_value[:, 0][diag_edge_mask].reshape(-1, 1)
        diag_rows = edge_index[0][diag_edge_mask]
        diag_values_a = torch.zeros(
            node_attr.shape[0],
            device=edge_attr.device,
            dtype=edge_attr.dtype,
        )
        if diag_rows.numel() > 0:
            diag_values_a.scatter_(0, diag_rows, diag_values.reshape(-1))

        x = node_encoder_feature
        edge_feature = edge_encoder_feature

        for mp_layer in self.mp_layers:
            if self.use_gradient_checkpointing and self.training:
                x, edge_feature = torch_checkpoint(
                    mp_layer,
                    x,
                    edge_index,
                    edge_feature,
                    use_reentrant=False,
                )
            else:
                x, edge_feature = mp_layer(x, edge_index, edge_feature)

        if use_global:
            global_edge_context = self._global_edge_context(edge_feature, edge_batch, num_graphs)
            decoder_input = torch.cat([edge_feature, global_edge_context], dim=-1)
        else:
            decoder_input = edge_feature

        if decoder_input.shape[0] <= self.edge_chunk_size:
            decoded_L = self.edge_decoder_L(decoder_input)
        else:
            decoded_parts = []
            for start in range(0, int(decoder_input.shape[0]), self.edge_chunk_size):
                end = min(start + self.edge_chunk_size, int(decoder_input.shape[0]))
                decoded_parts.append(self.edge_decoder_L(decoder_input[start:end]))
            decoded_L = torch.cat(decoded_parts, dim=0)
        decoded_L = self._postprocess_decoder_output(decoded_L, edge_index)

        mean_edge_index, decoded_L_mean = to_undirected(
            edge_index,
            decoded_L,
            reduce="mean",
        )
        decoded_L_mean = decoded_L_mean.view(-1, 1)
        upper_mask = mean_edge_index[0] < mean_edge_index[1]
        decoded_L_mean = decoded_L_mean.clone()
        decoded_L_mean[upper_mask] = 0.0
        decoded_L_mean = self._apply_diagonal_output(
            decoded_L_mean,
            mean_edge_index,
            diag_values_a,
        )
        return decoded_L_mean.squeeze(-1), mean_edge_index
