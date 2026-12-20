"""Structural message passing shared by CSD-GNN and S-GNN."""

import torch
from torch import nn


class StructuralMessagePassingBlock(nn.Module):
    """MeshGraphNet-style message-passing block with attention-weighted aggregation."""

    def __init__(self, node_dim, edge_dim, hidden_dim, num_heads=1):
        super().__init__()
        if num_heads < 1 or edge_dim % num_heads:
            raise ValueError("edge_dim must be divisible by a positive num_heads")
        self.num_heads = num_heads
        self.head_dim = edge_dim // num_heads

        self.edge_pre_norm = nn.LayerNorm(edge_dim)
        self.node_pre_norm_e = nn.LayerNorm(node_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, edge_dim),
        )

        self.agg_pre_norm = nn.LayerNorm(edge_dim)
        self.attn_linear = nn.Linear(edge_dim, num_heads, bias=False)

        self.node_pre_norm_n = nn.LayerNorm(node_dim)
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + edge_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, node_dim),
        )

    def forward(self, x, edge_index, edge_attr):
        row, col = edge_index
        num_nodes, num_edges = x.size(0), edge_attr.size(0)
        edge_dim = edge_attr.size(1)

        normalized_edges = self.edge_pre_norm(edge_attr)
        normalized_nodes = self.node_pre_norm_e(x)
        edge_input = torch.cat(
            [normalized_nodes[row], normalized_nodes[col], normalized_edges], dim=1
        )
        edge_attr = edge_attr + self.edge_mlp(edge_input)

        messages = self.agg_pre_norm(edge_attr)
        score = self.attn_linear(messages)

        score_max = score.new_full((num_nodes, self.num_heads), -1e9)
        score_max.scatter_reduce_(
            0, row.unsqueeze(1).expand(-1, self.num_heads), score, reduce="amax", include_self=True
        )
        score_shifted = (score - score_max[row]).exp()
        score_sum = torch.zeros_like(score_max)
        score_sum.scatter_add_(0, row.unsqueeze(1).expand(-1, self.num_heads), score_shifted)
        attn = score_shifted / (score_sum[row] + 1e-12)

        messages_by_head = messages.view(num_edges, self.num_heads, self.head_dim)
        attention_by_head = attn.unsqueeze(-1)
        weighted = (attention_by_head * messages_by_head).view(num_edges, edge_dim)

        aggregate = messages.new_zeros((num_nodes, edge_dim))
        aggregate.scatter_add_(0, row.unsqueeze(1).expand(-1, edge_dim), weighted)

        normalized_nodes = self.node_pre_norm_n(x)
        node_input = torch.cat([normalized_nodes, aggregate], dim=1)
        x = x + self.node_mlp(node_input)

        return x, edge_attr
