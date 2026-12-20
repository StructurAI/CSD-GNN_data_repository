import torch
import torch.nn as nn


def build_dof_node_feature_template(dtype=torch.float32):
    dof_ids = torch.eye(6, dtype=dtype)
    dof_types = torch.zeros(6, 3, dtype=dtype)
    dof_types[:, 0] = torch.arange(6, dtype=dtype) / 5.0
    dof_types[:3, 1] = 1.0
    dof_types[0::2, 2] = 1.0
    return torch.cat([dof_ids, dof_types], dim=1)


def build_dof_edge_feature_template(dtype=torch.float32):
    dof_coords = torch.arange(6, dtype=dtype) / 5.0
    src_dofs = dof_coords.view(6, 1).expand(6, 6)
    dst_dofs = dof_coords.view(1, 6).expand(6, 6)
    zeros = torch.zeros(6, 6, dtype=dtype)
    return torch.stack([src_dofs, dst_dofs, zeros], dim=-1)


class DOFLevelConnectivityNew:
    """Shared DOF subgraph classifier and structural-edge -> DOF-edge mapper."""

    def __init__(self, tol=1e-3):
        self.tol = tol
        self.patterns = {
            "pattern_a": torch.tensor([
                [0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5],
                [1, 5], [5, 1], [2, 4], [4, 2],
            ], dtype=torch.long).t(),
            "pattern_b": torch.tensor([
                [0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5],
                [0, 5], [5, 0], [2, 3], [3, 2],
            ], dtype=torch.long).t(),
            "pattern_c": torch.tensor([
                [0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5],
                [0, 4], [4, 0], [1, 3], [3, 1],
            ], dtype=torch.long).t(),
            "pattern_d": torch.tensor([
                [0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5],
                [1, 2], [2, 1], [0, 4], [4, 0], [0, 5], [5, 0],
                [1, 3], [3, 1], [2, 3], [3, 2], [4, 5], [5, 4],
            ], dtype=torch.long).t(),
            "pattern_e": torch.tensor([
                [0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5],
                [0, 2], [2, 0], [1, 3], [3, 1], [1, 5], [5, 1],
                [0, 4], [4, 0], [2, 4], [4, 2], [3, 5], [5, 3],
            ], dtype=torch.long).t(),
            "pattern_f": torch.tensor([
                [0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5],
                [0, 1], [1, 0], [2, 3], [3, 2], [2, 4], [4, 2],
                [0, 5], [5, 0], [1, 5], [5, 1], [3, 4], [4, 3],
            ], dtype=torch.long).t(),
            "pattern_g": torch.tensor([
                [0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5],
                [0, 1], [1, 0], [0, 2], [2, 0],
                [0, 4], [4, 0], [0, 5], [5, 0], [1, 2], [2, 1],
                [1, 3], [3, 1], [1, 5], [5, 1],
                [2, 3], [3, 2], [2, 4], [4, 2],
                [3, 4], [4, 3], [3, 5], [5, 3], [4, 5], [5, 4],
            ], dtype=torch.long).t(),
        }
        self.pattern_names = [
            "pattern_a", "pattern_b", "pattern_c",
            "pattern_d", "pattern_e", "pattern_f", "pattern_g",
        ]
        self.pattern_edge_counts = {
            "pattern_a": 10, "pattern_b": 10, "pattern_c": 10,
            "pattern_d": 18, "pattern_e": 18, "pattern_f": 18,
            "pattern_g": 30,
        }
        self.full_pattern = self.patterns["pattern_g"]
        self.max_edges = self.full_pattern.shape[1]
        self.pattern_mask_table = self._build_mask_table(include_diag=True)
        self.pattern_offdiag_mask_table = self._build_mask_table(include_diag=False)

    def _build_mask_table(self, include_diag=True):
        full_edge_ids = self.full_pattern[0] * 6 + self.full_pattern[1]
        mask_table = torch.zeros((len(self.pattern_names), self.max_edges), dtype=torch.bool)
        for i, name in enumerate(self.pattern_names):
            p_edges = self.patterns[name]
            p_ids = p_edges[0] * 6 + p_edges[1]
            for pid in p_ids:
                idx = (full_edge_ids == pid).nonzero(as_tuple=True)[0]
                if not include_diag:
                    src = self.full_pattern[0, idx]
                    dst = self.full_pattern[1, idx]
                    if src == dst:
                        continue
                mask_table[i, idx] = True
        return mask_table

    def classify_edge_pattern(self, diff_vector):
        edge_length = torch.norm(diff_vector, p=2, dim=1, keepdim=True).clamp_min(1e-12)
        abs_diff = torch.abs(diff_vector) / edge_length
        num_edges = diff_vector.shape[0]
        device = diff_vector.device
        pattern_masks = torch.zeros((num_edges, 7), dtype=torch.bool, device=device)
        pattern_masks[:, 0] = (abs_diff[:, 0] > self.tol) & (abs_diff[:, 1] <= self.tol) & (abs_diff[:, 2] <= self.tol)
        pattern_masks[:, 1] = (abs_diff[:, 0] <= self.tol) & (abs_diff[:, 1] > self.tol) & (abs_diff[:, 2] <= self.tol)
        pattern_masks[:, 2] = (abs_diff[:, 0] <= self.tol) & (abs_diff[:, 1] <= self.tol) & (abs_diff[:, 2] > self.tol)
        pattern_masks[:, 3] = (abs_diff[:, 0] <= self.tol) & (abs_diff[:, 1] > self.tol) & (abs_diff[:, 2] > self.tol)
        pattern_masks[:, 4] = (abs_diff[:, 0] > self.tol) & (abs_diff[:, 1] <= self.tol) & (abs_diff[:, 2] > self.tol)
        pattern_masks[:, 5] = (abs_diff[:, 0] > self.tol) & (abs_diff[:, 1] > self.tol) & (abs_diff[:, 2] <= self.tol)
        pattern_masks[:, 6] = (abs_diff[:, 0] > self.tol) & (abs_diff[:, 1] > self.tol) & (abs_diff[:, 2] > self.tol)
        return torch.argmax(pattern_masks.to(torch.int64), dim=1)

    def get_edge_index_for_pattern(self, pattern_idx):
        return self.patterns[self.pattern_names[pattern_idx]].clone()

    def get_pattern_edge_count(self, pattern_idx):
        return self.pattern_edge_counts[self.pattern_names[pattern_idx]]

    def get_batch_edge_indices(self, pattern_indices, device, include_diag=True):
        num_struct_edges = pattern_indices.shape[0]
        mask_table = (
            self.pattern_mask_table if include_diag else self.pattern_offdiag_mask_table
        ).to(device)
        edge_masks = mask_table[pattern_indices]
        base_src = self.full_pattern[0].to(device)
        base_dst = self.full_pattern[1].to(device)
        offsets = torch.arange(num_struct_edges, device=device).unsqueeze(1) * 6
        batch_src = base_src.unsqueeze(0) + offsets
        batch_dst = base_dst.unsqueeze(0) + offsets
        valid_mask = edge_masks.reshape(-1)
        final_src = batch_src.reshape(-1)[valid_mask]
        final_dst = batch_dst.reshape(-1)[valid_mask]
        return torch.stack([final_src, final_dst], dim=0)


class DOFLevelConnectivityBuffers(nn.Module):
    """Device-resident cached connectivity templates for fast graph-editing variants."""

    def __init__(self, connectivity: DOFLevelConnectivityNew):
        super().__init__()
        self.tol = connectivity.tol
        self.register_buffer("full_pattern", connectivity.full_pattern.clone(), persistent=False)
        self.register_buffer("full_pattern_src", connectivity.full_pattern[0].clone(), persistent=False)
        self.register_buffer("full_pattern_dst", connectivity.full_pattern[1].clone(), persistent=False)
        self.register_buffer("pattern_mask_table", connectivity.pattern_mask_table.clone(), persistent=False)
        self.register_buffer(
            "pattern_offdiag_mask_table",
            connectivity.pattern_offdiag_mask_table.clone(),
            persistent=False,
        )
        self.register_buffer(
            "pattern_lut",
            torch.tensor([0, 2, 1, 3, 0, 4, 5, 6], dtype=torch.long),
            persistent=False,
        )

    def classify_edge_pattern(self, diff_vector):
        edge_length = torch.norm(diff_vector, p=2, dim=1, keepdim=True).clamp_min(1e-12)
        axis_active = torch.abs(diff_vector) > (self.tol * edge_length)
        code = (
            axis_active[:, 0].to(torch.long) * 4
            + axis_active[:, 1].to(torch.long) * 2
            + axis_active[:, 2].to(torch.long)
        )
        return self.pattern_lut[code]

    def get_batch_edge_indices(self, pattern_indices, include_diag=True):
        num_struct_edges = pattern_indices.shape[0]
        mask_table = self.pattern_mask_table if include_diag else self.pattern_offdiag_mask_table
        edge_masks = mask_table[pattern_indices]
        offsets = torch.arange(num_struct_edges, device=pattern_indices.device).unsqueeze(1) * 6
        batch_src = self.full_pattern_src.unsqueeze(0) + offsets
        batch_dst = self.full_pattern_dst.unsqueeze(0) + offsets
        valid_mask = edge_masks.reshape(-1)
        final_src = batch_src.reshape(-1)[valid_mask]
        final_dst = batch_dst.reshape(-1)[valid_mask]
        return torch.stack([final_src, final_dst], dim=0)

