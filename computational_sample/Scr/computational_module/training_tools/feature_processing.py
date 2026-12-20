import torch

from ..free_only_propagation import (
    build_free_node_local_index,
    filter_free_free_edges,
    get_edge_graph_idx,
    get_free_node_batch_idx,
    get_num_free_graphs,
)


def z_score_normalize(tensor, dim=0, eps=1e-6):
    """Normalize along the specified dimension using mean/std."""
    mean = tensor.mean(dim=dim, keepdim=True)
    std = tensor.std(dim=dim, keepdim=True, unbiased=False)
    return (tensor - mean) / (std + eps), mean, std


def z_score_normalize_from_stats(tensor, mean, std, eps=1e-6):
    """Apply precomputed mean/std along the last dimension."""
    return (tensor - mean) / (std + eps)


def grouped_mean_std(tensor, group_idx, num_groups=None):
    """Vectorized per-group mean/std with unbiased=False."""
    if tensor.numel() == 0:
        feat_dim = tensor.shape[1] if tensor.dim() > 1 else 1
        if num_groups is None:
            num_groups = 0
        shape = (num_groups, feat_dim)
        zeros = torch.zeros(shape, device=tensor.device, dtype=tensor.dtype)
        return zeros, zeros

    if num_groups is None:
        num_groups = int(group_idx.max().item()) + 1 if group_idx.numel() > 0 else 0

    feat_dim = tensor.shape[1]
    expanded_idx = group_idx.unsqueeze(1).expand(-1, feat_dim)
    counts = torch.bincount(group_idx, minlength=num_groups).to(tensor.dtype).clamp_min(1.0).unsqueeze(1)

    sums = torch.zeros(num_groups, feat_dim, device=tensor.device, dtype=tensor.dtype)
    sums.scatter_add_(0, expanded_idx, tensor)
    means = sums / counts

    sumsq = torch.zeros_like(sums)
    sumsq.scatter_add_(0, expanded_idx, tensor * tensor)
    vars_ = torch.clamp(sumsq / counts - means * means, min=0.0)
    stds = torch.sqrt(vars_)
    return means, stds


def grouped_z_score_normalize(tensor, group_idx, num_groups=None, eps=1e-6):
    """Vectorized per-group, per-dimension Z-score normalization."""
    if tensor.numel() == 0:
        return tensor.clone()
    if num_groups is None:
        num_groups = int(group_idx.max().item()) + 1 if group_idx.numel() > 0 else 0

    means, stds = grouped_mean_std(tensor, group_idx, num_groups=num_groups)
    return (tensor - means[group_idx]) / (stds[group_idx] + eps)


def grouped_max_normalize(values, group_idx, num_groups=None, eps=1e-6):
    """Vectorized 1D normalization by the per-group maximum."""
    if values.numel() == 0:
        return values.clone()
    if num_groups is None:
        num_groups = int(group_idx.max().item()) + 1 if group_idx.numel() > 0 else 0

    group_max = torch.full((num_groups,), float("-inf"), device=values.device, dtype=values.dtype)
    group_max.scatter_reduce_(0, group_idx, values, reduce="amax", include_self=True)
    group_max = torch.where(torch.isfinite(group_max), group_max, torch.zeros_like(group_max))
    return values / (group_max[group_idx] + eps)


def grouped_min_max_normalize(tensor, group_idx, num_groups=None, eps=1e-6):
    """Vectorized per-group min-max normalization applied column-wise."""
    if tensor.numel() == 0:
        return tensor.clone()
    if num_groups is None:
        num_groups = int(group_idx.max().item()) + 1 if group_idx.numel() > 0 else 0

    feat_dim = tensor.shape[1]
    expanded_idx = group_idx.unsqueeze(1).expand(-1, feat_dim)

    group_min = torch.full((num_groups, feat_dim), float("inf"), device=tensor.device, dtype=tensor.dtype)
    group_min.scatter_reduce_(0, expanded_idx, tensor, reduce="amin", include_self=True)
    group_min = torch.where(torch.isfinite(group_min), group_min, torch.zeros_like(group_min))

    group_max = torch.full((num_groups, feat_dim), float("-inf"), device=tensor.device, dtype=tensor.dtype)
    group_max.scatter_reduce_(0, expanded_idx, tensor, reduce="amax", include_self=True)
    group_max = torch.where(torch.isfinite(group_max), group_max, torch.zeros_like(group_max))

    denom = (group_max - group_min).clamp_min(eps)
    return (tensor - group_min[group_idx]) / denom[group_idx]


def build_material_feature_channels(
    radius_raw,
    young_raw,
    shear_raw,
    edge_graph_idx,
    num_graphs,
    eps=1e-6,
):
    """Build per-edge material channels with absolute and normalized scale views.

    Returns:
        material_features: [E, 6] = log(r,E,G) + zscore_graph(log r,E,G)
        s_u_per_graph: [num_graphs] = 1e-5 * mean(E) inside each graph
    """
    log_radius = torch.log(radius_raw + 1e-8)
    log_young = torch.log(young_raw + 1e-8)
    log_shear = torch.log(shear_raw + 1e-8)
    mat_stack = torch.cat([log_radius, log_young, log_shear], dim=1)

    mat_abs = mat_stack
    mat_norm = grouped_z_score_normalize(mat_stack, edge_graph_idx, num_groups=num_graphs, eps=eps)

    young_mean_per_graph, _ = grouped_mean_std(young_raw, edge_graph_idx, num_groups=num_graphs)
    s_u_per_graph = 1e-5 * young_mean_per_graph.squeeze(1)

    return torch.cat([mat_abs, mat_norm], dim=1), s_u_per_graph


def build_material_absolute_feature_channels(
    radius_raw,
    young_raw,
    shear_raw,
    edge_graph_idx,
    num_graphs,
):
    """Build per-edge material channels using the requested mixed normalization.

    Returns:
        material_features: [E, 3] = minmax(r) + minmax(log E) + minmax(log G)
        s_u_per_graph: [num_graphs] = 1e-5 * mean(E) inside each graph
    """
    radius_norm = grouped_min_max_normalize(radius_raw, edge_graph_idx, num_groups=num_graphs)
    log_young = torch.log(young_raw + 1e-8)
    log_shear = torch.log(shear_raw + 1e-8)
    log_stack = torch.cat([log_young, log_shear], dim=1)
    log_stack_norm = grouped_min_max_normalize(log_stack, edge_graph_idx, num_groups=num_graphs)
    material_features = torch.cat([radius_norm, log_stack_norm], dim=1)

    young_mean_per_graph, _ = grouped_mean_std(young_raw, edge_graph_idx, num_groups=num_graphs)
    s_u_per_graph = 1e-5 * young_mean_per_graph.squeeze(1)
    return material_features, s_u_per_graph


def build_graphwise_structural_edge_features(graph, free_nodes, device=None, cpu_device=None):
    """Build structural edge features with per-graph normalization and scale recovery.

    Returns:
        edge_features: [E_free, 10] = geom(4) + mat_abs(3) + mat_zscore(3)
        edge_index: [2, E_free] local free-node indices
        s_u_per_graph: [num_graphs] = 1e-5 * mean(E) inside each graph
        diff_raw: [E_free, 3] raw coordinate differences
    """
    if device is None:
        if hasattr(graph.pos, "device"):
            device = graph.pos.device
        elif cpu_device is not None:
            device = cpu_device
        else:
            device = torch.device("cpu")

    free_nodes = (
        free_nodes.to(device)
        if torch.is_tensor(free_nodes)
        else torch.tensor(free_nodes, device=device)
    )
    free_idx_map = build_free_node_local_index(int(graph.pos.shape[0]), free_nodes, device)
    free_batch_idx = get_free_node_batch_idx(graph, free_nodes, device)
    num_graphs = get_num_free_graphs(free_batch_idx)
    free_edge_view = filter_free_free_edges(graph.edge_index, free_idx_map)
    src = free_edge_view["src"]
    dst = free_edge_view["dst"]
    src_fi = free_edge_view["src_fi"]
    dst_fi = free_edge_view["dst_fi"]
    keep = free_edge_view["keep"]

    if keep.sum() == 0:
        return (
            torch.zeros((0, 10), device=device, dtype=graph.pos.dtype),
            torch.zeros((2, 0), device=device).long(),
            torch.zeros((num_graphs,), device=device, dtype=graph.pos.dtype),
            torch.zeros((0, 3), device=device, dtype=graph.pos.dtype),
        )

    edge_idx = keep.nonzero(as_tuple=True)[0]
    src_kept = src[edge_idx]
    dst_kept = dst[edge_idx]

    pos = graph.pos.to(device)
    if pos.shape[1] < 3:
        padding = torch.zeros(pos.shape[0], 3 - pos.shape[1], device=device, dtype=pos.dtype)
        pos = torch.cat([pos, padding], dim=1)

    diff_raw = pos[src_kept] - pos[dst_kept]
    dist_raw = torch.norm(diff_raw, p=2, dim=1, keepdim=True)

    pos_free = pos[free_nodes]
    _, pos_std_per_graph = grouped_mean_std(pos_free, free_batch_idx, num_groups=num_graphs)
    length_scale_per_graph = (pos_std_per_graph + 1e-6).norm(dim=1).clamp(min=1e-6)

    edge_graph_idx = get_edge_graph_idx(src_fi[edge_idx], free_batch_idx)
    edge_length_scale = length_scale_per_graph[edge_graph_idx].unsqueeze(1)
    diff_norm = diff_raw / edge_length_scale
    dist_norm = dist_raw / edge_length_scale
    geom_features = torch.cat([diff_norm, dist_norm], dim=1)

    radius_raw = graph.radius[edge_idx].to(device=device, dtype=pos.dtype).unsqueeze(1)
    young_raw = graph.young_modulus[edge_idx].to(device=device, dtype=pos.dtype).unsqueeze(1)
    shear_raw = graph.shear_modulus[edge_idx].to(device=device, dtype=pos.dtype).unsqueeze(1)
    material_features, s_u_per_graph = build_material_feature_channels(
        radius_raw,
        young_raw,
        shear_raw,
        edge_graph_idx,
        num_graphs,
    )

    edge_features = torch.cat([geom_features, material_features], dim=1)
    edge_index = torch.stack([src_fi[edge_idx], dst_fi[edge_idx]], dim=0)
    return edge_features, edge_index, s_u_per_graph, diff_raw


def build_pinns_structural_node_features(graph, free_nodes, device=None, cpu_device=None):
    """Build full-graph structural features for PINNs-style structural encoding.

    Returns:
        node_features: [N_all, 4] = pos_zscore(3) + is_free(1)
    """
    if device is None:
        if hasattr(graph.pos, "device"):
            device = graph.pos.device
        elif cpu_device is not None:
            device = cpu_device
        else:
            device = torch.device("cpu")

    free_nodes = (
        free_nodes.to(device)
        if torch.is_tensor(free_nodes)
        else torch.tensor(free_nodes, device=device)
    )

    pos = graph.pos.to(device)
    if pos.shape[1] < 3:
        padding = torch.zeros(pos.shape[0], 3 - pos.shape[1], device=device, dtype=pos.dtype)
        pos = torch.cat([pos, padding], dim=1)

    if hasattr(graph, "batch") and graph.batch is not None:
        node_batch_idx = graph.batch.to(device)
    else:
        node_batch_idx = torch.zeros(pos.shape[0], dtype=torch.long, device=device)
    num_graphs = int(node_batch_idx.max().item()) + 1 if node_batch_idx.numel() > 0 else 0

    pos_norm = grouped_z_score_normalize(pos, node_batch_idx, num_groups=num_graphs, eps=1e-6)

    is_free = torch.zeros((pos.shape[0], 1), device=device, dtype=pos_norm.dtype)
    is_free[free_nodes] = 1.0
    return torch.cat([pos_norm, is_free], dim=1)


def build_pinns_structural_edge_features(graph, free_nodes, device=None, cpu_device=None):
    """Build full-graph structural edge features for PINNs-style structural encoding.

    Returns:
        edge_features: [E_all, 4] = geom(4)
        edge_index: [2, E_all] global node indices inside the batched graph
        s_u_per_graph: [num_graphs] = 1e-5 * mean(E) inside each graph
        diff_raw: [E_all, 3] raw coordinate differences
    """
    if device is None:
        if hasattr(graph.pos, "device"):
            device = graph.pos.device
        elif cpu_device is not None:
            device = cpu_device
        else:
            device = torch.device("cpu")

    pos = graph.pos.to(device)
    if pos.shape[1] < 3:
        padding = torch.zeros(pos.shape[0], 3 - pos.shape[1], device=device, dtype=pos.dtype)
        pos = torch.cat([pos, padding], dim=1)

    if hasattr(graph, "batch") and graph.batch is not None:
        node_batch_idx = graph.batch.to(device)
    else:
        node_batch_idx = torch.zeros(pos.shape[0], dtype=torch.long, device=device)
    num_graphs = int(node_batch_idx.max().item()) + 1 if node_batch_idx.numel() > 0 else 0

    edge_index = graph.edge_index.to(device=device, dtype=torch.long)
    if edge_index.numel() == 0:
        return (
            torch.zeros((0, 4), device=device, dtype=pos.dtype),
            torch.zeros((2, 0), device=device, dtype=torch.long),
            torch.zeros((num_graphs,), device=device, dtype=pos.dtype),
            torch.zeros((0, 3), device=device, dtype=pos.dtype),
        )

    src = edge_index[0]
    dst = edge_index[1]
    diff_raw = pos[src] - pos[dst]
    dist_raw = torch.norm(diff_raw, p=2, dim=1, keepdim=True)

    _, pos_std_per_graph = grouped_mean_std(pos, node_batch_idx, num_groups=num_graphs)
    length_scale_per_graph = (pos_std_per_graph + 1e-6).norm(dim=1).clamp(min=1e-6)
    edge_graph_idx = node_batch_idx[src]
    edge_length_scale = length_scale_per_graph[edge_graph_idx].unsqueeze(1)
    geom_features = torch.cat([diff_raw / edge_length_scale, dist_raw / edge_length_scale], dim=1)

    young_raw = graph.young_modulus.to(device=device, dtype=pos.dtype).unsqueeze(1)
    young_mean_per_graph, _ = grouped_mean_std(young_raw, edge_graph_idx, num_groups=num_graphs)
    s_u_per_graph = 1e-5 * young_mean_per_graph.squeeze(1)
    return geom_features, edge_index, s_u_per_graph, diff_raw


def build_pinns_material_structural_edge_features(graph, free_nodes, device=None, cpu_device=None):
    """Build full-graph structural edge features with geometry + material channels.

    Returns:
        edge_features: [E_all, 7] = geom(4) + [minmax(radius), minmax(log E), minmax(log G)]
        edge_index: [2, E_all] global node indices inside the batched graph
        s_u_per_graph: [num_graphs] = 1e-5 * mean(E) inside each graph
        diff_raw: [E_all, 3] raw coordinate differences
    """
    if device is None:
        if hasattr(graph.pos, "device"):
            device = graph.pos.device
        elif cpu_device is not None:
            device = cpu_device
        else:
            device = torch.device("cpu")

    pos = graph.pos.to(device)
    if pos.shape[1] < 3:
        padding = torch.zeros(pos.shape[0], 3 - pos.shape[1], device=device, dtype=pos.dtype)
        pos = torch.cat([pos, padding], dim=1)

    if hasattr(graph, "batch") and graph.batch is not None:
        node_batch_idx = graph.batch.to(device)
    else:
        node_batch_idx = torch.zeros(pos.shape[0], dtype=torch.long, device=device)
    num_graphs = int(node_batch_idx.max().item()) + 1 if node_batch_idx.numel() > 0 else 0

    edge_index = graph.edge_index.to(device=device, dtype=torch.long)
    if edge_index.numel() == 0:
        return (
            torch.zeros((0, 7), device=device, dtype=pos.dtype),
            torch.zeros((2, 0), device=device, dtype=torch.long),
            torch.zeros((num_graphs,), device=device, dtype=pos.dtype),
            torch.zeros((0, 3), device=device, dtype=pos.dtype),
        )

    src = edge_index[0]
    dst = edge_index[1]
    diff_raw = pos[src] - pos[dst]
    dist_raw = torch.norm(diff_raw, p=2, dim=1, keepdim=True)

    _, pos_std_per_graph = grouped_mean_std(pos, node_batch_idx, num_groups=num_graphs)
    length_scale_per_graph = (pos_std_per_graph + 1e-6).norm(dim=1).clamp(min=1e-6)
    edge_graph_idx = node_batch_idx[src]
    edge_length_scale = length_scale_per_graph[edge_graph_idx].unsqueeze(1)
    geom_features = torch.cat([diff_raw / edge_length_scale, dist_raw / edge_length_scale], dim=1)

    num_edges = edge_index.shape[1]

    def _edge_param(attr_name, default_value):
        value = getattr(graph, attr_name, None)
        if value is None:
            return torch.full((num_edges, 1), float(default_value), device=device, dtype=pos.dtype)
        return value.to(device=device, dtype=pos.dtype).reshape(-1, 1)

    radius_raw = _edge_param("radius", 0.1)
    young_raw = _edge_param("young_modulus", 210e6)
    shear_raw = _edge_param("shear_modulus", 80.77e6)
    material_features, s_u_per_graph = build_material_absolute_feature_channels(
        radius_raw,
        young_raw,
        shear_raw,
        edge_graph_idx,
        num_graphs,
    )

    edge_features = torch.cat([geom_features, material_features], dim=1)
    return edge_features, edge_index, s_u_per_graph, diff_raw


def get_block_scales(s_u_per_graph, batch_idx, src_indices, node_dtype, edge_dtype):
    """Expand per-graph output scales to node-block and edge-block tensors."""
    node_scale = s_u_per_graph[batch_idx].to(dtype=node_dtype).view(-1, 1, 1)
    edge_batch_idx = batch_idx[src_indices]
    edge_scale = s_u_per_graph[edge_batch_idx].to(dtype=edge_dtype).view(-1, 1, 1)
    return node_scale, edge_scale


def build_graphwise_structural_node_features(graph, free_nodes, device=None, cpu_device=None):
    """Build free-node structural features with per-graph normalization.

    Returns:
        node_features: [N_free, 4] = pos_zscore(3) + degree_maxnorm(1)
    """
    if device is None:
        if hasattr(graph.pos, "device"):
            device = graph.pos.device
        elif cpu_device is not None:
            device = cpu_device
        else:
            device = torch.device("cpu")

    free_nodes = (
        free_nodes.to(device)
        if torch.is_tensor(free_nodes)
        else torch.tensor(free_nodes, device=device)
    )
    pos = graph.pos[free_nodes].to(device)
    if pos.shape[1] < 3:
        padding = torch.zeros(pos.shape[0], 3 - pos.shape[1], device=device)
        pos = torch.cat([pos, padding], dim=1)

    free_batch_idx = get_free_node_batch_idx(graph, free_nodes, device)
    num_graphs = get_num_free_graphs(free_batch_idx)
    pos_norm = grouped_z_score_normalize(pos, free_batch_idx, num_groups=num_graphs, eps=1e-6)

    free_idx_map = build_free_node_local_index(int(graph.pos.shape[0]), free_nodes, device)
    free_edge_view = filter_free_free_edges(graph.edge_index, free_idx_map)
    keep = free_edge_view["keep"]
    if keep.sum() > 0:
        all_free_src = free_edge_view["src_fi"][keep]
        all_free_dst = free_edge_view["dst_fi"][keep]
        deg = torch.zeros(len(free_nodes), device=device, dtype=pos.dtype)
        deg.scatter_add_(0, all_free_src, torch.ones_like(all_free_src, dtype=pos.dtype))
        deg.scatter_add_(0, all_free_dst, torch.ones_like(all_free_dst, dtype=pos.dtype))
        deg_norm = grouped_max_normalize(deg, free_batch_idx, num_groups=num_graphs, eps=1e-6)
    else:
        deg_norm = torch.zeros(len(free_nodes), device=device, dtype=pos.dtype)

    return torch.cat([pos_norm, deg_norm.unsqueeze(1)], dim=1)


def get_structural_node_features(graph, free_nodes, device=None, cpu_device=None, feature_mode="free_only"):
    if feature_mode in ("pinns", "pinns_material"):
        return build_pinns_structural_node_features(
            graph, free_nodes, device=device, cpu_device=cpu_device
        )
    return build_graphwise_structural_node_features(
        graph, free_nodes, device=device, cpu_device=cpu_device
    )


def get_structural_edge_features(graph, free_nodes, device=None, cpu_device=None, feature_mode="free_only"):
    if feature_mode == "pinns_material":
        return build_pinns_material_structural_edge_features(
            graph, free_nodes, device=device, cpu_device=cpu_device
        )
    if feature_mode == "pinns":
        return build_pinns_structural_edge_features(
            graph, free_nodes, device=device, cpu_device=cpu_device
        )
    return build_graphwise_structural_edge_features(
        graph, free_nodes, device=device, cpu_device=cpu_device
    )
