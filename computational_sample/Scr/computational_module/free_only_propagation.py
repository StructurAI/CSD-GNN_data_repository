import torch


def get_structural_free_nodes(graph, device):
    """Return free nodes used by structural message passing.

    Fixed/support nodes are excluded instead of being encoded as a node label.
    """
    if hasattr(graph, "free_mask") and graph.free_mask is not None:
        return graph.free_mask.nonzero(as_tuple=True)[0].to(device=device, dtype=torch.long)
    if hasattr(graph, "free_nodes") and graph.free_nodes is not None:
        return torch.as_tensor(graph.free_nodes, dtype=torch.long, device=device).view(-1)
    raise AttributeError("Graph does not contain free_mask or free_nodes.")


def get_free_node_batch_idx(graph, free_nodes, device):
    """Return graph ids for free nodes, preserving single-graph behavior."""
    if hasattr(graph, "batch") and graph.batch is not None:
        return graph.batch.to(device)[free_nodes]
    return torch.zeros(len(free_nodes), dtype=torch.long, device=device)


def get_num_free_graphs(free_batch_idx):
    if free_batch_idx.numel() == 0:
        return 0
    return int(free_batch_idx.max().item()) + 1


def build_free_node_local_index(num_total_nodes, free_nodes, device):
    """Map global node ids to local indices in the free-node subgraph."""
    free_idx_map = torch.full((num_total_nodes,), -1, dtype=torch.long, device=device)
    free_idx_map[free_nodes] = torch.arange(len(free_nodes), device=device)
    return free_idx_map


def filter_free_free_edges(edge_index, free_idx_map):
    """Keep only free-free structural edges and return local node ids."""
    src = edge_index[0].to(free_idx_map.device)
    dst = edge_index[1].to(free_idx_map.device)
    src_fi = free_idx_map[src]
    dst_fi = free_idx_map[dst]
    keep = (src_fi >= 0) & (dst_fi >= 0)
    edge_idx = keep.nonzero(as_tuple=True)[0]
    return {
        "src": src,
        "dst": dst,
        "src_fi": src_fi,
        "dst_fi": dst_fi,
        "keep": keep,
        "edge_idx": edge_idx,
    }


def get_edge_graph_idx(src_local_idx, free_batch_idx):
    """Map filtered structural edges to their graph ids via local free-node ids."""
    return free_batch_idx[src_local_idx]
