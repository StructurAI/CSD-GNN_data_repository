"""Convert structural samples to scaled free-DOF matrix graphs for D-GNN inference."""

import math
from typing import Any, Dict, Optional, Tuple

import torch
from torch_geometric.data import Batch, Data

from config import SETTINGS
from ..batch_calculators import (
    assemble_batched_stiffness_free_coo,
    make_batchable,
    normalize_structural_indices,
)
from ..free_only_propagation import get_structural_free_nodes

MATRIX_NODE_INPUT_DIM = 3
MATRIX_EDGE_INPUT_DIM = 1
MATRIX_STIFFNESS_IDX = 0
FLAT_GRAPH_FEATURE_VERSION = 2
FLAT_GRAPH_MARKER_ATTR = "is_flat_matrix_graph"
DIRICHLET_FLAT_GRAPH_MARKER_ATTR = "is_dirichlet_flat_matrix_graph"
FLAT_GRAPH_SCALED_ATTR = "flat_graph_scaled"
FLAT_GRAPH_MATRIX_VALUE_ATTR = "matrix_value"
DIRICHLET_FLAT_GRAPH_FEATURE_VERSION = 1


def _resolve_stiffness_column(edge_attr: torch.Tensor, graph: Any = None) -> int:
    """Return a valid stiffness column across old flat-graph schemas.

    Older environments used ``MATRIX_STIFFNESS_IDX=1`` for a
    ``[length, stiffness]`` edge feature, while newer flat shards may contain
    only the stiffness column at index 0.  Falling back to the last available
    column keeps old and new shards interoperable and avoids an out-of-bounds
    indexing failure during batch assembly.
    """
    if edge_attr.ndim != 2 or edge_attr.shape[1] == 0:
        raise ValueError("Flat graph edge_attr must have at least one feature column")
    candidates = []
    graph_index = getattr(graph, "matrix_stiffness_index", None)
    if isinstance(graph_index, torch.Tensor) and graph_index.numel() > 0:
        candidates.append(int(graph_index.reshape(-1)[0].item()))
    candidates.append(int(MATRIX_STIFFNESS_IDX))
    for candidate in candidates:
        if 0 <= candidate < int(edge_attr.shape[1]):
            return candidate
    return int(edge_attr.shape[1]) - 1


def extract_sample_fields(sample):
    graph = sample[0] if len(sample) > 0 else None
    b_full = sample[1] if len(sample) > 1 and torch.is_tensor(sample[1]) else None
    x_label = sample[2] if len(sample) > 2 and torch.is_tensor(sample[2]) else None
    l_true = sample[3] if len(sample) > 3 and torch.is_tensor(sample[3]) else None

    metadata = {}
    if len(sample) > 4 and isinstance(sample[4], dict):
        metadata = sample[4]
    elif len(sample) > 2 and isinstance(sample[2], dict):
        metadata = sample[2]

    return graph, b_full, x_label, l_true, metadata


def is_flat_matrix_graph_data(graph: Any) -> bool:
    if graph is None:
        return False
    marker = getattr(graph, FLAT_GRAPH_MARKER_ATTR, None)
    if isinstance(marker, torch.Tensor):
        return marker.numel() > 0 and bool(marker.reshape(-1)[0].item())
    if isinstance(marker, bool):
        return marker
    x = getattr(graph, "x", None)
    edge_attr = getattr(graph, "edge_attr", None)
    return (
        isinstance(x, torch.Tensor)
        and isinstance(edge_attr, torch.Tensor)
        and x.dim() == 2
        and x.shape[1] in (MATRIX_NODE_INPUT_DIM, 4, 5)
        and edge_attr.dim() == 2
        and edge_attr.shape[1] in (MATRIX_EDGE_INPUT_DIM, 2)
        and hasattr(graph, "rhs")
        and hasattr(graph, "diag")
    )


def is_dirichlet_flat_matrix_graph_data(graph: Any) -> bool:
    """Return whether a flat graph retains fixed and free DOF nodes.

    F1 graphs are still matrix graphs, but unlike the original F0 graph they
    contain all structural DOFs and carry ``[fixed, free]`` boolean channels
    in ``graph.x[:, 3:5]``.
    """
    if graph is None:
        return False
    marker = getattr(graph, DIRICHLET_FLAT_GRAPH_MARKER_ATTR, None)
    if isinstance(marker, torch.Tensor):
        return marker.numel() > 0 and bool(marker.reshape(-1)[0].item())
    if isinstance(marker, bool):
        return marker
    return False


def _infer_dof_ids(graph: Data) -> torch.Tensor:
    dof_id = getattr(graph, "dof_id", None)
    if isinstance(dof_id, torch.Tensor) and dof_id.numel() == int(graph.x.shape[0]):
        return dof_id.reshape(-1).long()

    free_dofs = getattr(graph, "free_dofs", None)
    if isinstance(free_dofs, torch.Tensor) and free_dofs.numel() == int(
        graph.x.shape[0]
    ):
        return free_dofs.reshape(-1).long().remainder(6)

    return torch.arange(int(graph.x.shape[0]), dtype=torch.long).remainder(6)


def upgrade_flat_matrix_graph_features_inplace(graph: Data) -> Data:
    if not isinstance(getattr(graph, "x", None), torch.Tensor) or not isinstance(
        getattr(graph, "edge_attr", None), torch.Tensor
    ):
        return graph

    feature_dtype = (
        graph.x.dtype if graph.x.is_floating_point() else graph.edge_attr.dtype
    )
    x = graph.x.to(feature_dtype)
    edge_attr = graph.edge_attr.to(feature_dtype)

    if x.dim() != 2:
        raise ValueError(f"Flat graph x must be rank-2, got {tuple(x.shape)}")
    if edge_attr.dim() != 2:
        raise ValueError(
            f"Flat graph edge_attr must be rank-2, got {tuple(edge_attr.shape)}"
        )

    dirichlet_graph = is_dirichlet_flat_matrix_graph_data(graph)
    if x.shape[1] == 5 and dirichlet_graph:
        x = x[:, :5].contiguous()
    elif x.shape[1] == 5:
        x = x[:, :3].contiguous()
    elif x.shape[1] == 4:
        x = x[:, :3].contiguous()
    elif x.shape[1] != MATRIX_NODE_INPUT_DIM:
        raise ValueError(f"Unsupported flat graph node feature width: {x.shape[1]}")

    if edge_attr.shape[1] == 2:
        edge_attr = edge_attr[:, 1:2].contiguous()
    elif edge_attr.shape[1] != MATRIX_EDGE_INPUT_DIM:
        raise ValueError(
            f"Unsupported flat graph edge feature width: {edge_attr.shape[1]}"
        )

    graph.x = x
    graph.edge_attr = edge_attr
    matrix_value = getattr(graph, FLAT_GRAPH_MATRIX_VALUE_ATTR, None)
    if not isinstance(matrix_value, torch.Tensor):
        matrix_value = edge_attr.clone()
    else:
        matrix_value = matrix_value.to(feature_dtype)
        if matrix_value.dim() == 1:
            matrix_value = matrix_value.unsqueeze(1)
        if matrix_value.shape[1] != 1:
            matrix_value = matrix_value[:, :1].contiguous()
    setattr(graph, FLAT_GRAPH_MATRIX_VALUE_ATTR, matrix_value.contiguous())
    graph.dof_id = _infer_dof_ids(graph)
    graph.matrix_stiffness_index = torch.tensor(
        [MATRIX_STIFFNESS_IDX], dtype=torch.long
    )
    graph.flat_graph_feature_version = torch.tensor(
        [FLAT_GRAPH_FEATURE_VERSION], dtype=torch.long
    )
    if dirichlet_graph:
        graph.dirichlet_flat_graph_feature_version = torch.tensor(
            [DIRICHLET_FLAT_GRAPH_FEATURE_VERSION], dtype=torch.long
        )
    return graph


def normalize_structural_graph_indices_inplace(graph):
    if is_flat_matrix_graph_data(graph):
        return graph
    normalize_structural_indices(graph)
    if graph.pos.shape[0] > 0:
        graph._flat_indices_normalized = True
    return graph


def _coalesced_diag(A_c: torch.Tensor) -> torch.Tensor:
    row, col = A_c.indices()
    diag_mask = row == col
    diag = torch.zeros(A_c.shape[0], device=A_c.device, dtype=A_c.dtype)
    diag.scatter_add_(0, row[diag_mask], A_c.values()[diag_mask])
    return diag


def _scale_sparse_factor_values(
    l_true: Optional[torch.Tensor], l_scale: float
) -> Optional[torch.Tensor]:
    if l_true is None or not torch.is_tensor(l_true):
        return l_true
    if not getattr(l_true, "is_sparse", False):
        return l_true / float(l_scale)
    l_true = l_true.coalesce()
    return torch.sparse_coo_tensor(
        l_true.indices(),
        l_true.values() / float(l_scale),
        l_true.shape,
        dtype=l_true.dtype,
        device=l_true.device,
    ).coalesce()


def _signed_log1p_feature(values: torch.Tensor) -> torch.Tensor:
    return torch.sign(values) * torch.log1p(values.abs())


def apply_flat_graph_sample_scaling(
    graph: Data,
    l_true: Optional[torch.Tensor],
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[Data, Optional[torch.Tensor], Dict[str, Any]]:
    meta = dict(metadata or {})
    graph = upgrade_flat_matrix_graph_features_inplace(graph)
    feature_dtype = graph.x.dtype
    x_scale = float(SETTINGS["d_gnn_displacement_scale"])
    if not math.isfinite(x_scale) or x_scale <= 0:
        raise ValueError("d_gnn_displacement_scale must be finite and positive")

    # Previously converted graphs carry their original physical-unit scales.
    was_scaled = bool(meta.get("flat_graph_scaled") or getattr(graph, FLAT_GRAPH_SCALED_ATTR, False))
    if was_scaled:
        def previous_scale(name):
            value = getattr(graph, name, meta.get(name))
            if value is None or not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"Scaled matrix graph requires a positive finite {name}")
            return float(value)

        rhs_scale = previous_scale("scale_rhs")
        old_x = previous_scale("scale_x")
        old_a = previous_scale("scale_A")
        old_l = previous_scale("scale_L")
        if old_x == float(torch.tensor(x_scale, dtype=feature_dtype)):
            return graph, l_true, meta
    else:
        rhs = graph.rhs.reshape(-1)
        rhs_scale = max(float(rhs.abs().max()) if rhs.numel() else 1.0, 1e-8)
        old_x = old_a = old_l = 1.0

    a_scale = max(rhs_scale / x_scale, 1e-8)
    l_scale = math.sqrt(a_scale)
    rhs_divisor = 1.0 if was_scaled else rhs_scale
    stiffness_divisor = a_scale / old_a
    factor_divisor = l_scale / old_l

    graph.x = graph.x.to(feature_dtype)
    graph.edge_attr = graph.edge_attr.to(feature_dtype)
    matrix_value = getattr(graph, FLAT_GRAPH_MATRIX_VALUE_ATTR, None)
    if not isinstance(matrix_value, torch.Tensor):
        stiffness_col = _resolve_stiffness_column(graph.edge_attr, graph)
        matrix_value = graph.edge_attr[:, stiffness_col : stiffness_col + 1].clone()
    else:
        matrix_value = matrix_value.to(feature_dtype)
        if matrix_value.dim() == 1:
            matrix_value = matrix_value.unsqueeze(1)
    matrix_value = matrix_value / stiffness_divisor
    setattr(graph, FLAT_GRAPH_MATRIX_VALUE_ATTR, matrix_value)
    stiffness_col = _resolve_stiffness_column(graph.edge_attr, graph)
    graph.edge_attr[:, stiffness_col : stiffness_col + 1] = _signed_log1p_feature(
        matrix_value
    )
    graph.rhs = graph.rhs.to(feature_dtype) / rhs_divisor
    if hasattr(graph, "r") and isinstance(graph.r, torch.Tensor):
        graph.r = graph.r.to(feature_dtype) / rhs_divisor
    if hasattr(graph, "y") and isinstance(graph.y, torch.Tensor):
        graph.y = graph.y.to(feature_dtype) / rhs_divisor
    if getattr(graph, "u_next", None) is not None:
        graph.u_next = graph.u_next.to(feature_dtype) / (x_scale / old_x)
    graph.diag = graph.diag.to(feature_dtype) / stiffness_divisor

    if hasattr(graph, "p") and isinstance(graph.p, torch.Tensor):
        graph.p = graph.p.to(feature_dtype).clone()
        graph.p[:, -1] = graph.p[:, -1] / factor_divisor

    scaled_l_true = _scale_sparse_factor_values(l_true, factor_divisor)

    graph.scale_rhs = torch.tensor([rhs_scale], dtype=feature_dtype)
    graph.scale_x = torch.tensor([x_scale], dtype=feature_dtype)
    graph.scale_A = torch.tensor([a_scale], dtype=feature_dtype)
    graph.scale_L = torch.tensor([l_scale], dtype=feature_dtype)
    graph.flat_graph_feature_version = torch.tensor(
        [FLAT_GRAPH_FEATURE_VERSION], dtype=torch.long
    )
    setattr(graph, FLAT_GRAPH_SCALED_ATTR, True)

    meta["flat_graph_scaled"] = True
    meta["scale_rhs"] = rhs_scale
    meta["scale_x"] = x_scale
    meta["scale_A"] = a_scale
    meta["scale_L"] = l_scale
    return graph, scaled_l_true, meta


def _normalize_total_rhs_vector(
    rhs: torch.Tensor, num_nodes: int, dtype=torch.float32
) -> torch.Tensor:
    rhs = rhs.to(dtype=dtype, device="cpu")
    if rhs.dim() == 2:
        if rhs.shape[0] != num_nodes:
            raise ValueError(f"rhs row count {rhs.shape[0]} != num_nodes {num_nodes}")
        if rhs.shape[1] == 6:
            return rhs.reshape(-1).contiguous()
        if rhs.shape[1] == 1:
            return rhs.expand(num_nodes, 6).reshape(-1).contiguous()
        if rhs.shape[1] > 6:
            return rhs[:, :6].reshape(-1).contiguous()
        pad = torch.zeros((num_nodes, 6 - rhs.shape[1]), dtype=dtype)
        return torch.cat([rhs, pad], dim=1).reshape(-1).contiguous()
    if rhs.dim() == 1:
        if rhs.numel() == num_nodes * 6:
            return rhs.contiguous()
        if rhs.numel() == num_nodes:
            return (
                rhs.reshape(num_nodes, 1).expand(num_nodes, 6).reshape(-1).contiguous()
            )
    raise ValueError(
        f"Unsupported rhs shape for num_nodes={num_nodes}: {tuple(rhs.shape)}"
    )


def _normalize_free_solution_vector(
    x: Optional[torch.Tensor],
    *,
    total_dofs: int,
    free_dofs: torch.Tensor,
    num_nodes: int,
    dtype=torch.float32,
) -> torch.Tensor:
    num_free_dofs = int(free_dofs.numel())
    num_free_nodes = num_free_dofs // 6

    if x is None:
        return torch.zeros(num_free_dofs, dtype=dtype)

    x = x.to(dtype=dtype, device="cpu")

    if x.dim() == 2:
        rows, cols = x.shape
        if rows == num_nodes:
            if cols >= 6:
                x_total = x[:, :6].reshape(-1).contiguous()
                return x_total.index_select(0, free_dofs)
            if cols == 1:
                x_total = x.expand(num_nodes, 6).reshape(-1).contiguous()
                return x_total.index_select(0, free_dofs)
        if rows == num_free_nodes:
            if cols >= 6:
                return x[:, :6].reshape(-1).contiguous()
            if cols == 1:
                return x.expand(num_free_nodes, 6).reshape(-1).contiguous()

    x = x.reshape(-1)
    if x.numel() == total_dofs:
        return x.index_select(0, free_dofs).contiguous()
    if x.numel() == num_free_dofs:
        return x.contiguous()
    if x.numel() == num_nodes:
        x_total = x.reshape(num_nodes, 1).expand(num_nodes, 6).reshape(-1).contiguous()
        return x_total.index_select(0, free_dofs)
    if x.numel() == num_free_nodes:
        return (
            x.reshape(num_free_nodes, 1)
            .expand(num_free_nodes, 6)
            .reshape(-1)
            .contiguous()
        )

    raise ValueError(
        "Unsupported solution label size "
        f"{x.numel()} for total_dofs={total_dofs}, "
        f"num_nodes={num_nodes}, num_free_dofs={num_free_dofs}, "
        f"num_free_nodes={num_free_nodes}"
    )


def build_matrix_graph_from_sparse(
    A_c: torch.Tensor,
    rhs: torch.Tensor,
    x_true: torch.Tensor,
    node_pos: torch.Tensor,
    dof_ids: torch.Tensor,
) -> Data:
    A_c = A_c.coalesce()
    values = A_c.values()
    n = int(A_c.shape[0])

    diag = _coalesced_diag(A_c).clamp_min(1e-12)
    node_features = node_pos.to(dtype=values.dtype)
    edge_features = values.unsqueeze(1)

    out = Data(
        x=node_features,
        edge_attr=edge_features,
        matrix_value=edge_features.clone(),
        edge_index=A_c.indices().long(),
        y=rhs.reshape(-1, 1),
        r=rhs.reshape(-1, 1),
        rhs=rhs.reshape(-1, 1),
        diag=diag.unsqueeze(1),
        u_next=x_true.reshape(-1, 1),
        dof_id=dof_ids.reshape(-1).long(),
        num_nodes=n,
    )
    setattr(out, FLAT_GRAPH_MARKER_ATTR, torch.tensor([1], dtype=torch.uint8))
    out.flat_graph_feature_version = torch.tensor(
        [FLAT_GRAPH_FEATURE_VERSION], dtype=torch.long
    )
    return out


def _build_free_dof_indices(graph) -> Tuple[torch.Tensor, torch.Tensor]:
    free_nodes = get_structural_free_nodes(graph, torch.device("cpu")).cpu().long()
    free_dofs = (
        free_nodes.unsqueeze(1) * 6 + torch.arange(6, dtype=torch.long).unsqueeze(0)
    ).reshape(-1)
    return free_nodes, free_dofs


def _assemble_single_graph_free_stiffness_cpu(graph, dtype=None) -> torch.Tensor:
    if dtype is None:
        dtype = getattr(graph, "dtype", None)
    if not isinstance(dtype, torch.dtype):
        dtype = graph.pos.dtype if graph.pos.is_floating_point() else torch.float32
    cached = getattr(graph, "_flat_cached_A_free_cpu", None)
    if isinstance(cached, torch.Tensor) and cached.dtype == dtype:
        return cached

    normalize_structural_graph_indices_inplace(graph)
    batchable = make_batchable(graph)
    batched = Batch.from_data_list([batchable])
    batched._fem_initialized = True
    batched.dtype = dtype
    batched.device = torch.device("cpu")
    A_free = assemble_batched_stiffness_free_coo(batched).to(dtype).coalesce().cpu()
    graph._flat_cached_A_free_cpu = A_free
    return A_free


def build_or_get_static_flat_graph_cache(graph, dtype=None) -> Dict[str, torch.Tensor]:
    if dtype is None:
        dtype = getattr(graph, "dtype", None)
    if not isinstance(dtype, torch.dtype):
        dtype = graph.pos.dtype if graph.pos.is_floating_point() else torch.float32
    cached = getattr(graph, "_flat_static_cache", None)
    if isinstance(cached, dict) and cached.get("dtype") == dtype:
        return cached

    normalize_structural_graph_indices_inplace(graph)
    free_nodes, free_dofs = _build_free_dof_indices(graph)
    A_free = _assemble_single_graph_free_stiffness_cpu(graph, dtype=dtype)
    node_pos = (
        graph.pos.detach().cpu().to(dtype)[free_nodes].repeat_interleave(6, dim=0)
    )
    dof_ids = torch.arange(node_pos.shape[0], dtype=torch.long).remainder(6)
    edge_attr_base = A_free.values().to(dtype).unsqueeze(1)

    cache = {
        "A_free": A_free,
        "edge_index": A_free.indices().long().cpu(),
        "edge_attr_base": edge_attr_base.cpu(),
        "diag": _coalesced_diag(A_free).to(dtype).cpu(),
        "free_nodes": free_nodes.cpu(),
        "free_dofs": free_dofs.cpu(),
        "node_pos": node_pos.cpu(),
        "dof_ids": dof_ids.cpu(),
        "dtype": dtype,
    }
    graph._flat_static_cache = cache
    return cache


def ensure_flat_matrix_graph_sample(
    sample,
    *,
    attach_cache: bool = True,
    force_rebuild: bool = False,
    dtype=None,
) -> Tuple[
    Any, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]
]:
    graph, b_full, x_label, l_true, metadata = extract_sample_fields(sample)
    if graph is None:
        raise ValueError("Sample must contain at least a graph.")

    if dtype is None:
        dtype = getattr(graph, "dtype", None)
    if not isinstance(dtype, torch.dtype):
        x_dtype = getattr(getattr(graph, "x", None), "dtype", None)
        pos_dtype = getattr(getattr(graph, "pos", None), "dtype", None)
        dtype = x_dtype if isinstance(x_dtype, torch.dtype) else pos_dtype
    if not isinstance(dtype, torch.dtype):
        dtype = torch.float32

    for attr_name in graph.keys():
        value = getattr(graph, attr_name, None)
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            setattr(graph, attr_name, value.to(dtype=dtype))
    if isinstance(getattr(graph, "dtype", None), torch.dtype):
        graph.dtype = dtype

    if is_flat_matrix_graph_data(graph):
        graph, l_true, metadata = apply_flat_graph_sample_scaling(
            graph, l_true, metadata
        )
        return graph, b_full, x_label, l_true, metadata

    if b_full is None:
        raise ValueError("Non-flat structural samples must contain b_full.")

    if (not force_rebuild) and attach_cache:
        cached = getattr(graph, "_flat_cached_sample", None)
        if cached is not None and cached[4].get("scale_x") == SETTINGS["d_gnn_displacement_scale"]:
            return cached

    cache = build_or_get_static_flat_graph_cache(graph, dtype=dtype)
    total_nodes = int(graph.pos.shape[0])
    total_dofs = total_nodes * 6
    rhs_total = _normalize_total_rhs_vector(b_full, total_nodes, dtype=dtype)
    rhs_free = rhs_total.index_select(0, cache["free_dofs"])

    x_free = (
        _normalize_free_solution_vector(
            x_label,
            total_dofs=total_dofs,
            free_dofs=cache["free_dofs"],
            num_nodes=total_nodes,
            dtype=dtype,
        )
        if x_label is not None
        else torch.zeros_like(rhs_free)
    )

    matrix_graph = build_matrix_graph_from_sparse(
        cache["A_free"],
        rhs_free,
        x_free,
        cache["node_pos"],
        cache["dof_ids"],
    )
    matrix_graph.edge_attr = cache["edge_attr_base"].clone()
    setattr(matrix_graph, FLAT_GRAPH_MATRIX_VALUE_ATTR, cache["edge_attr_base"].clone())
    matrix_graph.x = cache["node_pos"].clone()
    matrix_graph.diag = cache["diag"].unsqueeze(1).clone()
    matrix_graph.r = rhs_free.unsqueeze(1).clone()
    matrix_graph.rhs = rhs_free.unsqueeze(1).clone()
    matrix_graph.y = rhs_free.unsqueeze(1).clone()
    matrix_graph.u_next = x_free.unsqueeze(1).clone()
    matrix_graph.dof_id = cache["dof_ids"].clone()
    matrix_graph.free_dofs = cache["free_dofs"].clone()
    matrix_graph.free_nodes = cache["free_nodes"].clone()
    matrix_graph.matrix_stiffness_index = torch.tensor(
        [MATRIX_STIFFNESS_IDX], dtype=torch.long
    )
    matrix_graph.flat_graph_feature_version = torch.tensor(
        [FLAT_GRAPH_FEATURE_VERSION], dtype=torch.long
    )

    meta = dict(metadata)
    meta["flat_graph_ready"] = True
    meta["n_free_dofs"] = int(rhs_free.numel())
    matrix_graph, l_true, meta = apply_flat_graph_sample_scaling(
        matrix_graph, l_true, meta
    )
    converted = (matrix_graph, b_full, x_label, l_true, meta)
    if attach_cache:
        graph._flat_cached_sample = converted
    return converted


def clear_flat_conversion_cache_inplace(graph: Any) -> None:
    if graph is None:
        return
    for attr_name in (
        "_flat_cached_A_free_cpu",
        "_flat_static_cache",
        "_flat_cached_sample",
        "_fixed_dofs_plus_cached_sample",
    ):
        if hasattr(graph, attr_name):
            try:
                delattr(graph, attr_name)
            except AttributeError:
                setattr(graph, attr_name, None)
