"""Numerical kernels extracted from GNNs/run_comparative_studies_traditional.py."""
from __future__ import annotations

import copy
import gc
import time

import numpy as np
import torch
from config import SETTINGS, TIMING
from torch_geometric.data import Batch

from Scr.computational_module.batch_calculators import (
    assemble_batched_stiffness_free_coo,
    make_batchable,
    normalize_structural_indices,
)
from Scr.computational_module.training_tools.flat_graph_processor import ensure_flat_matrix_graph_sample
from Scr.computational_module.training_tools.fp64_utils import cast_floating_tensors_, set_fp64_default

DEVICE = torch.device(
    ("cuda" if torch.cuda.is_available() else "cpu")
    if SETTINGS["device"] == "auto" else SETTINGS["device"]
)
MATRIX_SHIFT = SETTINGS["matrix_diagonal_shift"]
PCG_SYNC_INTERVAL = TIMING["pcg_sync_interval_iterations"]
PCG_TIMEOUT_SECONDS = SETTINGS["pcg_timeout_seconds"]
IC_FACTOR_DIAGONAL_SHIFT_REL = SETTINGS["ic_diagonal_shift_relative"]
STRUCTURAL_DOF_BLOCK_SIZE = 6
GPU_AMG_COARSE_SIZE = SETTINGS["amg"]["coarse_size"]
GPU_AMG_AGGREGATE_SIZE = SETTINGS["amg"]["aggregate_size"]
GPU_AMG_MAX_LEVELS = SETTINGS["amg"]["max_levels"]
GPU_AMG_PRE_SMOOTH_STEPS = SETTINGS["amg"]["pre_smooth_steps"]
GPU_AMG_POST_SMOOTH_STEPS = SETTINGS["amg"]["post_smooth_steps"]


def _synchronize_device():
    if DEVICE.type == "cuda" and TIMING["synchronize_cuda"]:
        torch.cuda.synchronize(DEVICE)


def _cleanup_runtime_state(*, collect_python=True):
    """Collect unreachable Python objects and release unused CUDA cache blocks."""
    if collect_python:
        gc.collect()
    if DEVICE.type == "cuda":
        try:
            torch.cuda.empty_cache()
            ipc_collect = getattr(torch.cuda, "ipc_collect", None)
            if callable(ipc_collect):
                ipc_collect()
        except RuntimeError as exc:
            print(f"[WARN] CUDA cache cleanup failed: {exc}")



def _delete_graph_attr_if_present(graph, attr):
    if not hasattr(graph, attr):
        return
    delattr(graph, attr)


def _clear_batch_incompatible_graph_tensors(graph):
    for attr in (
        "edge_stiffness",
        "global_stiffness",
        "force_density",
        "assign",
        "coarse_ei",
        "coarse_edge_attr",
        "num_coarse_nodes",
        "coarsening_version",
        "coarsening_target_ratio",
    ):
        _delete_graph_attr_if_present(graph, attr)

    for attr in (
        "_beam_calculator",
        "_global_stiffness_assembler",
        "_node_to_edge",
        "_diagonal_sourcer",
        "_force_calculator",
        "_edge_to_node",
    ):
        _delete_graph_attr_if_present(graph, attr)


def _make_clean_batchable_graph(graph, normalize_module=None):
    graph_copy = copy.deepcopy(graph)
    normalize_fn = getattr(normalize_module, "_normalize_structural_graph_indices_inplace", None)
    if callable(normalize_fn):
        graph_copy = normalize_fn(graph_copy)
    else:
        graph_copy = normalize_structural_indices(graph_copy)
    _clear_batch_incompatible_graph_tensors(graph_copy)
    cast_floating_tensors_(graph_copy)
    make_batchable(graph_copy)
    cast_floating_tensors_(graph_copy)
    return graph_copy


def _default_batch_graph_builder(valid_graphs, device):
    batchable_graphs = []
    for graph in valid_graphs:
        batchable_graphs.append(_make_clean_batchable_graph(graph))
    return Batch.from_data_list(batchable_graphs).to(device)

def _clear_coarse_tensors_inplace(graph):
    for attr in (
        "assign",
        "coarse_ei",
        "coarse_edge_attr",
        "num_coarse_nodes",
        "coarsening_version",
        "coarsening_target_ratio",
    ):
        if hasattr(graph, attr):
            delattr(graph, attr)


def _clone_graph_for_model_input(graph, module, force_dynamic_coarse=False):
    graph_copy = copy.deepcopy(graph)
    normalize_fn = getattr(module, "_normalize_structural_graph_indices_inplace", None)
    if callable(normalize_fn):
        graph_copy = normalize_fn(graph_copy)
    if force_dynamic_coarse:
        _clear_coarse_tensors_inplace(graph_copy)
    cast_floating_tensors_(graph_copy)
    return graph_copy.to(DEVICE)


# ── System assembly ───────────────────────────────────────────────────────────
def assemble_batch_system(
    batch_entries,
    timing_callback=None,
    *,
    retain_batch_graph=True,
    retain_regularized_sparse=True,
):
    """Assemble one common FEM batch and optionally report wall-clock stages.

    The common graph used to assemble K and the model-specific graphs passed to
    T2/C0/F2 are timed separately. ``timing_callback`` receives batch-level
    seconds; callers can apportion those across samples for CSV reporting.
    Diagnostic callers may retain the batch graph or regularized sparse matrix;
    the main solver path releases both as soon as their assembly role is done.
    """
    timed = timing_callback is not None
    timing = {}
    if timed:
        _synchronize_device()
        total_started = time.perf_counter()

    def start_stage():
        if not timed:
            return None
        _synchronize_device()
        return time.perf_counter()

    def finish_stage(name, started):
        if timed:
            _synchronize_device()
            timing[name] = time.perf_counter() - started
            timing_callback(dict(timing))

    graph_prep_started = start_stage()
    valid_entries = []
    valid_graphs = []
    b_list = []

    for sample_id, orig_id, sample in batch_entries:
        graph = sample[0]
        b_vec = sample[1]
        try:
            graph_copy = _make_clean_batchable_graph(graph).to(DEVICE)
            rhs = b_vec.to(DEVICE, dtype=torch.float64)
        except (ValueError, TypeError, RuntimeError, AttributeError, IndexError) as exc:
            raise ValueError(f"Could not prepare FEM sample {sample_id} (source index {orig_id})") from exc
        valid_entries.append((sample_id, orig_id, sample))
        valid_graphs.append(graph_copy)
        b_list.append(rhs)

    finish_stage("common_graph_preparation_time_s", graph_prep_started)
    if not valid_graphs:
        if timed:
            _synchronize_device()
            timing["assemble_batch_wall_time_s"] = time.perf_counter() - total_started
            timing_callback(dict(timing))
        return None

    batch_started = start_stage()
    batched = Batch.from_data_list(valid_graphs)
    batched._fem_initialized = True
    batched.dtype = valid_graphs[0].dtype
    batched.device = DEVICE
    del valid_graphs, graph_copy
    finish_stage("common_graph_batching_time_s", batch_started)

    matrix_started = start_stage()
    A_coo_original = assemble_batched_stiffness_free_coo(batched).to(torch.float64)
    n_free = A_coo_original.shape[0]
    finish_stage("matrix_assembly_time_s", matrix_started)

    matrix_finalize_started = start_stage()
    idx = torch.arange(n_free, device=DEVICE)
    reg = torch.sparse_coo_tensor(
        torch.stack([idx, idx]),
        torch.full((n_free,), MATRIX_SHIFT, device=DEVICE, dtype=torch.float64),
        (n_free, n_free),
        device=DEVICE,
        dtype=torch.float64,
    )
    A_coo_original = A_coo_original.to(DEVICE).coalesce()
    A_coo_regularized = (A_coo_original + reg).coalesce()
    del reg
    A_dense = A_coo_regularized.to_dense()
    finish_stage("matrix_finalize_time_s", matrix_finalize_started)
    if not retain_regularized_sparse:
        # The dense matrix is the solver input. Keep the regularized COO copy
        # only for diagnostics that explicitly compare sparse and dense ops.
        del A_coo_regularized
        A_coo_regularized = None

    rhs_started = start_stage()
    b_full = torch.cat([b.view(-1) for b in b_list], dim=0)
    free_nodes_flat = batched.free_mask.nonzero(as_tuple=True)[0].to(device=DEVICE)
    free_dofs = (free_nodes_flat.unsqueeze(1) * 6 + torch.arange(6, device=DEVICE)).reshape(-1)
    b_batch = b_full[free_dofs]

    graph_of_free = batched.batch[free_nodes_flat].to(device=DEVICE)
    dof_splits = []
    offset = 0
    for i in range(len(valid_entries)):
        count = int((graph_of_free == i).sum().item()) * 6
        dof_splits.append((offset, offset + count))
        offset += count
    finish_stage("rhs_and_sample_split_time_s", rhs_started)

    if not retain_batch_graph:
        # The batch graph is needed through RHS/sample splitting only. Do not
        # keep its concatenated node/edge tensors alive during GNN and CG work.
        del batched
        batched = None
    del b_list, b_full, free_nodes_flat, free_dofs, graph_of_free

    if timed:
        _synchronize_device()
        timing["assemble_batch_wall_time_s"] = time.perf_counter() - total_started
        timing_callback(dict(timing))

    return (
        valid_entries,
        batched if retain_batch_graph else None,
        A_dense,
        A_coo_original,
        A_coo_regularized,
        b_batch,
        dof_splits,
    )


def _prepare_model_batched_graph(model_entry, valid_entries):
    set_fp64_default()
    module = model_entry["module"]
    _synchronize_device()
    conversion_started = time.perf_counter()
    if model_entry.get("flat_graph_model", False):
        flat_graphs = []
        for _, _, sample in valid_entries:
            graph, rhs = sample[:2]
            converted = ensure_flat_matrix_graph_sample((graph, rhs), attach_cache=False)
            flat_graph = converted[0] if isinstance(converted, (tuple, list)) else converted
            _clear_batch_incompatible_graph_tensors(flat_graph)
            if getattr(flat_graph, "x", None) is None:
                raise ValueError("Flat matrix graph conversion produced a graph without x features.")
            flat_graph.num_nodes = int(flat_graph.x.shape[0])
            cast_floating_tensors_(flat_graph)
            flat_graphs.append(flat_graph.to(DEVICE))
        _synchronize_device()
        conversion_time = time.perf_counter() - conversion_started
        batching_started = time.perf_counter()
        batched_graph = Batch.from_data_list(flat_graphs).to(DEVICE)
        if getattr(batched_graph, "batch", None) is None:
            batched_graph.batch = torch.zeros(
                batched_graph.x.shape[0],
                device=batched_graph.x.device,
                dtype=torch.long,
            )
        _synchronize_device()
        batching_time = time.perf_counter() - batching_started
        return (
            batched_graph,
            conversion_time + batching_time,
            conversion_time,
            batching_time,
        )

    graphs = []
    for _, _, sample in valid_entries:
        graph = sample[0]
        graphs.append(
            _clone_graph_for_model_input(
                graph,
                module=module,
                force_dynamic_coarse=model_entry["force_dynamic_coarse"],
            )
        )

    _synchronize_device()
    conversion_time = time.perf_counter() - conversion_started
    batching_started = time.perf_counter()
    batched_graph = model_entry["batch_builder"](graphs, DEVICE)
    _synchronize_device()
    batching_time = time.perf_counter() - batching_started
    return (
        batched_graph,
        conversion_time + batching_time,
        conversion_time,
        batching_time,
    )


def _flat_graph_batch_factor_scale_values(model_entry, batched_graph, expected_samples):
    """Return per-graph F0 ``scale_L`` values for flat-graph model output."""
    if not model_entry.get("flat_graph_model", False):
        return None
    scale_l = getattr(batched_graph, "scale_L", None)
    if not isinstance(scale_l, torch.Tensor):
        raise RuntimeError("Flat-graph batch is missing F0 scale_L metadata.")
    scale_l = scale_l.reshape(-1)
    if scale_l.numel() != int(expected_samples):
        raise RuntimeError(
            "Flat-graph F0 scale_L metadata does not align with graph count: "
            f"scale_L={scale_l.numel()}, graphs={expected_samples}."
        )
    values = scale_l.to(torch.float64)
    if not bool(torch.isfinite(values).all()) or not bool((values > 0).all()):
        raise RuntimeError("Flat-graph F0 scale_L values must be finite and positive.")
    return values


def _restore_model_factor_physical_scale(model_entry, factor, scale_l):
    """Undo F0 flat-graph normalization before solving a physical system."""
    if not model_entry.get("flat_graph_model", False):
        return factor
    if scale_l is None:
        raise RuntimeError("F0 factor restoration was requested without scale_L metadata.")
    scale_l = torch.as_tensor(scale_l, device=factor.device, dtype=factor.dtype).reshape(())
    if not bool(torch.isfinite(scale_l)) or not bool(scale_l > 0):
        raise RuntimeError("F0 scale_L must be finite and strictly positive.")
    if factor.layout == torch.sparse_coo:
        factor = factor.coalesce()
        return torch.sparse_coo_tensor(
            factor.indices(), factor.values() * scale_l, factor.shape,
            dtype=factor.dtype, device=factor.device,
        ).coalesce()
    return factor * scale_l


def _graph_model_L(model, batched_graph):
    with torch.inference_mode():
        L_sparse = model(batched_graph)
    return L_sparse

def _entry_free_dofs(entry):
    """Return the FEM free-DOF count used by ``make_batchable``.

    Some serialized graphs contain a stale ``free_mask`` from an earlier
    preprocessing stage.  ``make_batchable`` derives its authoritative mask
    from ``free_nodes`` and ``fixed_nodes``, so batching and GNN output
    partitioning must use those same index tensors.
    """
    graph = entry[2][0]
    free_nodes = getattr(graph, "free_nodes", None)
    if free_nodes is not None:
        return max(1, int(torch.as_tensor(free_nodes).numel()) * 6)

    fixed_nodes = getattr(graph, "fixed_nodes", None)
    if fixed_nodes is not None:
        n_nodes = int(getattr(graph, "num_nodes", graph.pos.shape[0]))
        return max(1, (n_nodes - int(torch.as_tensor(fixed_nodes).numel())) * 6)

    free_mask = getattr(graph, "free_mask", None)
    if free_mask is not None:
        return max(1, int(torch.as_tensor(free_mask).sum().item()) * 6)
    return max(1, int(getattr(graph, "num_nodes", graph.pos.shape[0])) * 6)


def run_batched_model_inference(model_entry, entries):
    """Run one forward and return physical-scale CPU sparse factors keyed by case ID."""
    dofs = [_entry_free_dofs(entry) for entry in entries]
    graph, prep_time, _, _ = _prepare_model_batched_graph(model_entry, entries)
    _synchronize_device()
    started = time.perf_counter()
    output = _graph_model_L(model_entry["model"], graph)
    _synchronize_device()
    forward_time = time.perf_counter() - started

    started = time.perf_counter()
    output = output.coalesce()
    total_dofs = sum(dofs)
    if tuple(output.shape) != (total_dofs, total_dofs):
        raise ValueError(f"GNN output shape {tuple(output.shape)} differs from {total_dofs} free DOFs")
    scales = _flat_graph_batch_factor_scale_values(model_entry, graph, len(entries))
    factors = {}
    start = 0
    for i, ((sid, _, _), count) in enumerate(zip(entries, dofs)):
        end = start + count
        block = slice_sparse_square_matrix(output, start, end)
        if scales is not None:
            block = _restore_model_factor_physical_scale(model_entry, block, scales[i])
        factors[sid] = block.detach().cpu().coalesce()
        start = end
    _synchronize_device()
    return {
        "factors": factors,
        "batch_samples": len(entries),
        "graph_prep_time": prep_time,
        "model_forward_time": forward_time,
        "output_staging_time": time.perf_counter() - started,
    }


def slice_sparse_square_matrix(M_sparse, start, end):
    size = end - start
    if size <= 0:
        return torch.sparse_coo_tensor(
            torch.zeros((2, 0), device=M_sparse.device, dtype=torch.long),
            torch.zeros((0,), device=M_sparse.device, dtype=M_sparse.dtype),
            (0, 0),
            device=M_sparse.device,
            dtype=M_sparse.dtype,
        ).coalesce()

    M_c = M_sparse.coalesce()
    indices = M_c.indices()
    values = M_c.values()
    mask = (
        (indices[0] >= start)
        & (indices[0] < end)
        & (indices[1] >= start)
        & (indices[1] < end)
    )
    sub_indices = indices[:, mask] - start
    sub_values = values[mask]
    return torch.sparse_coo_tensor(
        sub_indices,
        sub_values,
        (size, size),
        device=M_sparse.device,
        dtype=M_sparse.dtype,
    ).coalesce()


# ── IC(0) ─────────────────────────────────────────────────────────────────────
def compute_ic0(A_torch, *, strict=False, pivot_tol=1e-12):
    A = A_torch.detach().to(dtype=torch.float64).cpu().numpy()
    n = A.shape[0]
    sparsity = np.tril(A) != 0
    L = np.tril(A).astype(np.float64, copy=True)
    pivot_tol = np.float64(pivot_tol)

    for k in range(n):
        pivot = L[k, k]
        if strict and (not np.isfinite(pivot) or pivot <= pivot_tol):
            raise np.linalg.LinAlgError(
                f"IC(0) non-positive pivot at k={k}: pivot={pivot:.6e}"
            )
        L[k, k] = np.float64(np.sqrt(np.maximum(np.float64(pivot), pivot_tol)))
        rows = np.flatnonzero(sparsity[k + 1 :, k]) + k + 1
        if rows.size == 0:
            continue
        L[rows, k] /= L[k, k]
        Lk = L[rows, k]
        for ri, i in enumerate(rows):
            js = rows[rows <= i]
            for j in js[js <= i]:
                if sparsity[i, j]:
                    L[i, j] -= Lk[ri] * L[j, k]

    return np.tril(L)

def _standard_ic_level_pattern(A_np, level):
    """Build standard IC(k) symbolic fill levels using the recurrence.

    Original lower-triangle entries have level zero. Eliminating pivot k adds a
    candidate fill at (i,j) with level lev(i,k)+lev(j,k)+1; retain it only if
    that level is at most k. This is the standard level-of-fill definition,
    rather than repeated Boolean graph reach.
    """
    A_np = np.asarray(A_np)
    n = int(A_np.shape[0])
    infinity = np.iinfo(np.int32).max
    levels = np.full((n, n), infinity, dtype=np.int32)
    levels[np.tril(A_np != 0)] = 0
    np.fill_diagonal(levels, 0)

    for k in range(n):
        rows = np.flatnonzero(levels[k + 1 :, k] <= level) + k + 1
        if rows.size < 2:
            continue
        col_levels = levels[rows, k]
        for i_pos, i in enumerate(rows):
            js = rows[: i_pos + 1]
            candidate = col_levels[i_pos] + col_levels[: i_pos + 1] + 1
            keep = candidate <= level
            if np.any(keep):
                js = js[keep]
                levels[i, js] = np.minimum(levels[i, js], candidate[keep])
    return levels <= level


def _compute_ic_level_factor_np(
    A_np,
    level,
    *,
    pivot_tol=1e-12,
    drop_tol=None,
    diagonal_shift_rel=0.0,
):
    """Numeric IC(k), optionally with a local threshold drop rule."""
    A = np.asarray(A_np, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"IC(k) expects a square matrix; got {A.shape}")
    A = np.float64(0.5) * (A + A.T)
    n = int(A.shape[0])
    shift = np.float64(diagonal_shift_rel) * np.mean(
        np.abs(np.diag(A)), dtype=np.float64
    )
    if shift:
        A = A.copy()
        A.flat[:: n + 1] += shift

    pattern = _standard_ic_level_pattern(A, int(level))
    L = np.zeros_like(A)
    input_lower_nnz = int(np.count_nonzero(np.tril(A)))
    if input_lower_nnz == 0:
        raise np.linalg.LinAlgError("IC(k) input has no lower-triangle entries")

    for k in range(n):
        previous = L[k, :k]
        pivot = np.float64(A[k, k] - np.dot(previous, previous))
        if not np.isfinite(pivot) or pivot <= pivot_tol:
            raise np.linalg.LinAlgError(
                f"IC({level}) non-positive pivot at k={k}: pivot={pivot:.6e}"
            )
        L[k, k] = np.float64(np.sqrt(pivot))
        rows = np.flatnonzero(pattern[k + 1 :, k]) + k + 1
        if rows.size == 0:
            continue
        correction = L[rows, :k] @ previous
        candidates = (A[rows, k] - correction) / L[k, k]
        if drop_tol is not None:
            local_scale = np.float64(np.linalg.norm(A[k:, k], ord=1))
            threshold = np.float64(drop_tol) * local_scale
            keep = np.abs(candidates) >= threshold
            rows, candidates = rows[keep], candidates[keep]
        L[rows, k] = candidates

    pattern_nnz = int(np.count_nonzero(pattern))
    factor_nnz = int(np.count_nonzero(L))
    input_full_nnz = int(np.count_nonzero(A))
    pattern_sym_nnz = max(2 * pattern_nnz - n, 0)
    factor_sym_nnz = max(2 * factor_nnz - n, 0)
    fill_symbolic = float(pattern_sym_nnz / max(input_full_nnz, 1))
    fill_actual = float(factor_sym_nnz / max(input_full_nnz, 1))
    metrics = {
        "algorithm": "threshold_ic_k" if drop_tol is not None else "standard_ic_k",
        "fill_level_k": int(level),
        "drop_tolerance": None if drop_tol is None else float(drop_tol),
        "drop_rule": (
            None if drop_tol is None else
            "abs(L_ik) >= tau * ||A[k:, k]||_1; diagonal retained"
        ),
        "input_lower_nnz": input_lower_nnz,
        "input_full_nnz": input_full_nnz,
        "factor_pattern_nnz": pattern_nnz,
        "factor_numeric_nnz": factor_nnz,
        "factor_pattern_symmetric_nnz": pattern_sym_nnz,
        "factor_numeric_symmetric_nnz": factor_sym_nnz,
        "fill_ratio_symbolic": fill_symbolic,
        "fill_ratio_actual": fill_actual,
        "fill_ratio_lower_symbolic": float(pattern_nnz / max(input_lower_nnz, 1)),
        "fill_ratio_lower_actual": float(factor_nnz / max(input_lower_nnz, 1)),
        "fill_ratio": fill_actual if drop_tol is not None else fill_symbolic,
        "diagonal_shift_relative": float(diagonal_shift_rel),
        "diagonal_shift_absolute": float(shift),
        "pivot_tolerance": float(pivot_tol),
    }
    return np.tril(L), pattern, metrics


def _boolean_ic_level_pattern(A_np, level):
    """Recreate the original Boolean graph-reach IC(k) sparsity rule."""
    base = np.tril(np.asarray(A_np) != 0)
    reach = base.copy()
    pattern = base.copy()
    for _ in range(int(level)):
        reach = (reach @ base) > 0
        pattern |= np.tril(reach)
    np.fill_diagonal(pattern, True)
    return pattern


def _compute_boolean_ic_level_factor_np(
    A_np, level, *, pivot_tol=1e-12, strict=True
):
    """Legacy Boolean-reach IC(k), retained as a separate comparison method."""
    A = np.asarray(A_np, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Boolean IC(k) expects a square matrix; got {A.shape}")
    A = np.float64(0.5) * (A + A.T)
    n = int(A.shape[0])
    pattern = _boolean_ic_level_pattern(A, level)
    L = np.where(pattern, np.tril(A), np.float64(0.0)).astype(
        np.float64, copy=False
    )
    pivot_tol = np.float64(pivot_tol)

    for k in range(n):
        pivot = np.float64(L[k, k])
        if strict and (not np.isfinite(pivot) or pivot <= pivot_tol):
            raise np.linalg.LinAlgError(
                f"Boolean IC({level}) non-positive pivot at k={k}: "
                f"pivot={float(pivot):.6e}"
            )
        L[k, k] = np.float64(np.sqrt(np.maximum(pivot, pivot_tol)))
        rows = np.flatnonzero(pattern[k + 1 :, k]) + k + 1
        if rows.size == 0:
            continue
        L[rows, k] /= L[k, k]
        Lk = L[rows, k]
        for ri, i in enumerate(rows):
            js = rows[rows <= i]
            for j in js[js <= i]:
                if pattern[i, j]:
                    L[i, j] = np.float64(L[i, j] - Lk[ri] * L[j, k])

    pattern_nnz = int(np.count_nonzero(pattern))
    factor_nnz = int(np.count_nonzero(L))
    input_lower_nnz = int(np.count_nonzero(np.tril(A)))
    input_full_nnz = int(np.count_nonzero(A))
    pattern_sym_nnz = max(2 * pattern_nnz - n, 0)
    factor_sym_nnz = max(2 * factor_nnz - n, 0)
    metrics = {
        "algorithm": "boolean_reach_ic_k",
        "fill_level_k": int(level),
        "symbolic_rule": "repeated lower-triangular Boolean graph reach expansion",
        "input_lower_nnz": input_lower_nnz,
        "input_full_nnz": input_full_nnz,
        "factor_pattern_nnz": pattern_nnz,
        "factor_numeric_nnz": factor_nnz,
        "factor_pattern_symmetric_nnz": pattern_sym_nnz,
        "factor_numeric_symmetric_nnz": factor_sym_nnz,
        "fill_ratio_symbolic": float(pattern_sym_nnz / max(input_full_nnz, 1)),
        "fill_ratio_actual": float(factor_sym_nnz / max(input_full_nnz, 1)),
        "fill_ratio_lower_symbolic": float(pattern_nnz / max(input_lower_nnz, 1)),
        "fill_ratio_lower_actual": float(factor_nnz / max(input_lower_nnz, 1)),
        "fill_ratio": float(pattern_sym_nnz / max(input_full_nnz, 1)),
        "diagonal_shift_relative": 0.0,
        "diagonal_shift_absolute": 0.0,
        "pivot_tolerance": float(pivot_tol),
        "factor_dtype": "float64",
    }
    return np.tril(L), metrics


def compute_boolean_incomplete_cholesky_level(
    A_torch, level, *, strict=True, pivot_tol=1e-12, return_metrics=False
):
    """Factor using the original Boolean-reach pattern, with float64 arithmetic."""
    A_np = A_torch.detach().to(dtype=torch.float64).cpu().numpy()
    L, metrics = _compute_boolean_ic_level_factor_np(
        A_np, level, pivot_tol=pivot_tol, strict=strict
    )
    return (L, metrics) if return_metrics else L


def compute_incomplete_cholesky_level(
    A_torch,
    level,
    *,
    strict=False,
    pivot_tol=1e-12,
    drop_tol=None,
    diagonal_shift_rel=0.0,
    return_metrics=False,
):
    """Compute standard IC(k), optionally adding a threshold drop rule."""
    del strict  # Keep the old keyword accepted by callers.
    L, _pattern, metrics = _compute_ic_level_factor_np(
        A_torch.detach().to(dtype=torch.float64).cpu().numpy(),
        level,
        pivot_tol=pivot_tol,
        drop_tol=drop_tol,
        diagonal_shift_rel=diagonal_shift_rel,
    )
    return (L, metrics) if return_metrics else L


def _compute_reordered_ic_level(A_torch, level, *, drop_tol=None):
    """Apply RCM to the node graph while preserving each six-DOF block."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    A_np = A_torch.detach().to(dtype=torch.float64).cpu().numpy()
    A_np = np.float64(0.5) * (A_np + A_np.T)
    block = STRUCTURAL_DOF_BLOCK_SIZE
    if A_np.shape[0] % block:
        raise ValueError("Block RCM requires complete six-DOF node blocks")
    n_nodes = A_np.shape[0] // block
    A_blocks = A_np.reshape(n_nodes, block, n_nodes, block)
    block_pattern = csr_matrix(np.abs(A_blocks).sum(axis=(1, 3)) != 0)
    node_perm = reverse_cuthill_mckee(block_pattern, symmetric_mode=True).astype(
        np.int64, copy=False
    )
    permutation = (node_perm[:, None] * block + np.arange(block)[None, :]).reshape(-1)
    A_perm = A_np[np.ix_(permutation, permutation)]
    L, _pattern, metrics = _compute_ic_level_factor_np(
        A_perm,
        level,
        drop_tol=drop_tol,
        pivot_tol=SETTINGS["ic_pivot_tol"],
        diagonal_shift_rel=IC_FACTOR_DIAGONAL_SHIFT_REL,
    )
    metrics.update({
        "algorithm": (
            "node_block_rcm_threshold_ic_k"
            if drop_tol is not None
            else "node_block_rcm_ic_k"
        ),
        "ordering": "node_block_reverse_cuthill_mckee",
        "ordering_block_size": block,
        "permutation_size": int(permutation.size),
    })
    return L, permutation, metrics


def _apply_permuted_L(L, permutation, rhs):
    rhs_perm = rhs.index_select(0, permutation)
    result_perm = _apply_L(L, rhs_perm)
    result = torch.empty_like(rhs)
    result.index_copy_(0, permutation, result_perm)
    return result


def _gpu_amg_spd_factor(A):
    """Factor a small AMG coarse matrix without leaving the CUDA device."""
    A = 0.5 * (A + A.T)
    n = int(A.shape[0])
    eye = torch.eye(n, device=A.device, dtype=A.dtype)
    scale = torch.diagonal(A).abs().mean().clamp_min(torch.finfo(A.dtype).eps)
    jitter = scale * 1.0e-8

    # Smoothed aggregation can produce a nearly dependent coarse basis.  A
    # small device-side diagonal shift keeps the coarse solve SPD while
    # avoiding a host-side fallback or a CPU sparse factorization.
    for _ in range(7):
        factor, info = torch.linalg.cholesky_ex(A + jitter * eye)
        if int(info.item()) == 0:
            return factor
        jitter = jitter * 10.0

    raise torch.linalg.LinAlgError(
        "GPU AMG coarse operator is not positive definite after regularization"
    )


def _gpu_amg_smoothed_prolongator(A):
    """Build one device-resident smoothed-aggregation prolongator.

    The problem stores six displacement DOFs per free node.  Aggregating those
    six entries first is a deterministic GPU-friendly tentative aggregation;
    the Jacobi smoothing step then uses the actual algebraic operator.  The
    whole construction uses Torch tensors on the input device.
    """
    n = int(A.shape[0])
    aggregate_size = min(GPU_AMG_AGGREGATE_SIZE, n)
    aggregate_ids = torch.arange(n, device=A.device, dtype=torch.long)
    aggregate_ids = torch.div(aggregate_ids, aggregate_size, rounding_mode="floor")
    n_coarse = int(aggregate_ids[-1].item()) + 1

    tentative = torch.zeros(
        (n, n_coarse), device=A.device, dtype=A.dtype
    )
    tentative.scatter_(1, aggregate_ids.unsqueeze(1), 1.0)

    diagonal = torch.diagonal(A).abs().clamp_min(torch.finfo(A.dtype).eps)
    diagonal_inv = diagonal.reciprocal()
    row_sum_ratio = (A.abs().sum(dim=1) * diagonal_inv).max()
    omega = (0.67 / row_sum_ratio.clamp_min(1.0)).clamp(max=0.67)
    prolongator = tentative - omega * diagonal_inv.unsqueeze(1) * (A @ tentative)

    # Column normalization prevents large aggregate columns from dominating
    # the Galerkin coarse operator after smoothing.
    column_norm = prolongator.square().sum(dim=0).sqrt().clamp_min(
        torch.finfo(A.dtype).eps
    )
    prolongator = prolongator / column_norm.unsqueeze(0)
    return prolongator, diagonal_inv, omega


def build_amg_preconditioner(A_dense):
    """Build a CUDA-resident smoothed-aggregation AMG V-cycle.

    This intentionally does not use PyAMG: PyAMG is CPU-only and would move
    every PCG residual through NumPy.  The hierarchy, Galerkin products,
    smoothing operations, and coarse solve stay on ``A_dense.device``.
    The returned callback applies exactly one V-cycle per PCG iteration.
    """
    if not torch.is_tensor(A_dense) or not A_dense.is_cuda:
        raise RuntimeError(
            "GPU AMG requires a CUDA tensor; CPU/MPS execution is not supported"
        )
    if A_dense.ndim != 2 or A_dense.shape[0] != A_dense.shape[1]:
        raise ValueError(
            f"GPU AMG requires a square matrix, got {tuple(A_dense.shape)}"
        )
    if not torch.is_floating_point(A_dense):
        A_dense = A_dense.to(dtype=torch.float64)

    A_level = A_dense.detach().contiguous()
    levels = []
    for _ in range(GPU_AMG_MAX_LEVELS):
        n_level = int(A_level.shape[0])
        if n_level <= GPU_AMG_COARSE_SIZE:
            break

        prolongator, diagonal_inv, omega = _gpu_amg_smoothed_prolongator(A_level)
        A_coarse = prolongator.T @ A_level @ prolongator
        A_coarse = 0.5 * (A_coarse + A_coarse.T)
        if A_coarse.shape[0] >= A_level.shape[0]:
            break

        levels.append(
            {
                "A": A_level,
                "P": prolongator,
                "diag_inv": diagonal_inv,
                "omega": omega,
            }
        )
        A_level = A_coarse.contiguous()

    coarse_factor = _gpu_amg_spd_factor(A_level)

    def v_cycle(level_index, rhs):
        if level_index == len(levels):
            return torch.cholesky_solve(
                rhs.unsqueeze(1), coarse_factor
            ).squeeze(1)

        level = levels[level_index]
        A = level["A"]
        P = level["P"]
        diagonal_inv = level["diag_inv"]
        omega = level["omega"]
        x = torch.zeros_like(rhs)

        for _ in range(GPU_AMG_PRE_SMOOTH_STEPS):
            residual = rhs - A @ x
            x = x + omega * diagonal_inv * residual

        coarse_rhs = P.T @ (rhs - A @ x)
        x = x + P @ v_cycle(level_index + 1, coarse_rhs)

        for _ in range(GPU_AMG_POST_SMOOTH_STEPS):
            residual = rhs - A @ x
            x = x + omega * diagonal_inv * residual
        return x

    def apply(r):
        if not torch.is_tensor(r) or not r.is_cuda:
            raise RuntimeError("GPU AMG received a non-CUDA residual")
        with torch.no_grad():
            rhs = r.to(device=A_dense.device, dtype=A_dense.dtype)
            z = v_cycle(0, rhs)
            return z.to(dtype=r.dtype)

    return apply


def _sample_free_node_positions(sample_graph, expected_nodes):
    """Coordinates in the same sorted free-node order as the assembled matrix."""
    pos = getattr(sample_graph, "pos", None)
    if pos is None:
        raise ValueError("Near-nullspace AMG requires graph.pos")
    free_mask = getattr(sample_graph, "free_mask", None)
    if torch.is_tensor(free_mask) and free_mask.numel() == pos.shape[0]:
        free_nodes = torch.nonzero(
            free_mask.reshape(-1).to(dtype=torch.bool), as_tuple=False
        ).reshape(-1)
    else:
        free_nodes = getattr(sample_graph, "free_nodes", None)
        if not torch.is_tensor(free_nodes):
            raise ValueError("AMG requires graph.free_mask or graph.free_nodes")
        free_nodes = torch.sort(free_nodes.reshape(-1).to(dtype=torch.long)).values
    if int(free_nodes.numel()) != int(expected_nodes):
        raise ValueError(
            f"AMG coordinate count {free_nodes.numel()} != matrix node count {expected_nodes}"
        )
    return pos.detach().cpu()[free_nodes.detach().cpu()].to(torch.float64).numpy()


def _structural_amg_candidates(positions, mode):
    """Return block-constant or 3D rigid-body candidate vectors."""
    n_nodes = int(positions.shape[0])
    dofs = STRUCTURAL_DOF_BLOCK_SIZE
    if mode == "block":
        return np.tile(np.eye(dofs, dtype=np.float64), (n_nodes, 1))
    if mode != "near_nullspace":
        raise ValueError(f"Unknown structural AMG candidate mode: {mode}")

    xyz = np.asarray(positions, dtype=np.float64)
    xyz = xyz - xyz.mean(axis=0, keepdims=True)
    basis = np.zeros((n_nodes, dofs, 6), dtype=np.float64)
    basis[:, 0, 0] = 1.0
    basis[:, 1, 1] = 1.0
    basis[:, 2, 2] = 1.0
    # Infinitesimal rigid motion: translation omega x x and nodal rotation omega.
    basis[:, 1, 3] = -xyz[:, 2]
    basis[:, 2, 3] = xyz[:, 1]
    basis[:, 3, 3] = 1.0
    basis[:, 0, 4] = xyz[:, 2]
    basis[:, 2, 4] = -xyz[:, 0]
    basis[:, 4, 4] = 1.0
    basis[:, 0, 5] = -xyz[:, 1]
    basis[:, 1, 5] = xyz[:, 0]
    basis[:, 5, 5] = 1.0
    flat = basis.reshape(n_nodes * dofs, 6)
    q, r = np.linalg.qr(flat, mode="reduced")
    if np.linalg.matrix_rank(r) < 6:
        raise ValueError("Coordinates do not span six independent rigid-body modes")
    return q


def _amg_level_smoother(A_level):
    """Create a symmetric block-Jacobi smoother when node blocks are intact."""
    n = int(A_level.shape[0])
    block = STRUCTURAL_DOF_BLOCK_SIZE
    if n % block:
        inv_diag = torch.diagonal(A_level).abs().clamp_min(
            torch.finfo(A_level.dtype).eps
        ).reciprocal()
        return ("point", inv_diag)
    n_blocks = n // block
    ids = torch.arange(n_blocks, device=A_level.device)
    A4 = A_level.reshape(n_blocks, block, n_blocks, block)
    diagonal_blocks = A4[ids, :, ids, :]
    diagonal_blocks = 0.5 * (diagonal_blocks + diagonal_blocks.transpose(1, 2))
    eye = torch.eye(block, device=A_level.device, dtype=A_level.dtype)
    scale = diagonal_blocks.diagonal(dim1=1, dim2=2).abs().mean(dim=1)
    shift = scale.clamp_min(torch.finfo(A_level.dtype).eps) * 1.0e-10
    inverse = torch.linalg.inv(diagonal_blocks + shift[:, None, None] * eye)
    return ("block", inverse)


def _apply_amg_smoother(smoother, residual):
    kind, inverse = smoother
    if kind == "point":
        return inverse * residual
    block = STRUCTURAL_DOF_BLOCK_SIZE
    shaped = residual.reshape(-1, block)
    return torch.einsum("bij,bj->bi", inverse, shaped).reshape(-1)


def build_structural_amg_preconditioner(A_dense, sample_graph, *, mode):
    """Build PyAMG smoothed aggregation and apply its V-cycle on CUDA.

    The hierarchy is built once on CPU using a 6x6 BSR operator and the
    requested block/near-nullspace candidates. Operators and interpolation
    matrices are then transferred once. PCG residuals stay on CUDA throughout
    every V-cycle.
    """
    if not torch.is_tensor(A_dense) or not A_dense.is_cuda:
        raise RuntimeError("Structural AMG requires the active CUDA device")
    block = STRUCTURAL_DOF_BLOCK_SIZE
    if A_dense.ndim != 2 or A_dense.shape[0] != A_dense.shape[1]:
        raise ValueError("Structural AMG requires a square matrix")
    if int(A_dense.shape[0]) % block:
        raise ValueError("Structural AMG requires complete 6-DOF node blocks")
    try:
        import pyamg
        from scipy.sparse import bsr_matrix
    except Exception as exc:
        raise RuntimeError("Block/near-nullspace AMG requires PyAMG and SciPy") from exc

    n = int(A_dense.shape[0])
    n_nodes = n // block
    candidates = _structural_amg_candidates(
        _sample_free_node_positions(sample_graph, n_nodes), mode
    )
    A_np = A_dense.detach().to(dtype=torch.float64).cpu().numpy()
    A_np = np.float64(0.5) * (A_np + A_np.T)
    A_bsr = bsr_matrix(A_np, blocksize=(block, block))
    A_bsr.eliminate_zeros()
    hierarchy = pyamg.smoothed_aggregation_solver(
        A_bsr,
        B=candidates,
        symmetry="symmetric",
        strength="symmetric",
        aggregate="standard",
        smooth=("jacobi", {"omega": 4.0 / 3.0}),
        max_levels=GPU_AMG_MAX_LEVELS,
        # PyAMG defines max_coarse as the scalar unknown count, including for
        # BSR matrices; do not divide the configured DOF cap by block size.
        max_coarse=GPU_AMG_COARSE_SIZE,
    )

    device, dtype = A_dense.device, A_dense.dtype
    A_levels = [A_dense.detach().contiguous()]
    prolongators = []
    operator_nnz = int(A_bsr.nnz)
    prolongator_nnz = 0
    for level_index in range(len(hierarchy.levels) - 1):
        level = hierarchy.levels[level_index]
        next_level = hierarchy.levels[level_index + 1]
        P_np = level.P.toarray() if hasattr(level.P, "toarray") else np.asarray(level.P)
        Ac_np = (
            next_level.A.toarray()
            if hasattr(next_level.A, "toarray")
            else np.asarray(next_level.A)
        )
        P = torch.as_tensor(P_np, device=device, dtype=dtype).contiguous()
        Ac = torch.as_tensor(Ac_np, device=device, dtype=dtype).contiguous()
        Ac = 0.5 * (Ac + Ac.T)
        if P.shape[0] != A_levels[-1].shape[0] or P.shape[1] != Ac.shape[0]:
            raise ValueError("PyAMG returned inconsistent hierarchy dimensions")
        prolongators.append(P)
        A_levels.append(Ac)
        operator_nnz += int(next_level.A.nnz)
        prolongator_nnz += int(level.P.nnz)

    smoothers = [_amg_level_smoother(A) for A in A_levels[:-1]]
    coarse_factor = _gpu_amg_spd_factor(A_levels[-1])
    omega = 0.67

    def v_cycle(level_index, rhs):
        if level_index == len(prolongators):
            return torch.cholesky_solve(rhs.unsqueeze(1), coarse_factor).squeeze(1)
        A_level = A_levels[level_index]
        P = prolongators[level_index]
        smoother = smoothers[level_index]
        x = torch.zeros_like(rhs)
        for _ in range(GPU_AMG_PRE_SMOOTH_STEPS):
            x = x + omega * _apply_amg_smoother(smoother, rhs - A_level @ x)
        residual = rhs - A_level @ x
        x = x + P @ v_cycle(level_index + 1, P.T @ residual)
        for _ in range(GPU_AMG_POST_SMOOTH_STEPS):
            x = x + omega * _apply_amg_smoother(smoother, rhs - A_level @ x)
        return x

    def apply(rhs):
        if not torch.is_tensor(rhs) or rhs.device != device:
            raise RuntimeError("Structural AMG received a residual on the wrong device")
        with torch.no_grad():
            return v_cycle(0, rhs.to(dtype=dtype)).to(dtype=rhs.dtype)

    metadata = {
        "algorithm": "pyamg_smoothed_aggregation_gpu_cycle",
        "amg_mode": mode,
        "hierarchy_backend": "PyAMG smoothed_aggregation_solver",
        "cycle_backend": "Torch CUDA symmetric block-Jacobi V-cycle",
        "block_size": block,
        "candidate_basis": (
            "six component-wise block constants" if mode == "block" else
            "six 3D rigid-body translation/rotation modes from graph.pos"
        ),
        "levels": int(len(A_levels)),
        "operator_complexity": float(operator_nnz / max(int(A_bsr.nnz), 1)),
        "interpolation_complexity": float(prolongator_nnz / max(int(A_bsr.nnz), 1)),
        "smoother": "symmetric six-by-six block-Jacobi, point-Jacobi if coarse size is not block-aligned",
        "coarse_solver": "dense Cholesky with diagonal jitter fallback",
        "pyamg_version": str(getattr(pyamg, "__version__", "unknown")),
    }
    return apply, metadata


def compute_symmetric_gauss_seidel_factor(A_torch, diag_min=1e-12):
    A_lower = torch.tril(A_torch).contiguous()
    diag = torch.diagonal(A_torch).clamp(min=diag_min)
    inv_sqrt_diag = torch.rsqrt(diag)
    return (A_lower * inv_sqrt_diag).contiguous()

def compute_exact_condition_metrics(A_dense, eps=1e-30):
    with torch.no_grad():
        A_dense = A_dense.to(dtype=torch.float64)
        A_sym = 0.5 * (A_dense + A_dense.T)
        eigvals = torch.linalg.eigvalsh(A_sym)
        lambda_min = float(eigvals[0].item())
        lambda_max = float(eigvals[-1].item())
        if lambda_min <= eps or (not np.isfinite(lambda_min)) or (not np.isfinite(lambda_max)):
            cond = float("inf")
        else:
            cond = float(torch.linalg.cond(A_sym, p=2).item())
    return lambda_min, lambda_max, cond


def build_jacobi_preconditioned_matrix(A_dense, diag_inv, eps=1e-30):
    A_dense = A_dense.to(dtype=torch.float64)
    diag_inv = diag_inv.to(device=A_dense.device, dtype=torch.float64)
    scale = torch.sqrt(diag_inv.clamp(min=eps))
    A_pre = scale.unsqueeze(1) * A_dense * scale.unsqueeze(0)
    return 0.5 * (A_pre + A_pre.T)


def stabilize_lower_triangular_factor(
    L_dense, diag_min, diag_cap=None
):
    """Make a finite FP64 lower factor with a bounded positive diagonal."""
    factor = torch.as_tensor(L_dense).to(dtype=torch.float64).clone()
    if factor.ndim != 2 or factor.shape[0] != factor.shape[1]:
        raise ValueError(
            f"Preconditioner factor must be square, got shape={tuple(factor.shape)}"
        )
    if not bool(torch.isfinite(factor).all()):
        raise ValueError("Preconditioner factor contains non-finite values.")

    factor = torch.tril(factor)
    diag = torch.diagonal(factor)
    diag_before = diag.clone()
    diag_after = diag_before.clamp(min=float(diag_min))
    diag_clamped_count = int((diag_before < float(diag_min)).sum().item())
    cap_min = None
    cap_max = None
    diag_capped_count = 0
    if diag_cap is not None:
        cap = torch.as_tensor(
            diag_cap, device=factor.device, dtype=factor.dtype
        ).reshape(-1)
        if cap.numel() != diag.numel():
            raise ValueError(
                "Preconditioner diagonal cap length does not match factor size: "
                f"cap={cap.numel()}, factor={diag.numel()}"
            )
        if not bool(torch.isfinite(cap).all()) or not bool((cap > 0).all()):
            raise ValueError("Preconditioner diagonal cap must be finite and positive.")
        if bool((cap < float(diag_min)).any()):
            raise ValueError(
                "Preconditioner diagonal cap is below the positive diagonal floor."
            )
        diag_capped_count = int((diag_after > cap).sum().item())
        diag_after = torch.minimum(diag_after, cap)
        cap_min = float(cap.min().item()) if cap.numel() else None
        cap_max = float(cap.max().item()) if cap.numel() else None

    diag.copy_(diag_after)
    if not bool(torch.isfinite(diag).all()) or not bool((diag > 0).all()):
        raise ValueError(
            "Stabilized preconditioner factor must have a finite positive diagonal."
        )
    return factor, {
        "diagonal_floor": float(diag_min),
        "diagonal_cap_min": cap_min,
        "diagonal_cap_max": cap_max,
        "diagonal_clamped_count": diag_clamped_count,
        "diagonal_capped_count": diag_capped_count,
        "diagonal_nonpositive_count": int((diag_before <= 0).sum().item()),
        "diagonal_min_before": float(diag_before.min().item()),
        "diagonal_max_before": float(diag_before.max().item()),
        "diagonal_min_after": float(diag.min().item()),
        "diagonal_max_after": float(diag.max().item()),
    }


def build_L_preconditioned_matrix(
    A_dense, L_dense, diag_min
):
    with torch.no_grad():
        A_dense = A_dense.to(dtype=torch.float64)
        L = torch.tril(L_dense.to(device=A_dense.device, dtype=torch.float64).clone())
        n = L.shape[0]
        diag_idx = torch.arange(n, device=L.device)
        L[diag_idx, diag_idx] = L[diag_idx, diag_idx].clamp(min=diag_min)
        left_solved = torch.linalg.solve_triangular(L, A_dense, upper=False)
        A_pre = torch.linalg.solve_triangular(
            L, left_solved.T.contiguous(), upper=False
        ).T
    return 0.5 * (A_pre + A_pre.T)


# ── PCG ───────────────────────────────────────────────────────────────────────
def _apply_L(L, r):
    y = torch.linalg.solve_triangular(L, r.unsqueeze(1), upper=False).squeeze(1)
    z = torch.linalg.solve_triangular(L.T.contiguous(), y.unsqueeze(1), upper=True).squeeze(1)
    return z


def pcg_with_tolerance(A, b, apply_precond, tol, *, warmup_limit=None):
    """Run PCG until the absolute residual reaches ``tol`` or the timeout.

    The absolute residual criterion is intentional:
    ``||r|| < tol``.  No denominator, finite-value, or ``rz`` test is used as
    a solver stopping condition.  Such values may become non-finite during a
    bad run, but the run is allowed to continue until it converges or reaches
    the wall-clock safety limit. Only discarded warm-up calls use warmup_limit.
    """
    x = torch.zeros(len(b), device=b.device, dtype=b.dtype)
    r = b.clone()

    _synchronize_device()
    t0 = time.perf_counter()
    it = 0
    termination_reason = "timeout"

    # Handle an already-solved right-hand side without applying a
    # preconditioner to a zero vector.
    initial_residual = r.norm()
    if tol is not None and initial_residual < tol:
        _synchronize_device()
        return (
            0,
            time.perf_counter() - t0,
            initial_residual.item(),
            True,
            "tolerance_reached",
        )

    z = apply_precond(r)
    p = z.clone()
    rz = r.dot(z)

    while True:
        # This is the only non-convergence exit.  Synchronize periodically so
        # CUDA work is included in the wall-clock limit without forcing a
        # device synchronization on every Krylov iteration.
        if it % PCG_SYNC_INTERVAL == 0:
            _synchronize_device()
        if time.perf_counter() - t0 >= PCG_TIMEOUT_SECONDS:
            termination_reason = "timeout"
            break

        it += 1
        Ap = A @ p
        denominator = p.dot(Ap)
        alpha = rz / denominator
        x = x + alpha * p
        r = r - alpha * Ap
        res_norm = r.norm()
        if tol is not None and res_norm < tol:
            termination_reason = "tolerance_reached"
            break
        if warmup_limit is not None and it >= warmup_limit:
            termination_reason = "warmup_limit"
            break
        z = apply_precond(r)
        rz_new = r.dot(z)
        p = z + (rz_new / rz) * p
        rz = rz_new

    _synchronize_device()
    solve_time = time.perf_counter() - t0
    residual = r.norm().item()
    return it, solve_time, residual, termination_reason == "tolerance_reached", termination_reason
