"""FP64 condition-number and PCG experiments on the packaged FEM cases."""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import math
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch

from config import HERE, SETTINGS as cfg, TIMING, staging_directory
from . import kernels as k
from .gpu_protocol import gpu_session
from Scr.computational_module.training_tools.flat_graph_processor import clear_flat_conversion_cache_inplace

COMPONENTS = (
    "matrix_preparation_time_s",
    "graph_preparation_time_s",
    "setup_or_forward_time_s",
    "output_staging_time_s",
    "factor_materialization_time_s",
    "cg_time_s",
)
IDENTITY = (
    "split",
    "sample_id",
    "n_free",
    "method",
    "label",
    "batch",
    "batch_samples",
    "gnn_batch",
    "gnn_batch_samples",
)
AMG = {"amg", "block_amg", "near_nullspace_amg"}


def timed(function, *args, **kwargs):
    k._synchronize_device()
    start = time.perf_counter()
    result = function(*args, **kwargs)
    k._synchronize_device()
    return result, time.perf_counter() - start


def load_models():
    models = {}
    for name, spec in cfg["models"].items():
        if name not in cfg["methods"]:
            continue
        module = importlib.import_module(spec["module"])
        model = getattr(module, spec["constructor"])(**spec["kwargs"]).double()
        checkpoint = torch.load(
            HERE / spec["checkpoint"], map_location="cpu", weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        models[name] = dict(
            label=name,
            model=model.to(k.DEVICE).eval(),
            module=module,
            flat_graph_model=spec["flat_graph_model"],
            force_dynamic_coarse=False,
            batch_builder=getattr(
                module,
                "build_structural_batch",
                k._default_batch_graph_builder,
            ),
        )
    return models


@dataclass
class Operator:
    factor: torch.Tensor | None = None
    diagonal_inverse: torch.Tensor | None = None
    permutation: torch.Tensor | None = None
    cycle: object = None

    def apply(self, rhs):
        if self.diagonal_inverse is not None:
            return rhs * self.diagonal_inverse
        if self.permutation is not None:
            return k._apply_permuted_L(self.factor, self.permutation, rhs)
        if self.factor is not None:
            return k._apply_L(self.factor, rhs)
        return self.cycle(rhs) if self.cycle is not None else rhs

    def condition(self, matrix):
        matrix = matrix.cpu()
        if self.diagonal_inverse is not None:
            matrix = k.build_jacobi_preconditioned_matrix(
                matrix, self.diagonal_inverse.cpu()
            )
        if self.factor is not None:
            if self.permutation is not None:
                p = self.permutation.cpu()
                matrix = matrix.index_select(0, p).index_select(1, p)
            matrix = k.build_L_preconditioned_matrix(
                matrix, self.factor.cpu(), cfg["gnn_diagonal_floor"]
            )
        return k.compute_exact_condition_metrics(
            matrix, cfg["condition_eigenvalue_floor"]
        )


def classical(method, matrix, graph):
    if method in AMG:
        if method == "amg":
            return Operator(cycle=k.build_amg_preconditioner(matrix))
        mode = "block" if method == "block_amg" else "near_nullspace"
        cycle, _ = k.build_structural_amg_preconditioner(matrix, graph, mode=mode)
        return Operator(cycle=cycle)
    level = int(method[-1])
    if level not in (1, 2, 3):
        raise ValueError(f"Unsupported method {method}")
    p = None
    if method == f"ic{level}":
        factor = k.compute_incomplete_cholesky_level(
            matrix,
            level,
            pivot_tol=cfg["ic_pivot_tol"],
            diagonal_shift_rel=cfg["ic_diagonal_shift_relative"],
        )
    elif method == f"boolean_ic{level}":
        factor = k.compute_boolean_incomplete_cholesky_level(
            matrix, level, pivot_tol=cfg["ic_pivot_tol"]
        )
    elif method == f"reorder_ic{level}":
        factor, p, _ = k._compute_reordered_ic_level(matrix, level)
        p = torch.as_tensor(p, dtype=torch.long, device=k.DEVICE)
    else:
        raise ValueError(f"Unsupported method {method}")
    return Operator(factor=torch.tensor(factor, device=k.DEVICE))


def materialize(sparse, matrix):
    cap = matrix.diagonal().clamp_min(cfg["cap_diagonal_input_floor"]).sqrt()
    factor, stats = k.stabilize_lower_triangular_factor(
        sparse.to(k.DEVICE).coalesce().to_dense(), cfg["gnn_diagonal_floor"], cap
    )
    return Operator(factor=factor), stats


def record_method(base, op, matrix, rhs, costs, cap, writers):
    cond, cg = writers
    if op.cycle is None:
        try:
            lo, hi, condition = op.condition(matrix)
            cond.writerow(
                dict(
                    base,
                    lambda_min=lo,
                    lambda_max=hi,
                    condition_number=condition,
                    status="ok" if np.isfinite(condition) else "nonpositive_spectrum",
                    **cap,
                )
            )
        except (RuntimeError, ValueError) as exc:
            cond.writerow(
                dict(base, status="conditioning_error", error=str(exc), **cap)
            )
    else:
        cond.writerow(dict(base, status="operator_only"))
    for tol in cfg["tolerances"]:
        try:
            outcome, elapsed = timed(k.pcg_with_tolerance, matrix, rhs, op.apply, tol)
            iters, internal, residual, converged, reason = outcome
            stages = dict(costs, cg_time_s=elapsed)
            total = sum(stages[c] for c in TIMING["wall_clock_run_time_components"])
            cg.writerow(
                dict(
                    base,
                    tol=tol,
                    iters=iters,
                    residual=residual,
                    converged=converged,
                    status=reason,
                    internal_solve_time_s=internal,
                    **stages,
                    elapsed_to_stop_s=total,
                    wall_clock_run_time=total if converged else None,
                )
            )
        except (RuntimeError, ValueError) as exc:
            cg.writerow(dict(base, tol=tol, status="solve_error", error=str(exc)))


def assemble_case(entry, split, timings=None):
    assembled = k.assemble_batch_system(
        [entry], timing_callback=None if timings is None else timings.update,
        retain_batch_graph=False, retain_regularized_sparse=False,
    )
    if assembled is None or len(assembled[0]) != 1:
        raise RuntimeError(f"[{split}] failed to assemble sample {entry[0]}")
    return assembled[2], assembled[5]


def screen_cases(entries, split, audit):
    eligible = []
    for entry in entries:
        matrix, _ = assemble_case(entry, split)
        try:
            k.compute_boolean_incomplete_cholesky_level(
                matrix, level=0, strict=True, pivot_tol=cfg["ic_pivot_tol"]
            )
        except np.linalg.LinAlgError as exc:
            audit.writerow((split, entry[0], len(matrix), "failed", str(exc)))
        else:
            audit.writerow((split, entry[0], len(matrix), "passed", ""))
            eligible.append(entry)
    return eligible


def ordered_candidates(candidates, offset):
    items = list(candidates.items())
    if items and TIMING["rotate_method_order"]:
        offset %= len(items)
        items = items[offset:] + items[:offset]
    return items


def run_case(entry, predictions, writers, split, *, ordinal=0, warmup=None):
    sid, _, sample = entry
    timings = {}
    matrix, rhs = assemble_case(entry, split, timings)
    for method, label in ordered_candidates(cfg["methods"], ordinal):
        base = dict(
            split=split,
            sample_id=sid,
            n_free=len(matrix),
            method=method,
            label=label,
            batch=sid + 1,
            batch_samples=1,
            gnn_batch=1 if method in predictions else None,
            gnn_batch_samples=predictions[method]["batch_samples"]
            if method in predictions
            else None,
        )
        costs = dict.fromkeys(COMPONENTS, 0.0)
        costs["matrix_preparation_time_s"] = timings["assemble_batch_wall_time_s"]
        cap = {}
        try:
            if method in predictions:
                pred = predictions[method]
                costs["graph_preparation_time_s"] = (
                    pred["graph_prep_time"] / pred["batch_samples"]
                )
                costs["setup_or_forward_time_s"] = (
                    pred["model_forward_time"] / pred["batch_samples"]
                )
                costs["output_staging_time_s"] = (
                    pred["output_staging_time"] / pred["batch_samples"]
                )
                (op, stats), costs["factor_materialization_time_s"] = timed(
                    materialize, pred["factors"].pop(sid), matrix
                )
                cap = {
                    name: stats[name]
                    for name in ("diagonal_capped_count", "diagonal_clamped_count")
                }
            elif method == "jacobi":
                diag_inv, costs["setup_or_forward_time_s"] = timed(
                    lambda: 1 / (matrix.diagonal() + cfg["jacobi_diagonal_shift"])
                )
                op = Operator(diagonal_inverse=diag_inv)
            elif method == "gauss_seidel":
                factor, costs["setup_or_forward_time_s"] = timed(
                    k.compute_symmetric_gauss_seidel_factor, matrix, cfg["gs_diagonal_floor"]
                )
                op = Operator(factor=factor)
            elif method == "incomplete_cholesky":
                ic0, costs["setup_or_forward_time_s"] = timed(
                    k.compute_ic0,
                    matrix,
                    strict=True,
                    pivot_tol=cfg["ic_pivot_tol"],
                )
                factor, costs["factor_materialization_time_s"] = timed(
                    torch.tensor, ic0, device=k.DEVICE
                )
                op = Operator(factor=factor)
                del factor, ic0
            elif method == "unpreconditioned":
                op = Operator()
            else:
                op, costs["setup_or_forward_time_s"] = timed(
                    classical, method, matrix, sample[0]
                )
        except (
            ValueError,
            RuntimeError,
            ImportError,
            np.linalg.LinAlgError,
        ) as exc:
            if warmup is not None:
                raise RuntimeError(f"{split}/{sid}/{method}: warm-up setup failed") from exc
            status = "setup_error"
            writers[0].writerow(dict(base, status=status, error=str(exc)))
            for tol in cfg["tolerances"]:
                writers[1].writerow(
                    dict(base, tol=tol, status=status, error=str(exc))
                )
            continue
        if warmup is not None:
            iters, _, residual, _, reason = k.pcg_with_tolerance(
                matrix, rhs, op.apply, min(cfg["tolerances"]),
                warmup_limit=TIMING["warmup_pcg_iterations"],
            )
            if reason == "timeout" or not math.isfinite(residual):
                raise RuntimeError(f"{split}/{sid}/{method}: invalid warm-up solve")
            warmup[method].append(iters)
        else:
            record_method(base, op, matrix, rhs, costs, cap, writers)
        del op
    if warmup is None:
        print(f"[{split}] sample_id={sid} complete ({len(matrix)} free DOFs)", flush=True)


def predict_all(entries, models, split, *, warmup=False):
    predictions = {}
    if not entries:
        return predictions
    sample_ids = {sid for sid, _, _ in entries}
    for name, model in ordered_candidates(models, list(cfg["datasets"]).index(split)):
        predictions[name] = k.run_batched_model_inference(model, entries)
        factors = predictions[name]["factors"]
        if factors.keys() != sample_ids:
            raise RuntimeError(f"[{split}] {name} returned incomplete sample factors")
        phase = "warm-up" if warmup else "measured"
        print(f"[{split}] {name}: {phase} forward, {len(entries)} inputs, {len(factors)} factors", flush=True)
        if model["flat_graph_model"]:
            for _, _, sample in entries:
                clear_flat_conversion_cache_inplace(sample[0])
        k._cleanup_runtime_state()
    return predictions


def warm_up(entries, models, split):
    """Exercise all enabled paths on the same systems, without recording results."""
    if k.DEVICE.type != "cuda" or not entries:
        return {"status": "cpu" if k.DEVICE.type != "cuda" else "empty"}
    seconds = TIMING["gpu_warmup_seconds"]
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("gpu_warmup_seconds must be finite and non-negative")
    for key in ("warmup_cases", "warmup_pcg_iterations"):
        if type(TIMING[key]) is not int or TIMING[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    print(f"[{split}] Untimed FP64 and workload warm-up", flush=True)
    if seconds:
        matrix = torch.eye(2048, device=k.DEVICE, dtype=torch.float64)
        result = torch.empty_like(matrix)
        k._synchronize_device()
        start = time.perf_counter()
        while time.perf_counter() - start < seconds:
            for _ in range(4):
                torch.mm(matrix, matrix, out=result)
            k._synchronize_device()
        seconds = time.perf_counter() - start
        del matrix, result

    # Use the actual inference batch shape. Discard its factors and rerun from
    # graph preparation for measurement. No scores, screening or CSV writes.
    predictions = predict_all(entries, models, split, warmup=True)
    ranked = sorted(entries, key=k._entry_free_dofs)
    count = min(TIMING["warmup_cases"], len(ranked))
    selected = [ranked[(2*i + 1) * len(ranked) // (2*count)] for i in range(count)]
    iterations = {method: [] for method in cfg["methods"]}
    for i, entry in enumerate(selected):
        run_case(entry, predictions, None, split, ordinal=i, warmup=iterations)
    del predictions
    k._cleanup_runtime_state()
    k._synchronize_device()
    return dict(status="complete", gemm_seconds=seconds, forward_inputs=len(entries),
                forward_methods=list(models), sample_ids=[e[0] for e in selected],
                pcg_iterations=iterations)


def csv_writer(stack, directory, filename, columns):
    stream = stack.enter_context(
        (directory / filename).open("w", encoding="utf-8", newline="")
    )
    writer = csv.DictWriter(stream, fieldnames=IDENTITY + columns)
    writer.writeheader()
    return writer


@torch.no_grad()
def run_split(split, output_root=HERE, *, gpu_clock_mhz=None):
    if cfg["dtype"] != "float64" or TIMING["clock"] != "perf_counter":
        raise ValueError("This protocol implements float64 with the perf_counter clock")
    components = TIMING["wall_clock_run_time_components"]
    if (
        not components
        or len(set(components)) != len(components)
        or set(components) - set(COMPONENTS)
        or TIMING["batch_allocation"] != "equal_per_forward_input"
    ):
        raise ValueError("Invalid timing configuration")
    if TIMING["pcg_sync_interval_iterations"] < 1:
        raise ValueError("PCG synchronization interval must be positive")
    if (
        not cfg["tolerances"]
        or min(cfg["tolerances"]) <= 0
        or cfg["pcg_timeout_seconds"] <= 0
    ):
        raise ValueError("PCG requires positive tolerances and timeout")
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_default_dtype(torch.float64)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if k.DEVICE.type == "cuda" and not TIMING["synchronize_cuda"]:
        raise ValueError("CUDA benchmark timings require synchronization")
    if gpu_clock_mhz is None:
        gpu_clock_mhz = TIMING["gpu_clock_mhz"]
    dataset = HERE / cfg["datasets"][split]
    print(f"[{split}] {dataset} on {k.DEVICE}", flush=True)
    cases = torch.load(dataset, map_location="cpu", weights_only=False)
    if len(cases) != cfg["sampling"]["count"]:
        raise ValueError(f"Unexpected number of samples in {dataset}: {len(cases)}")
    entries = [(i, i, case) for i, case in enumerate(cases)]
    if cfg["sample_filter"] != "strict_boolean_ic0":
        raise ValueError(f"Unsupported sample filter: {cfg['sample_filter']}")
    out = output_root / cfg["output_dir"] / split
    out.mkdir(parents=True, exist_ok=True)
    with staging_directory(out) as stage:
        with ExitStack() as stack:
            gpu_report, trace = stack.enter_context(gpu_session(
                k.DEVICE, gpu_clock_mhz, TIMING["gpu_monitor_interval_s"], stage
            ))
            models = load_models()
            stream = stack.enter_context(
                (stage / "boolean_ic0_screen.csv").open("w", encoding="utf-8", newline="")
            )
            audit = csv.writer(stream)
            audit.writerow(("split", "sample_id", "n_free", "status", "error"))
            eligible = screen_cases(entries, split, audit)
            print(f"[{split}] strict Boolean IC(0): {len(eligible)}/{len(entries)} passed", flush=True)
            if trace:
                trace.phase = "warmup"
            warmup = warm_up(eligible, models, split)
            if trace:
                trace.phase = "inference"
            predictions = predict_all(eligible, models, split)
            inference = {
                name: {"input_samples": pred["batch_samples"], "output_factors": len(pred["factors"])}
                for name, pred in predictions.items()
            }
            cond = csv_writer(
                stack,
                stage,
                "conditioning.csv",
                (
                    "lambda_min",
                    "lambda_max",
                    "condition_number",
                    "diagonal_capped_count",
                    "diagonal_clamped_count",
                    "status",
                    "error",
                ),
            )
            cg = csv_writer(
                stack,
                stage,
                "cg.csv",
                (
                    "tol",
                    "iters",
                    "residual",
                    "converged",
                    "status",
                    "error",
                    "internal_solve_time_s",
                    *COMPONENTS,
                    "elapsed_to_stop_s",
                    "wall_clock_run_time",
                ),
            )
            if trace:
                trace.phase = "solves"
            for i, entry in enumerate(eligible):
                run_case(entry, predictions, (cond, cg), split, ordinal=i)
        manifest = dict(
            split=split,
            dataset=cfg["datasets"][split],
            sample_count=len(cases),
            eligible_count=len(eligible),
            settings=cfg,
            timing_protocol=dict(TIMING, gpu_clock_mhz=gpu_clock_mhz),
            gpu_protocol=gpu_report,
            warmup=warmup,
            measured_forward_order=list(predictions),
            gnn_inference=inference,
            device=str(k.DEVICE),
            torch_version=str(torch.__version__),
            dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
        )
        (stage / "run.json").write_text(json.dumps(manifest, indent=2))
        for path in stage.iterdir():
            path.replace(out / path.name)


def run_experiments(splits, output_root=HERE, *, gpu_clock_mhz=None):
    for split in splits:
        run_split(split, output_root, gpu_clock_mhz=gpu_clock_mhz)
        k._cleanup_runtime_state()
