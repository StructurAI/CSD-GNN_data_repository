"""Check the distributed inputs, weights and reference results using standard Python."""
import csv
import hashlib
import itertools
import json
import math
from collections import Counter

from config import HERE


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_split(split, folder, index, hashes):
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    settings = run["settings"]
    if (run["dataset"] != settings["datasets"][split]
            or hashes[run["dataset"]] != run["dataset_sha256"]):
        raise ValueError(f"{split}: input checksum differs from the recorded run")
    screen = read_rows(folder / "boolean_ic0_screen.csv")
    cases = {r["sample_id"]: r["n_free"] for r in index if r["split"] == split}
    screened = {r["sample_id"]: r["n_free"] for r in screen}
    if (run["split"] != split or len(cases) != run["sample_count"]
            or len(screen) != len(cases) or screened != cases
            or any(r["split"] != split or r["status"] not in {"passed", "failed"} for r in screen)):
        raise ValueError(f"{split}: screening records disagree with the sample index")

    passed = {r["sample_id"] for r in screen if r["status"] == "passed"}
    if len(passed) != run["eligible_count"]:
        raise ValueError(f"{split}: inconsistent eligible count")
    methods = settings["methods"]
    learned = set(settings["models"]).intersection(methods)
    expected_inference = {
        name: {"input_samples": len(passed), "output_factors": len(passed)}
        for name in learned if passed
    }
    if run["gnn_inference"] != expected_inference:
        raise ValueError(f"{split}: incorrect inference cohort")

    cond = read_rows(folder / "conditioning.csv")
    cg = read_rows(folder / "cg.csv")
    for rows, expected, has_tolerance in (
        (cond, itertools.product(passed, methods), False),
        (cg, itertools.product(passed, methods, settings["tolerances"]), True),
    ):
        keys = []
        for r in rows:
            sid, method = r["sample_id"], r["method"]
            if r["split"] != split or r["n_free"] != cases[sid]:
                raise ValueError(f"{split}/{sid}: inconsistent case identity")
            if method in learned and (r["gnn_batch"], r["gnn_batch_samples"]) != ("1", str(len(passed))):
                raise ValueError(f"{split}/{sid}: unexpected inference batch")
            key = (sid, method, float(r["tol"])) if has_tolerance else (sid, method)
            keys.append(key)
        if Counter(keys) != Counter(expected):
            raise ValueError(f"{split}: missing, extra or duplicate result rows")

    components = run["timing_protocol"]["wall_clock_run_time_components"]
    for r in cond:
        if r["method"] == "amg" and r["status"] == "operator_only":
            continue
        if r["status"] != "ok" or not (float(r["lambda_min"]) > 0
                and math.isfinite(float(r["condition_number"])) and float(r["condition_number"]) >= 1):
            raise ValueError(f"{split}: invalid conditioning result")
    for r in cg:
        if r["status"] != "tolerance_reached" or r["converged"] != "True":
            raise ValueError(f"{split}: expected a converged reference solve")
        if not 0 <= float(r["residual"]) < float(r["tol"]):
            raise ValueError(f"{split}: residual exceeds its stopping tolerance")
        total = sum(float(r[c]) for c in components)
        if not math.isclose(total, float(r["wall_clock_run_time"]), rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError(f"{split}: inconsistent wall-clock timing components")
    print(f"{split}: {len(passed)}/{len(cases)} passed, {len(cond)} conditioning rows, {len(cg)} solves")


def verify_reference():
    hashes = {}
    for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        digest = hashlib.sha256()
        with (HERE / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        hashes[name] = expected
    settings = json.loads((HERE / "setting.json").read_text(encoding="utf-8"))
    index = read_rows(HERE / "data" / "sample_index.csv")
    for split in settings["datasets"]:
        verify_split(split, HERE / settings["output_dir"] / split, index, hashes)
    print("Reference integrity checks passed.")
