"""Rebuild catalogue derivatives in a new directory without modifying the archive."""
import argparse
import csv
from pathlib import Path
from repository import SOURCES, ROOT, scan, as_json, digest, free_displacement


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stored_label_residual(sample):
    """Apply the stored factor label to the stored displacement, using FP64 arithmetic."""
    graph, rhs, _, factor, _ = sample
    f = rhs[graph.free_nodes.flatten()].double().reshape(-1, 1)
    u = free_displacement(sample).double().reshape(-1, 1)
    L = factor.double()
    return float((L @ (L.T @ u) - f).norm() / f.norm())


def build(dest):
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    residuals = []
    with (dest / "metadata.jsonl").open("x", encoding="utf-8", newline="\n") as meta, \
         (dest / "geometry.js").open("x", encoding="utf-8", newline="\n") as geo:
        geo.write("const samples = [\n")
        for row, sample in scan():
            rows.append(row)
            residuals.append(dict(id=row["id"], group=row["group"],
                                  stored_label_relative_residual=stored_label_residual(sample)))
            if row["source_index"] == 0:
                print("Reading", row["source"], flush=True)
            meta.write(as_json({"id": row["id"], "metadata": sample[4]}) + "\n")
            graph = sample[0]
            preview = dict(row,
                           xyz=[round(x, 5) for x in graph.pos.flatten().tolist()],
                           ij=graph.edge_index.T.flatten().tolist(),
                           fixed=graph.fixed_nodes.flatten().tolist())
            geo.write(as_json(preview) + ",\n")
        geo.write("];\n")
    write_rows(dest / "samples.csv", rows)
    write_rows(dest / "label_diagnostics.csv", residuals)
    summary = []
    for group, (split, source, _) in SOURCES.items():
        part = [r for r in rows if r["group"] == group]
        dofs = [r["free_dofs"] for r in part]
        summary.append(dict(group=group, split=split, samples=len(part),
                            shells=sum(r["family"] == "Shell" for r in part),
                            frames=sum(r["family"] == "Frame" for r in part),
                            demo_samples=sum(bool(r["demo_split"]) for r in part),
                            demo_passed=sum(r["demo_ic0_status"] == "passed" for r in part),
                            min_free_dofs=min(dofs), max_free_dofs=max(dofs),
                            source=source, bytes=(ROOT/source).stat().st_size,
                            sha256=digest(ROOT/source)))
    write_rows(dest / "sources.csv", summary)
    print(f"Validated and indexed {len(rows)} samples.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    build(parser.parse_args().output_dir)
