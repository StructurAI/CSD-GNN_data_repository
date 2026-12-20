"""Read, export and validate the MPStr structural sample archive.

Summary and checksum verification use only the Python standard library.
Only deserialize trusted PyTorch files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "computational_sample"
CAT = ROOT / "catalog"
DATA = "data_set"
SOURCES = {
    "seen": ("seen", f"{DATA}/cross_typology_data/all_data.pt", 650),
    "iid": ("iid", f"{DATA}/iid_data.pt", 500),
    **{name: ("base" if name == "base" else "held-out",
              f"{DATA}/frame_variation_data/{name}_samples.pt", 100)
       for name in ("base", "braced", "high_rise", "irregularity", "vertical_irregularity")},
}
SUBSETS = {"seen": "seen_data.pt", "iid": "iid.pt", "held-out": "held-out.pt"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def records():
    """Return all catalogue entries as dictionaries of strings in source order."""
    return table(CAT / "samples.csv")


def read_pt(path):
    import torch
    if str(DEMO) not in sys.path:
        sys.path.insert(0, str(DEMO))
    return torch.load(path, weights_only=False, map_location="cpu")


def iter_samples(group=None):
    """Yield (catalogue row, original five-tuple). Load one source at a time."""
    rows = records()
    for key, (_, path, size) in SOURCES.items():
        if group is not None and key != group:
            continue
        data = read_pt(ROOT / path)
        check(len(data) == size, f"Unexpected count in {path}")
        for row in rows:
            if row["group"] == key:
                yield row, data[int(row["source_index"])]
        del data
    if group is not None and group not in SOURCES:
        raise KeyError(group)


def get_sample(uid):
    """Return an original (graph, nodal_rhs, displacement, sparse_label, metadata)."""
    for row in records():
        if row["id"] == uid:
            return read_pt(ROOT / row["source"])[int(row["source_index"])]
    raise KeyError(uid)


def free_displacement(sample):
    """Return a [number of free nodes, 6] tensor in graph.free_nodes order."""
    g, _, u, _, _ = sample
    v = u.reshape(-1, 6)
    if len(v) == len(g.pos):
        return v[g.free_nodes.reshape(-1)]
    check(len(v) == g.free_nodes.numel(), "Unrecognised displacement layout")
    return v


def as_json(obj):
    def encode(x):
        if hasattr(x, "tolist"):
            return x.tolist()
        raise TypeError(type(x).__name__)
    return json.dumps(obj, default=encode, allow_nan=False, separators=(",", ":"))


def export_npz(uid, out):
    import numpy as np
    import torch
    check(out.suffix.lower() == ".npz", "Choose a new file ending in .npz")
    sample = get_sample(uid)
    g, rhs, u, factor, meta = sample
    factor = factor.coalesce()
    arrays = {key: g[key].detach().numpy() for key in g.keys()
              if isinstance(g[key], torch.Tensor)}
    arrays.update(id=uid, rhs=rhs.numpy(), displacement=u.numpy(),
                  displacement_free=free_displacement(sample).numpy(),
                  factor_indices=factor.indices().numpy(), factor_values=factor.values().numpy(),
                  factor_shape=np.array(factor.shape), metadata_json=as_json(meta))
    with out.open("xb") as f:
        np.savez_compressed(f, **arrays)
    print(f"Exported {uid} to {out}")


def subset_links():
    links = {}
    status = {}
    for split in SUBSETS:
        for row in table(DEMO / "output_data" / split / "boolean_ic0_screen.csv"):
            status[split, row["sample_id"]] = row
    for record in table(DEMO / "data" / "sample_index.csv"):
        key = record["source"], int(record["source_index"])
        screen = status.pop((record["split"], record["sample_id"]))
        check(key not in links and record["n_free"] == screen["n_free"], str(key))
        links[key] = dict(record, status=screen["status"])
    check(not status and len(links) == 300, "Missing or duplicate subset links")
    return links


def describe(group, i, sample, link, pool):
    split, path, _ = SOURCES[group]
    g, rhs, u, factor, meta = sample
    n = len(g.pos)
    free = g.free_nodes.numel()
    return dict(id=f"{group}-{i:04d}", split=split, group=group,
                family="Frame" if meta["paradigm"] == "create_frame" else "Shell",
                source=path, source_index=i, iid_pool_index=pool,
                paradigm=meta["paradigm"], config_idx=meta.get("config_idx", ""),
                augmentation_chain="|".join(meta.get("augmentation_chain") or []),
                nodes=n, edges=g.edge_index.shape[1], fixed_nodes=g.fixed_nodes.numel(),
                free_nodes=free, free_dofs=6 * free, label_dtype=str(u.dtype).split(".")[-1],
                displacement_layout="all" if u.numel() == 6 * n else "free",
                factor_nnz=factor._nnz(), demo_split=link.get("split", ""),
                demo_sample_id=link.get("sample_id", ""), demo_ic0_status=link.get("status", ""))


def equal(a, b):
    import torch
    if isinstance(a, torch.Tensor):
        if a.dtype != b.dtype or a.shape != b.shape or a.layout != b.layout:
            return False
        if a.is_sparse:
            return (equal(a.coalesce().indices(), b.coalesce().indices())
                    and equal(a.coalesce().values(), b.coalesce().values()))
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(v, b[k]) for k, v in a.items())
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def validate(sample, row):
    import torch
    g, rhs, u, factor, _ = sample
    uid, n, d = row["id"], row["nodes"], row["free_dofs"]
    check(g.pos.shape == (n, 3) and g.edge_index.shape[0] == 2, uid + " geometry")
    check(g.edge_index.min() >= 0 and g.edge_index.max() < n, uid + " edge")
    nodes = torch.cat([g.fixed_nodes.flatten(), g.free_nodes.flatten()])
    check(torch.equal(nodes.sort().values, torch.arange(n)), uid + " node sets")
    check(rhs.shape == (n, 6) and u.shape in [(d,), (n * 6,)], uid + " vectors")
    check(rhs.dtype == u.dtype == factor.dtype, uid + " dtype")
    check(factor.is_sparse and factor.shape == (d, d), uid + " factor")
    idx = factor.coalesce().indices()
    check(bool((idx[0] >= idx[1]).all()) and int((idx[0] == idx[1]).sum()) == d,
          uid + " triangular structure")
    for values in (g.pos, rhs, u, factor.coalesce().values()):
        check(torch.isfinite(values).all(), uid + " non-finite values")


def scan():
    """Stream the validated records, including links to every submission sample."""
    import torch
    torch.set_num_threads(2)
    links = subset_links()
    demos = {key: read_pt(DEMO / "data" / name) for key, name in SUBSETS.items()}
    check(all(len(x) == 100 for x in demos.values()), "Invalid demo length")
    pool = table(ROOT / DATA / "iid_data_sample_index.csv")
    selection = json.loads((ROOT / DATA / "iid_data_manifest.json").read_bytes())
    check([int(x["pool_index"]) for x in pool] == selection["selected_pool_indices"],
          "Inconsistent IID pool index")
    for group, (split, path, size) in SOURCES.items():
        samples = read_pt(ROOT / path)
        check(len(samples) == size, f"Wrong count in {path}")
        for i, sample in enumerate(samples):
            link = links.pop((path, i), {})
            row = describe(group, i, sample, link, pool[i]["pool_index"] if group == "iid" else "")
            validate(sample, row)
            if link:
                check(link["split"] == split and int(link["n_free"]) == row["free_dofs"],
                      row["id"] + " subset index")
                other = demos[split][int(link["sample_id"])]
                check(equal(sample[0].to_dict(), other[0].to_dict())
                      and equal(sample[1:], other[1:]), row["id"] + " subset contents")
            yield row, sample
        del samples
    check(not links, "Unmatched demo records")


def check_pt(path, expected, *, extract=False):
    """Validate the restored file or its single-member archive, without overwriting files."""
    if path.is_file():
        check(digest(path) == expected, f"Checksum mismatch for {path}")
        return False
    archive = path.with_suffix(".zip")
    check(archive.is_file(), f"Missing {path.name} and {archive.name}")
    with zipfile.ZipFile(archive) as z:
        check(z.namelist() == [path.name], f"Unexpected contents in {archive}")
        h = hashlib.sha256()
        with z.open(path.name) as src:
            if extract:
                # Publish only a complete, verified file. A second run skips matching inputs.
                with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                    pending = Path(folder) / path.name
                    with pending.open("xb") as out:
                        for chunk in iter(lambda: src.read(2**20), b""):
                            h.update(chunk)
                            out.write(chunk)
                    check(h.hexdigest() == expected, f"Checksum mismatch in {archive}")
                    check(not path.exists(), f"Already exists: {path}")
                    pending.rename(path)
            else:
                for chunk in iter(lambda: src.read(2**20), b""):
                    h.update(chunk)
                check(h.hexdigest() == expected, f"Checksum mismatch in {archive}")
    return extract


def extract_inputs():
    restored = 0
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if not name.endswith(".pt"):
            continue
        path = (ROOT / name).resolve()
        check(path.is_relative_to(ROOT), name)
        if check_pt(path, expected, extract=True):
            print(f"Restored {name}")
            restored += 1
    print(f"Restored {restored} files. Existing matching files were preserved.")


def verify(deep=False):
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    names = set()
    for line in lines:
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        check(path.is_relative_to(ROOT) and name not in names, name)
        if name.endswith(".pt"):
            check(not deep or path.is_file(), "Run 'python repository.py extract' before --deep")
            check_pt(path, expected)
        else:
            check(digest(path) == expected, f"Checksum mismatch for {name}")
        names.add(name)
    index = records()
    links = subset_links()
    expect = [(k, s, p, i) for k, (s, p, n) in SOURCES.items() for i in range(n)]
    check(len(index) == len(expect), "Unexpected catalogue length")
    for row, (group, split, path, i) in zip(index, expect):
        check(path in names and (row["id"], row["group"], row["split"], row["source"],
              row["source_index"]) == (f"{group}-{i:04d}", group, split, path, str(i)), str(i))
        link = links.pop((path, i), {})
        for column, field in (("demo_split", "split"), ("demo_sample_id", "sample_id"),
                              ("demo_ic0_status", "status")):
            check(row[column] == link.get(field, ""), row["id"] + " " + column)
    check(not links, "Unmatched source index")
    print(f"Verified {len(names)} files, {len(index)} catalogue rows and 300 subset links.")
    if deep:
        with (CAT / "metadata.jsonl").open(encoding="utf8") as meta:
            for entry, (row, sample) in zip(index, scan(), strict=True):
                check(entry == {k: str(v) for k, v in row.items()}, row["id"])
                check(json.loads(meta.readline()) == json.loads(as_json(
                    {"id": row["id"], "metadata": sample[4]})), row["id"] + " metadata")
            check(not meta.read().strip(), "Additional metadata")
        print("Verified graph and label layouts, metadata and all 300 subset samples.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="task", required=True)
    commands.add_parser("extract", help="Restore each PT file from its adjacent ZIP archive")
    commands.add_parser("summary", help="List source groups")
    v = commands.add_parser("verify", help="Verify checksums and sample indices")
    v.add_argument("--deep", action="store_true", help="Also deserialize trusted PT files")
    e = commands.add_parser("export", help="Export one record as NumPy arrays")
    e.add_argument("id", help="Catalogue ID, e.g. seen-0028")
    e.add_argument("output", type=Path, help="New .npz file")
    args = cli.parse_args()
    if args.task == "extract":
        extract_inputs()
    elif args.task == "verify":
        verify(args.deep)
    elif args.task == "export":
        export_npz(args.id, args.output)
    else:
        index = records()
        print(f"{'Group':24s} {'Samples':>8s} {'Shells':>8s} {'Frames':>8s} {'Demo':>8s}")
        for group in [*SOURCES, "Total"]:
            rows = [r for r in index if group in ("Total", r["group"])]
            fam = Counter(r["family"] for r in rows)
            demo = sum(bool(r["demo_split"]) for r in rows)
            print(f"{group:24s} {len(rows):8d} {fam['Shell']:8d} {fam['Frame']:8d} {demo:8d}")


if __name__ == "__main__":
    main()
