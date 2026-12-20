"""Build the three submission datasets from indexed repository sources."""
import csv
import random
import zipfile

import torch

from config import HERE, SETTINGS, staging_directory

ROOT = HERE.parent


def seen_indices(cfg):
    """Preserve the 70/30 training selection and the original submission order."""
    with (ROOT / "catalog/samples.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["demo_split"] == "seen"]
    rows.sort(key=lambda r: int(r["demo_sample_id"]))
    if ([int(r["demo_sample_id"]) for r in rows] != list(range(cfg["count"]))
            or any(r["source"] != cfg["seen_source"] for r in rows)):
        raise ValueError("Training sample links in catalog/samples.csv are inconsistent")
    return [(int(r["source_index"]), int(r["free_dofs"])) for r in rows]


def free_dofs(sample):
    return 6 * sample[0].free_nodes.numel()


def smallest_indices(samples, count):
    """Rank by free DOFs, breaking ties by source index."""
    return sorted(range(len(samples)), key=lambda i: (free_dofs(samples[i]), i))[:count]


def prepare_cases():
    cfg, datasets = SETTINGS["sampling"], SETTINGS["datasets"]
    for source in (cfg["seen_source"], cfg["iid_source"], *cfg["held_out_sources"]):
        if not (ROOT / source).is_file():
            raise FileNotFoundError(
                f"Missing repository source {ROOT / source}. "
                "To evaluate the packaged datasets, run run_pipeline.py."
            )
    count = cfg["count"]
    torch.set_num_threads(SETTINGS["cpu_threads"])
    with staging_directory(HERE) as stage:
        links = seen_indices(cfg)
        seen = HERE / datasets["seen"]
        if not seen.is_file():
            seen = stage / datasets["seen"]
            seen.parent.mkdir(parents=True, exist_ok=True)
            pool = torch.load(ROOT / cfg["seen_source"], map_location="cpu", weights_only=False)
            torch.save([pool[j] for j, _ in links], seen)
            del pool
        files = {datasets["seen"]: seen}
        index = stage / "data/sample_index.csv"
        index.parent.mkdir(parents=True, exist_ok=True)
        with index.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("split", "sample_id", "source", "source_index", "n_free"))
            original = torch.load(seen, map_location="cpu", weights_only=False)
            if len(original) != count:
                raise ValueError(f"Expected {count} seen samples, found {len(original)}")
            for i, sample in enumerate(original):
                source_index, n_free = links[i]
                if free_dofs(sample) != n_free:
                    raise ValueError(f"Training sample {i} disagrees with catalogue DOFs")
                writer.writerow(("seen", i, cfg["seen_source"], source_index, n_free))
            del original
            for split in ("iid", "held-out"):
                sources = [cfg["iid_source"]] if split == "iid" else cfg["held_out_sources"]
                quota, remainder = divmod(count, len(sources))
                if remainder:
                    raise ValueError(f"{count} samples cannot be split equally among {sources}")
                selected = []
                for source in sources:
                    pool = torch.load(ROOT / source, map_location="cpu", weights_only=False)
                    if len(pool) < quota:
                        raise ValueError(f"{source} has only {len(pool)} samples for quota {quota}")
                    if split == "iid":
                        indices = random.Random(cfg["iid_subset_seed"]).sample(range(len(pool)), quota)
                    else:
                        indices = smallest_indices(pool, quota)
                    for i in indices:
                        sample = pool[i]
                        writer.writerow((split, len(selected), source, i, free_dofs(sample)))
                        selected.append(sample)
                    del pool
                path = stage / datasets[split]
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(selected, path)
                files[datasets[split]] = path
                print(f"{split}: saved {len(selected)} samples", flush=True)
        files["data/sample_index.csv"] = index
        archive = stage / cfg["archive"]
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as out:
            for relative, path in files.items():
                out.write(path, relative)
        files[cfg["archive"]] = archive
        for relative, path in files.items():
            destination = HERE / relative
            if path != destination:
                destination.parent.mkdir(parents=True, exist_ok=True)
                path.replace(destination)
