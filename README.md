# MPStr structural graph data repository

This repository contains 1,650 structural finite-element records from seven source files. It includes 516 shell records and 1,134 frame records. The accompanying benchmark uses 300 of these records. The original source order and stored precision are preserved.

## Extract the datasets

Each of the ten `.pt` files is distributed in a separate ZIP archive under 100 MB (100,000,000 bytes). Each archive contains one file with the same base name. For example, `all_data.zip` restores `all_data.pt` in the same directory.

From the repository root, use Python 3.10 or later to restore the files and verify their SHA-256 digests. Both commands use the standard library.

```sh
python repository.py extract
python repository.py verify
```

The extraction command checks every restored file before placing it beside its archive. It skips matching files and stops if an existing file differs. Allow approximately 1.5 GB of free space. The two largest archives use ZIP-LZMA compression. Use the Python command above if your file manager cannot extract them.

| Location | Archives | Contents |
|---|---:|---|
| `data_set/cross_typology_data/` | 1 | `all_data.zip` |
| `data_set/frame_variation_data/` | 5 | One `*_samples.zip` file per frame group |
| `data_set/` | 1 | `iid_data.zip` |
| `computational_sample/data/` | 3 | `seen_data.zip`, `iid.zip` and `held-out.zip` |

The three benchmark files contain 300 samples drawn from the seven source files. The catalogue counts each source record once. Model weights remain in `models/` as separate `.pth` files.

You can run `python repository.py verify` before extraction to check the archived data directly. Extract the files before loading tensors, running the benchmark or using `verify --deep`. Git ignores the restored `.pt` files in the dataset and benchmark directories.

Open [index.html](index.html) in a browser to explore the catalogue. Select a source group or structure type, search by sample ID, and drag the geometry to rotate it. Orange squares indicate fixed nodes. The viewer works offline.

## Data inventory

| Group | Records | Shells | Frames | Free DOFs per record | In benchmark | Passed IC(0) in benchmark |
|---|---:|---:|---:|---:|---:|---:|
| Training (`seen`) | 650 | 280 | 370 | 144–858 | 100 | 99 |
| IID (`iid`) | 500 | 236 | 264 | 144–858 | 100 | 98 |
| Base frames (`base`) | 100 | 0 | 100 | 384–3,630 | 0 | — |
| Braced frames (`braced`) | 100 | 0 | 100 | 192–4,380 | 25 | 16 |
| High-rise frames (`high_rise`) | 100 | 0 | 100 | 672–2,016 | 25 | 25 |
| Irregular frames (`irregularity`) | 100 | 0 | 100 | 192–5,868 | 25 | 25 |
| Vertically irregular frames (`vertical_irregularity`) | 100 | 0 | 100 | 120–4,380 | 25 | 25 |
| **Total** | **1,650** | **516** | **1,134** | **120–5,868** | **300** | **288** |

The [cross-typology data](data_set/cross_typology_data/) comprise 650 training records across shells and frames. The [frame variation data](data_set/frame_variation_data/) comprise 500 frame records across five groups. The last four groups form the held-out source pool of 400 records. The additional 100 base frames belong to the same generation run and are indexed separately. The catalogue includes the complete input pools before any IC(0) screening. Counts describe records. Augmented samples may share a parent geometry or configuration.

## Files and provenance

| Path | Contents |
|---|---|
| [catalog/sources.csv](catalog/sources.csv) | Source paths, SHA-256 digests, byte sizes, group counts and DOF ranges |
| [catalog/samples.csv](catalog/samples.csv) | One row per source record with geometry statistics, storage layout and benchmark links |
| [catalog/metadata.jsonl](catalog/metadata.jsonl) | Original metadata keyed by catalogue ID, with tensors and tuples represented as JSON arrays |
| [catalog/geometry.js](catalog/geometry.js) | Offline preview geometry with coordinates rounded to five decimal places |
| `data_set/cross_typology_data/all_data.pt` | Cross-typology data with shell and frame training records |
| `data_set/iid_data.pt` | Published IID source, including all 500 selected records |
| `data_set/frame_variation_data/*_samples.pt` | Frame variation data with 100 records per group |
| [computational_sample/](computational_sample/) | Runnable supplementary example with inputs, FEM code, solver experiments, figures, tables and tests |
| [models/](models/) | Shared CSD-GNN, S-GNN and D-GNN definitions and checkpoints |
| [repository.py](repository.py) | Dataset extraction, catalogue access, array export and integrity checks |
| [build_catalog.py](build_catalog.py) | Regenerates the five catalogue files from the supplied data and benchmark links |
| [SHA256SUMS](SHA256SUMS) | Checksums for the extracted dataset, catalogue, code, documentation, models and benchmark files |

The seven source PT files are byte-for-byte copies of the MPStr originals. The [IID manifest](data_set/iid_data_manifest.json) records seed 20261118 and a selection of 500 records from 638 eligible non-base entries in a generated pool of 664. The published sample path is relative to this repository. The generator and intermediate pool paths refer to the original MPStr project. The [IID index](data_set/iid_data_sample_index.csv) retains the pool positions. The [frame generation report](data_set/frame_variation_data/generation_report.json) records seed 42, configuration parameters, the five groups and section perturbations.

## Reading the data

Run these commands from the repository root once the ten `.pt` files are in place. Python 3.10 or later is sufficient for the summary and basic integrity check.

```sh
python repository.py summary
python repository.py verify
```

For PyTorch access, use the environment specified in [computational_sample/README.md](computational_sample/README.md). Run the installation steps in `computational_sample/`, then return to the repository root. The data reader loads one source file at a time on the CPU and uses the bundled graph class. Only load trusted PT files because they contain Python objects.

```python
from repository import records, get_sample, free_displacement, iter_samples

index = records()
sample = get_sample("seen-0028")
graph, rhs, u, L, metadata = sample
u_free = free_displacement(sample)
print(graph.pos.shape, graph.edge_index.shape, u_free.shape)

for row, sample in iter_samples("braced"):
    print(row["id"], row["free_dofs"])
```

Use `iter_samples()` to stream all groups. Catalogue fields returned by `records()` are CSV strings. The sample ID consists of the source group and the four-digit zero-based position within its file. For example, `seen-0028` is training record 28 and submission sample 0 of the seen split. The pair `(source, source_index)` links directly to the original file. The pair `(demo_split, demo_sample_id)` identifies the matching benchmark rows. Empty benchmark fields mean the case was outside the submission subset.

### Record layout

Each PT file contains a sequence of five-element records. Let `N` be the node count, `E` the number of stored edges and `F` the number of free nodes. Each node has six degrees of freedom.

| Field | Interpretation |
|---|---|
| `graph` | Structural graph with `pos[N,3]`, `edge_index[2,E]`, zero-based `fixed_nodes` and `free_nodes`, member and material attributes, and source-dependent auxiliary fields |
| `rhs` | Nodal right-hand side of shape `[N,6]` |
| `u` | Stored displacement vector of length `6F` in training and IID files, or `6N` in the five frame files |
| `L` | Stored sparse lower-triangular factor label in COO format with shape `[6F,6F]` |
| `metadata` | Source configuration, augmentation history and group-specific information |

Training and frame files store the right-hand side, displacement and factor in float32. The IID file stores these tensors in float64. The function `free_displacement(sample)` returns a tensor of shape `[F,6]` in the order given by `graph.free_nodes`. Use the original PT files for numerical work. The geometry preview is rounded for display.

### Interpreting stored labels

The [label diagnostics](catalog/label_diagnostics.csv) report the relative residual `‖L(Lᵀu_free) − f_free‖₂ / ‖f_free‖₂` for every record. The calculation uses the archived factor, displacement and right-hand side in free-node order, with products evaluated in float64. It tests whether these three saved quantities can be used together directly. It does not establish the cause of a discrepancy.

All 1,150 training and IID records have residuals below 0.00022. In the five frame groups, 203 of 500 records exceed 0.1. They comprise 3 base, 91 braced, 94 high-rise, 7 irregular and 8 vertically irregular records. The value 0.1 is a descriptive threshold for this check. All records are retained. For numerical evaluation, reassemble the reduced stiffness matrix from the graph and load, as the [benchmark code](computational_sample/Scr/expriments/experiment.py) does. Verify any reference solution against that system before using it for supervised learning. These diagnostics are independent of the IC(0) screen and the measured PCG residuals.

### Array export and verification

```sh
python repository.py export seen-0028 seen-0028.npz
python repository.py verify --deep
python build_catalog.py rebuilt_catalog
```

Export creates a new NumPy archive containing tensor attributes of the graph, `rhs`, `displacement`, `displacement_free`, `factor_indices`, `factor_values`, `factor_shape`, `id` and `metadata_json`. It can be opened with `numpy.load("seen-0028.npz", allow_pickle=False)`. The COO indices have shape `[2, nnz]`. The source PT files retain the complete graph objects.

Basic verification reads each PT file from disk or, if absent, from its matching ZIP. It checks SHA-256 digests, catalogue ordering, source indices and benchmark links. Deep verification also checks connectivity bounds, the fixed and free node partition, vector and factor dimensions, finite values, lower-triangular structure, metadata and all 300 submission records against their source tensors. The catalogue builder requires a new destination directory.

## Reproducing the supplementary example

The [submission guide](computational_sample/README.md) describes all seven preconditioners, the five stopping tolerances, figure generation and the GPU timing protocol. To verify the reference package and run the regression tests, use the following commands from the repository root.

```sh
python computational_sample/run_pipeline.py verify
python computational_sample/run_pipeline.py test
```

The packaged benchmark retains 70 shells and 30 frames from training, 100 IID cases and 25 cases from each held-out group. The [sample mapping](computational_sample/data/sample_index.csv) fixes their identities. The tables and figures in `computational_sample/` cover the reference subset only. The timing measurements predate the current warm-up and clock-control options. To run a new comparison without overwriting the reference files, use `python run_pipeline.py --output-root reproduction` from inside `computational_sample/`. The default experimental input remains 100 samples per split. The `prepare` step is unnecessary for the supplied files. All catalogue source paths are relative to the repository root. Checkpoint paths in the experiment settings are relative to `computational_sample/`.

The copy includes a reconciled reference checksum manifest and subset description. Duplicate archives, dated copies of the same data, intermediate caches and Python bytecode are excluded.
