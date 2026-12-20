# Graph preconditioners for structural finite-element systems

This supplementary example compares three trained graph neural network preconditioners with Jacobi, symmetric Gauss–Seidel, IC(0) and scalar smoothed-aggregation AMG. It reports the condition number of the preconditioned system, PCG iterations and wall-clock run time on three sets of 100 structures. Each case is identified by its split and zero-based sample ID.

## Reproduce the example

Run `python repository.py extract` from the repository root to restore the three benchmark inputs from the individual ZIP archives in `computational_sample/data/`. See the [dataset instructions](../README.md#extract-the-datasets) for details. Then run the commands below from `computational_sample/`. To check the distributed inputs, weights, figures and reference tables, use Python 3.10 or later. This check uses only the standard library.

```sh
python run_pipeline.py verify
```

For computation, use a Python 3.10 environment. The packaged measurements use Windows x86-64, PyTorch 2.2.0 with CUDA 11.8, and a GeForce RTX 3080 Ti. The commands below select compatible PyTorch and torch-scatter binary wheels, then install the remaining dependencies. See the [PyG binary installation guide](https://pytorch-geometric.readthedocs.io/en/2.5.2/notes/installation.html).

```sh
conda create -n mpstr-example python=3.10 pip
conda activate mpstr-example
python -m pip install --no-deps torch==2.2.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install --no-deps --no-index --find-links https://data.pyg.org/whl/torch-2.2.0+cu118.html torch-scatter==2.1.2
python -m pip install -r requirements.txt
python -m pip check
```

For CPU execution on x86-64, replace `cu118` with `cpu` in both wheel URLs. The scalar AMG baseline uses CUDA. On CPU its rows carry `setup_error`, and the other six methods run normally. For plotting alone, install `numpy==1.26.4 pandas==2.2.3 matplotlib==3.10.0`.

Use `python run_pipeline.py --help` to list tasks and `python run_pipeline.py <task> --help` for task options.

| Task | Command |
|---|---|
| Compare the packaged input distributions before screening | `python run_pipeline.py data-shift` |
| Redraw nine randomly sampled structures per split | `python run_pipeline.py geometry` |
| Check graph batching, reduced stiffness assembly, structural attention precision and D-GNN scaling | `python run_pipeline.py test` |
| Recompute all solver tables and figures, geometry plates and distribution figures | `python run_pipeline.py all --output-root reproduction` |
| Recompute the solver tables and figures for all splits (default) | `python run_pipeline.py --output-root reproduction` |
| Recompute one split | `python run_pipeline.py --split iid --output-root reproduction` |
| Run the numerical experiment only | `python run_pipeline.py experiment --split seen --output-root reproduction` |
| Redraw distributed results from the packaged CSVs | `python run_pipeline.py plot` |
| Redraw a fresh run | `python run_pipeline.py plot --split iid --output-root reproduction` |

The default run uses the packaged inputs. The optional `prepare` command uses the repository catalogue for the training sample indices. With `--output-root reproduction`, solver results go into `reproduction/output_data/<split>/` and `reproduction/figures/<split>/`. Geometry plates go into `reproduction/data/`. Distribution figures go into `reproduction/figures/data_distributions/` and their tables go into `reproduction/output_data/data_shift/`. For `plot`, the output root also selects the existing solver tables. Omitting this option writes into the example directory and replaces outputs for the selected splits. The pipeline processes `seen`, `iid` and `held-out` sequentially.

## Package layout

| Path | Role |
|---|---|
| `run_pipeline.py` | Sole command-line entry point. The pipeline runs the experiment and result plotting in separate processes for each split. |
| `config.py`, `setting.json`, `timing_protocol.json` | Package-relative paths, experiment settings and timing definitions. |
| `Scr/expriments/` | Experiment driver and numerical kernels, result plotting, dataset figures, checkout-only data preparation and the standard-library reference verifier. These modules are called by `run_pipeline.py`. |
| `Scr/computational_module/` | Structural graph representation, beam FEM, assembly and graph operations. Its `training_tools/` subpackage prepares features and matrix graphs for the checkpoints. |
| `Scr/struct_graph.py` | Exposes the graph class at the import path stored in the distributed PT files. |
| `../models/` | Model definitions and matching checkpoints. |
| `data/` | Three input datasets, their source index and sample geometry plates. |
| `output_data/`, `figures/`, `plotting_setting*.json` | Reference measurements, figures and plot styling. |
| `tests/`, `SHA256SUMS`, `requirements.txt` | Regression tests, reference checksums and dependencies. |

## Input and model files

| Split | Packaged input | Selection before IC(0) screening |
|---|---|---|
| `seen` | `data/seen_data.pt` | 70 shells and 30 frames sampled from `../data_set/cross_typology_data/all_data.pt`. The source indices are in `data/sample_index.csv`. |
| `iid` | `data/iid.pt` | 100 samples drawn uniformly without replacement from the 500 entries in `../data_set/iid_data.pt` using Python `random.Random(2028)`. The source uses the shell/frame IID generator with seed 20261118 and excludes unaugmented base cases. |
| `held-out` | `data/held-out.pt` | 25 samples from each of `braced_samples.pt`, `high_rise_samples.pt`, `irregularity_samples.pt`, and `vertical_irregularity_samples.pt` in `../data_set/frame_variation_data/`. Within each file, sort by free DOFs (six per free node), then by zero-based source index, and take the first 25. |

`data/sample_index.csv` maps each `(split, sample_id)` to its source, zero-based source index, and free DOF count. Each benchmark PT file is distributed in its own ZIP archive. The sample index is included in the repository. The `source` column resolves from the repository root, as do source paths in the sampling configuration. Checkpoint paths resolve from `computational_sample/`. Running `python run_pipeline.py prepare` rebuilds the input index and writes a data-only archive. Retain the supplied inputs for byte-for-byte reproduction. Each packaged sample preserves its source graph, RHS, labels and metadata.

- `../models/` contains inference definitions and matching checkpoint files. The CSD-GNN is T2 (hierarchical structural/DOF graph), S-GNN is C0 (structural graph), and D-GNN is F2 (flat matrix/DOF graph). `CSDGNN`, `SGNN` and `DGNN` are the respective constructors. CSD-GNN and S-GNN share the structural message-passing block in `structural_layers.py`. D-GNN uses the matrix-graph processor and scalar edge decoder in `flat_core.py`. The experiment strictly loads each state dictionary. Classical methods construct their factors from each stiffness matrix.
- `Scr/computational_module/` contains the shared MPStr FEM and graph routines. `Scr/expriments/kernels.py` contains the numerical routines extracted from `GNNs/run_comparative_studies_traditional.py`. The distributed dataset and experiment can be used outside the checkout.

The source revision for the generator, kernels and checkpoints is MPStr commit `464cfbbc`. Original checkpoint directories below are relative to `GNNs/cleaned_up_ablations/` and contain `model_best.pth`.

| Display name | Original directory | Packaged checkpoint | SHA-256 prefix |
|---|---|---|---|
| CSD-GNN | t2_dof_mp_matched_v1 | ../models/csd_gnn.pth | b7806273632e1f75 |
| S-GNN | sgnn_no_perturb_c0_dense_block | ../models/s_gnn.pth | 83630e40f11c63e8 |
| D-GNN | f2_flat_graph_t2_matched | ../models/d_gnn.pth | 8f1fd4fc992113d2 |

## Distribution shift

The geometry plates show nine examples from each split before screening. All 27 panels share an orthographic view and geometric scale. Circles mark nodes and triangles mark fixed supports. Each caption gives the zero-based sample ID from `data/sample_index.csv` and its structural family. [seen](data/seen_geometry.png) · [iid](data/iid_geometry.png) · [held-out](data/held-out_geometry.png)

Each curve gives equal weight to each of the 100 structures in its split, before IC(0) screening. The training subset contains 70 shells and 30 frames. The IID subset contains 43 shells and 57 frames. The held-out subset contains 100 frames drawn equally from its four source families. The summaries describe these selected samples, including related augmentations. [Empirical distributions](figures/data_distributions/distributions.pdf) · [Shift summary](figures/data_distributions/shift_summary.pdf)

Mean degree and median member length use unique undirected node pairs. Height/span divides the vertical extent by the larger horizontal extent. Young’s modulus CV is the within-graph population standard deviation divided by its mean, expressed as a percentage over stored edges. The load statistic is the maximum absolute entry of the free-DOF right-hand side. Matrix statistics use the shifted, unpreconditioned free-DOF stiffness assembled in FP64. The condition number uses the absolute eigenvalues of its symmetric part. Graph summaries are rounded to six significant figures before comparing empirical distributions. KS distance is the largest vertical gap between the two cumulative curves (0 to 1). The tables also report the fraction strictly outside the observed training minimum and maximum. [Per-structure data](output_data/data_shift/per_graph.csv) · [Feature summaries](output_data/data_shift/feature_shift.csv)

## Experiment configuration

The FEM assembler derives the section properties of each beam from its stored radius $r$, using $A = \pi r^2$, $I = \pi r^4/4$ and $J = \pi r^4/2$. The held-out graphs also carry `section_b`, `section_h` and `cross_section_type` as source metadata. The reported stiffness matrices use the radius-based formulation for all three splits.

Edit `setting.json` to select the device, CPU threads, seed, diagonal shift, solver tolerances, timeout, candidates and their labels. Remove a key from `methods` to omit that candidate. The seven selected preconditioners are Jacobi, symmetric Gauss–Seidel, Python IC(0), scalar smoothed-aggregation AMG, CSD-GNN, S-GNN and D-GNN. The `strict_boolean_ic0` sample filter assembles the shifted FP64 matrix and applies the Boolean-reach factorization at level zero to its symmetric part. Every pivot must be finite and greater than `ic_pivot_tol` (1e-12). The experiment screens every system in a split before calling any graph model. Each model receives the same ordered list of passing systems. Only the passing systems enter the solver comparison, even when the IC(0) baseline is disabled. Screening, including its matrix assembly, is outside the reported wall-clock run time. Each passing system is assembled again for the timed solve. The timed Python IC(0) baseline constructs its own factor.

The common stiffness assembly, factors, learned forwards and CG use FP64. The seen and held-out input files use FP32. The IID input file uses FP64. As in the reference, D-GNN builds its separate flat input graph at the stored graph precision and then promotes its floating features to FP64 before inference. The matrix includes the configured diagonal shift. For each learned factor, flat-graph physical scale restoration (where applicable) precedes triangular materialization and clipping of each diagonal entry to the interval from the configured lower bound to `sqrt(max(K_ii, cap_diagonal_input_floor))`. The experiment uses the same processed factor for PCG and conditioning. Exact conditioning uses the symmetrized CPU FP64 operator, checks its eigenvalues, and computes its 2-norm condition number. AMG supplies an operator callback and receives CG measurements only, matching the reference.

D-GNN uses a fixed displacement scale of `0.0006891664233990014` (`d_gnn_displacement_scale` in `setting.json`). All three splits use this same constant from the reference configuration. Inference passes only the graph and load to the converter. For each structure the load scale is the maximum absolute free-DOF load, with a floor of 1e-8. The stiffness scale is the load scale divided by the fixed displacement scale, also with a floor of 1e-8. The converter divides stiffness entries by this scale, and the solver multiplies the predicted factor by its square root to restore physical units.

## GPU benchmark protocol

CUDA experiments warm up by default. Each split uses the same GPU policy for every candidate. Run on an otherwise idle GPU and use a separate output directory to preserve the packaged reference tables.

```sh
python run_pipeline.py run --split iid --output-root reproduction
python run_pipeline.py run --split iid --gpu-clock-mhz 1650 1650 --output-root controlled
```

The first command leaves GPU clocks unchanged. The second requests a fixed 1650 MHz core clock as an example. Select a supported, sustainable value for the test GPU. To request the range used in the high-clock experiments, pass `--gpu-clock-mhz 1950 1980`. The option is available on `run`, `all` and `experiment`. It overrides `gpu_clock_mhz` in `timing_protocol.json`, whose default is `null`. A two-element array sets the requested minimum and maximum in MHz. CPU runs skip GPU warm-up and reject explicit GPU clock requests.

Clock control requires an NVIDIA driver with NVML support and sufficient privileges. It affects the whole selected GPU. Only request a lock on a dedicated GPU starting from the driver's default clock policy. The runner resolves the CUDA device by PCI bus address and fails if the requested lock cannot be applied. It resets an applied lock to driver defaults on exit, including Python exceptions. A pre-existing custom lock cannot be recovered. After a forced process termination, check the device and use `nvidia-smi -i <GPU_ID> -rgc` if necessary. The runner leaves memory clocks, voltage, fan policy and power limits unchanged.

After the untimed IC(0) screen, the default warm-up has three parts.

1. Run FP64 matrix products of size 2048 × 2048 for three seconds.
2. Run each enabled GNN on the full eligible batch once, including graph conversion and factor staging.
3. Choose two common systems at the quartile positions of the sorted free-DOF counts. Reassemble them and exercise every enabled preconditioner and PCG for up to 32 iterations per system, stopping earlier on convergence. A failed warm-up aborts the experiment.

The runner discards warm-up predictions and costs. It rebuilds the inputs and factors for measurement and starts every timed PCG solve from zero, with the original tolerance and timeout. Warm-up limits do not apply to measured solves. By default, the starting GNN rotates across splits and the starting solver rotates across eligible cases. These choices are recorded in `timing_protocol.json` and `run.json`. The packaged reference measurements predate this protocol.

Check `output_data/<split>/run.json` for the warm-up sample IDs, per-method iteration counts, measured forward order, effective clock request, reset status and clock statistics. When NVML is available, `gpu_telemetry.csv` records phase, elapsed seconds, core and memory clocks, temperature, power and the NVML clock event mask. The default polling interval is one second. A successful driver request alone does not guarantee stable clocks. For controlled comparisons, check that `gpu_protocol.sampled_range_verified` is true, that no thermal events were recorded and that both runs used the same settings. This check covers samples during inference and solving, including time between operations. Short excursions between samples may go undetected.

## Timing and outputs

**`wall_clock_run_time`** is the elapsed time in seconds attributed to one sample and one preconditioner to reach one requested PCG tolerance. The experiment sums six stages measured with `perf_counter` and CUDA synchronization on GPU. The component list is stored in `timing_protocol.json`.

```text
wall_clock_run_time = matrix_preparation_time_s + graph_preparation_time_s
                    + setup_or_forward_time_s + output_staging_time_s
                    + factor_materialization_time_s + cg_time_s
```

| CSV column | Measurement |
|---|---|
| matrix_preparation_time_s | Per-case graph preparation, stiffness assembly, diagonal shift, dense materialization and RHS extraction |
| graph_preparation_time_s | Candidate-specific graph conversion, device transfer and batching |
| setup_or_forward_time_s | Classical preconditioner construction or learned forward pass |
| output_staging_time_s | Sparse learned factor slicing, flat scale restoration and CPU staging |
| factor_materialization_time_s | Per-case transfer, dense factor materialization and learned diagonal cap, or IC(0) factor transfer |
| cg_time_s | Synchronized outer wall time from zero-initialized PCG through its stopping test |

Within each split, CSD-GNN, S-GNN and D-GNN run sequentially. Each enabled model consumes all passing samples from that split in one measured forward call and returns a sparse factor for each input graph. A split with no passing samples skips inference and solving. Layer implementations can process edges in blocks within this call. Graph preparation, forward and sparse output staging times are divided by the number of passing samples in that split. The divisor for each split is its recorded eligible count. Matrix preparation, classical setup, learned factor materialization and PCG are measured per system. In the CSVs, GNN rows have `gnn_batch=1` and `gnn_batch_samples` equal to the split's passing count. All methods have `batch=sample_id+1` and `batch_samples=1`. Each tolerance starts a fresh solve. The criterion is the absolute Euclidean norm of the recursively updated residual. Stages that do not apply to a method contribute zero. The separate `internal_solve_time_s` diagnostic measures time within the PCG call and is already covered by `cg_time_s`. Condition analysis, file I/O, cleanup and plotting are outside the clock.

Each split writes to its own directory. The three CSVs carry a `split` column. Screening runs after selection, so the held-out pass counts may differ across families.

- `output_data/<split>/boolean_ic0_screen.csv` records the zero-based dataset index, free DOFs, pass/fail status and pivot error for every screened case. Plot denominators use the common passing cohort.
- `output_data/<split>/conditioning.csv` contains one row per case and candidate, with extremal eigenvalues, the condition number, cap counts, status and error details.
- `output_data/<split>/cg.csv` contains one row per case, candidate and tolerance, including iterations, final absolute residual, convergence status and timing components. For a timeout, `elapsed_to_stop_s` records the time to termination and `wall_clock_run_time` is empty.
- `output_data/<split>/run.json` records both configurations, the input checksum, device and per-model input and output counts. Rerunning the pipeline replaces the results after the experiment completes.
- `figures/<split>/` contains one conditioning boxplot and one iteration and one time boxplot per tolerance. The classical baselines and graph models occupy two panels with a shared vertical scale. SGS denotes symmetric Gauss–Seidel. Plotting an existing run selects the methods listed in the current `setting.json`. The style comes from `plotting_setting.json`, with its accompanying schema. The categorical boxplots allow additional height for solver names and sample counts. Whiskers use 1.5 times the interquartile range and markers show outliers. Each method label gives the plotted count divided by its total number of rows. Conditioning plots use finite positive-spectrum results. CG plots use converged cases, so the denominators and statuses matter when comparing methods with different failure rates.


## Packaged three-split CUDA run

The split directories contain measurements from a GeForce RTX 3080 Ti using FP64. A separate comparison process shared the GPU during at least part of this run, which can affect wall-clock measurements. Each eligible sample contributes one conditioning record per method and one PCG record per method and tolerance. The AMG conditioning record carries the status `operator_only`.

| Split | Input cases | Passed strict Boolean IC(0) | Conditioning rows | PCG rows |
|---|---:|---:|---:|---:|
| seen | 100 | 99 | 693 | 3,465 |
| iid | 100 | 98 | 686 | 3,430 |
| held-out | 100 | 91 | 637 | 3,185 |

Within held-out, 16 of 25 braced cases and all 25 cases in each of the other three families passed screening.
