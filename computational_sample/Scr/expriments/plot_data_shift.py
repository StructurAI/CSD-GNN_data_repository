"""Compare the three packaged input distributions before solver screening."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
import torch

from config import HERE, SETTINGS
from .experiment import assemble_case
from Scr.computational_module.batch_calculators import normalize_structural_indices


# Feature names are also the column names in the per-structure table.
METRICS = {
    "free_dofs": "Free degrees of freedom",
    "mean_degree": "Mean node degree",
    "fixed_fraction": "Fraction of fixed nodes",
    "height_span": "Height / horizontal span",
    "member_length": "Median member length",
    "young_cv": "Young’s modulus CV (%)",
    "load_max": "Maximum absolute free-DOF load",
    "diagonal_median": "Median stiffness diagonal",
    "condition_number": "Stiffness condition number",
}
COLORS = {"seen": "#244978", "iid": "#CA651A", "held-out": "#08786A"}
LABELS = {"seen": "seen", "iid": "IID", "held-out": "Held-out"}
STYLES = {"seen": "-", "iid": "--", "held-out": "-."}


def measure(sample, sid, split):
    graph, _, _, _, meta = sample
    normalize_structural_indices(graph)
    pos = graph.pos.double()
    edges = torch.unique(graph.edge_index.T.sort(dim=1).values, dim=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    lengths = (pos[edges[:, 0]] - pos[edges[:, 1]]).norm(dim=1)
    span = pos.amax(dim=0) - pos.amin(dim=0)
    young = graph.young_modulus.double()
    matrix, rhs = assemble_case((sid, sid, sample), split)
    matrix = matrix.cpu()
    eigen = torch.linalg.eigvalsh((matrix + matrix.T) * 0.5).abs()
    family = {"create_cubic_cell_shell": "Shell", "shell": "Shell",
              "create_frame": "Frame"}[meta["paradigm"]]
    features = dict(
        free_dofs=matrix.shape[0], mean_degree=2 * len(edges) / len(pos),
        fixed_fraction=graph.fixed_nodes.numel() / len(pos),
        height_span=span[2] / span[:2].max(), member_length=lengths.quantile(0.5),
        young_cv=100 * young.std(unbiased=False) / young.mean(),
        load_max=rhs.abs().max(), diagonal_median=matrix.diagonal().quantile(0.5),
        condition_number=eigen.max() / eigen.min(),
    )
    # Ignore sub-precision differences between FP32 and FP64 source files in tied ECDFs.
    values = {key: float(f"{float(value):.6g}") for key, value in features.items()}
    if not np.isfinite(list(values.values())).all():
        raise ValueError(f"Non-finite feature in {split}/{sid}")
    return {"split": split, "sample_id": sid, "family": family,
            "held_out_group": meta.get("general_frame_bucket", ""), **values}


def summarize(data):
    rows = []
    for key in METRICS:
        train = np.sort(data.loc[data.split == "seen", key])
        for split in COLORS:
            x = np.sort(data.loc[data.split == split, key])
            grid = np.union1d(x, train)
            cdf_x = np.searchsorted(x, grid, side="right") / len(x)
            cdf_train = np.searchsorted(train, grid, side="right") / len(train)
            q1, median, q3 = np.quantile(x, [0.25, 0.5, 0.75])
            rows.append(dict(feature=key, split=split, n=len(x), min=x[0], q1=q1,
                             median=median, q3=q3, max=x[-1],
                             ks_distance=np.max(np.abs(cdf_x - cdf_train)),
                             outside_train_range=np.mean((x < train[0]) | (x > train[-1]))))
    return pd.DataFrame(rows)


def save(fig, folder, name):
    for ext in ("pdf", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        fig.savefig(folder / f"{name}.{ext}", dpi=200, bbox_inches="tight",
                    facecolor="white", metadata=metadata)
    plt.close(fig)


def plot(data, stats, folder):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8d979c", "pdf.fonttype": 42})
    handles = [Line2D([0], [0], color=COLORS[s], ls=STYLES[s], lw=2,
                      label=f"{LABELS[s]}  (n = {(data.split == s).sum()})") for s in COLORS]
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.8))
    fig.subplots_adjust(left=.07, right=.985, bottom=.06, top=.86, hspace=.54, wspace=.26)
    fig.suptitle("Distributions of structural inputs and FEM systems", y=.98, fontsize=18)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5,.94), ncol=3, frameon=False)
    for i, (ax, (key, title)) in enumerate(zip(axes.flat, METRICS.items())):
        log_x = key in {"condition_number", "diagonal_median", "load_max"} and data[key].min() > 0
        values = np.log10(data[key]) if log_x else data[key]
        width = values.max() - values.min()
        pad = .055 * (width if width else max(1., abs(values.min())))
        limits = np.array([values.min() - pad, values.max() + pad])
        if log_x:
            limits = 10 ** limits
            ax.set_xscale("log")
        for s in COLORS:
            x, counts = np.unique(data.loc[data.split == s, key], return_counts=True)
            ax.step(np.r_[limits[0], x, limits[1]], np.r_[0., counts.cumsum()/counts.sum(), 1.],
                    where="post", lw=1.9, color=COLORS[s], ls=STYLES[s])
        ax.set(xlim=limits, ylim=(-.025, 1.025), yticks=[0,.25,.5,.75,1])
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if not log_x:
            ax.xaxis.set_major_locator(MaxNLocator(5))
        if i % 3 == 0:
            ax.set_ylabel("Cumulative share")
        ax.grid(axis="y", alpha=.21)
    save(fig, folder, "distributions")

    fig, (family, shift) = plt.subplots(1, 2, figsize=(11.4, 5),
                                       gridspec_kw={"width_ratios": [1, 1.85]})
    fig.subplots_adjust(left=.08, right=.98, bottom=.15, top=.80, wspace=.67)
    fig.suptitle("Dataset shift relative to the seen split", fontsize=17, y=.96)
    family.set_title("Structure families", loc="left", fontsize=12, fontweight="bold")
    counts = pd.crosstab(data.split, data.family, normalize="index").reindex(list(COLORS))
    left = np.zeros(len(counts))
    for fam, color in [("Shell","#486582"), ("Frame","#92704E")]:
        share = counts[fam].to_numpy()
        family.barh(range(3), share, left=left, height=.52, color=color, label=fam)
        for i, frac in enumerate(share):
            if frac > 0:
                family.text(left[i]+frac/2, i, f"{frac:.0%}", ha="center", va="center", color="white")
        left += share
    family.set(yticks=range(3), yticklabels=list(LABELS.values()), xlim=(0,1), ylim=(2.6,-.6))
    family.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    family.legend(loc="upper center", bbox_to_anchor=(.5,-.12), frameon=False, ncol=2)
    distances = stats.pivot(index="feature", columns="split", values="ks_distance")
    distances = distances.sort_values(["held-out", "iid"], ascending=False)
    y = np.arange(len(distances))
    for s, offset, marker in [("iid", -.14, "o"), ("held-out", .14, "D")]:
        shift.scatter(distances[s], y+offset, c=COLORS[s], label=LABELS[s], marker=marker, s=46, zorder=3)
    shift.set(yticks=y, yticklabels=[METRICS[k] for k in distances.index],
              ylim=(len(y)-.5,-.5), xlim=(-.03,1.04), xlabel="KS distance from seen (0–1)")
    shift.set_title("Separation of empirical distributions", loc="left", fontsize=12, fontweight="bold")
    shift.grid(axis="both", alpha=.18)
    shift.legend(loc="upper center", bbox_to_anchor=(.5,-.10), ncol=2, frameon=False)
    save(fig, folder, "shift_summary")


@torch.inference_mode()
def plot_data_shift(output_root=HERE):
    torch.set_num_threads(SETTINGS["cpu_threads"])
    torch.set_default_dtype(torch.float64)
    rows = []
    for split, name in SETTINGS["datasets"].items():
        cases = torch.load(HERE / name, map_location="cpu", weights_only=False)
        rows.extend(measure(sample, sid, split) for sid, sample in enumerate(cases))
        print(f"{split}: {len(cases)} structures", flush=True)
    data = pd.DataFrame(rows)
    index = pd.read_csv(HERE / "data/sample_index.csv")
    data = data.merge(index, on=["split", "sample_id"], how="outer", validate="one_to_one")
    if not (data.free_dofs == data.n_free).all():
        raise ValueError("Graph free DOFs disagree with the sample index")
    data = data.drop(columns="n_free")
    stats = summarize(data)
    folder = output_root / SETTINGS["figure_dir"] / "data_distributions"
    tables = output_root / SETTINGS["output_dir"] / "data_shift"
    folder.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    data.to_csv(tables / "per_graph.csv", index=False)
    stats.to_csv(tables / "feature_shift.csv", index=False)
    plot(data, stats, folder)
