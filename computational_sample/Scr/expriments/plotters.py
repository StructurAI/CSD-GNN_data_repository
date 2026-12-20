"""Render the submission boxplots from completed experiment outputs."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd

from config import HERE, SETTINGS


# Keep a tick for each selected method, including methods without finite results.
PANELS = {
    "Classical baselines": ("jacobi", "gauss_seidel", "incomplete_cholesky", "amg"),
    "Graph models": ("hierarchical_gnn", "structural_gnn", "matrix_adjacency_gnn"),
}


SHORT_LABELS = {"gauss_seidel": "SGS", "amg": "AMG"}


def draw(frame, methods, field, ylabel, path, logarithmic, style, split):
    panels = {
        title: [m for m in keys if m in methods] for title, keys in PANELS.items()
    }
    panels = {title: keys for title, keys in panels.items() if keys}
    unknown = set(methods).difference(m for keys in panels.values() for m in keys)
    if unknown:
        raise ValueError(f"Missing plot group for methods {sorted(unknown)}")

    layout = ("single", "pair")[len(panels) - 1]
    width, height = style["figure_size_inches"][layout]
    # Reserve space for solver names and case counts below the reference panels.
    fig, axes = plt.subplots(
        1,
        len(panels),
        squeeze=False,
        sharey=True,
        figsize=(width, height + 0.5),
        gridspec_kw={"width_ratios": [max(4, len(keys)) for keys in panels.values()]},
    )
    fig.suptitle(split)
    for ax, (title, keys) in zip(axes[0], panels.items()):
        ticks = []
        for x, method in enumerate(keys, 1):
            rows = frame.loc[frame["method"] == method]
            valid = rows.loc[rows["status"].isin(("ok", "tolerance_reached")), field]
            values = pd.to_numeric(valid, errors="coerce").dropna().to_numpy()
            values = values[np.isfinite(values)]
            label = SHORT_LABELS.get(method, methods[method])
            ticks.append(f"{label}\n{len(values)}/{len(rows)}")
            palette = "red" if title == "Graph models" else "black"
            spec = style["series_styles"][palette]
            color = spec["color"]
            face = to_rgba(color, style["overlays"]["band_alpha"])
            if len(values):
                ax.boxplot(
                    values,
                    positions=[x],
                    widths=0.58,
                    manage_ticks=False,
                    patch_artist=True,
                    boxprops=dict(facecolor=face, edgecolor=color),
                    medianprops=dict(
                        color=color, linewidth=style["rc_params"]["lines.linewidth"]
                    ),
                    capprops=dict(color=color),
                    whiskerprops=dict(color=color),
                    flierprops=dict(
                        marker=spec["marker"],
                        markeredgecolor=color,
                        markerfacecolor=color,
                        markersize=3,
                    ),
                )
        ax.set_title(title)
        ax.set_xlim(0.4, len(keys) + 0.6)
        ax.set_xticks(
            range(1, len(keys) + 1),
            ticks,
        )
    if logarithmic:
        axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel(ylabel)
    fig.tight_layout(pad=0.65, w_pad=0.85)
    fig.savefig(path)
    plt.close(fig)


def plot_split(split, output_root=HERE):
    out = output_root / SETTINGS["output_dir"] / split
    if split == "seen" and not (out / "run.json").exists() and (out.parent / "run.json").is_file():
        out = out.parent  # Original single-dataset CPU archive.
    settings = json.loads((out / "run.json").read_text(encoding="utf-8"))["settings"]
    destination = output_root / SETTINGS["figure_dir"] / split
    destination.mkdir(parents=True, exist_ok=True)
    style = json.loads((HERE / "plotting_setting.json").read_text(encoding="utf-8"))
    cond = pd.read_csv(out / "conditioning.csv")
    cg = pd.read_csv(out / "cg.csv")
    if "wall_clock_run_time" not in cg.columns:
        cg = cg.rename(columns={"start_to_tolerance_time_s": "wall_clock_run_time"}, errors="raise")
    screen = pd.read_csv(out / "boolean_ic0_screen.csv")
    eligible = screen.loc[screen["status"] == "passed", "sample_id"]
    cond = cond.loc[cond.sample_id.isin(eligible)]
    cg = cg.loc[cg.sample_id.isin(eligible)]
    # Historical runs can contain more candidates than the current comparison.
    methods = {key: settings["methods"][key] for key in SETTINGS["methods"]}
    with plt.rc_context(style["rc_params"]):
        draw(
            cond,
            methods,
            "condition_number",
            "Condition number",
            destination / "conditioning.png",
            True,
            style,
            split,
        )
        for tol in settings["tolerances"]:
            rows = cg.loc[cg.tol == tol]
            for field, label, log in (
                ("iters", "PCG iterations", False),
                ("wall_clock_run_time", "Wall-clock run time (s)", True),
            ):
                exponent = f"{tol:.0e}"
                tolerance_label = f"{tol:g}"
                if "e" in tolerance_label:
                    mantissa, power = tolerance_label.split("e")
                    term = rf"10^{{{int(power)}}}"
                    tolerance_label = (
                        term if mantissa == "1" else rf"{mantissa}\times {term}"
                    )
                draw(
                    rows,
                    methods,
                    field,
                    f"{label}\n" + rf"($\tau={tolerance_label}$)",
                    destination / f"{field}_{exponent}.png",
                    log,
                    style,
                    split,
                )
