"""Draw nine uniformly sampled structures per split with one orthographic camera."""

import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
import numpy as np
import torch

from config import HERE, SETTINGS
from Scr.computational_module.batch_calculators import normalize_structural_indices


SPLITS = ("seen", "iid", "held-out")
FAMILIES = {
    "shell": "Shell", "create_cubic_cell_shell": "Shell", "create_frame": "Frame",
    "braced_samples": "Braced frame", "high_rise_samples": "High-rise frame",
    "irregularity_samples": "Irregular frame",
    "vertical_irregularity_samples": "Vertically irregular frame",
}


def project(pos):
    az, el = np.deg2rad([-52, 22])
    right = [-np.sin(az), np.cos(az), 0]
    up = [-np.cos(az) * np.sin(el), -np.sin(az) * np.sin(el), np.cos(el)]
    near = [np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]
    view = pos @ np.array([right, up, near]).T
    xy = view[:, :2]
    xy = xy - (xy.min(axis=0) + xy.max(axis=0)) / 2
    return xy, view[:, 2]


def select_panels():
    rng = random.Random(SETTINGS["seed"])
    panels = {}
    split_sizes = {}
    for split in SPLITS:
        samples = torch.load(HERE / SETTINGS["datasets"][split], map_location="cpu",
                             weights_only=False)
        split_sizes[split] = len(samples)
        panels[split] = []
        for sid in rng.sample(range(len(samples)), 9):
            graph, *_, meta = samples[sid]
            normalize_structural_indices(graph)
            xy, depth = project(graph.pos.double().numpy())
            edges = np.unique(np.sort(graph.edge_index.numpy().T, axis=1), axis=0)
            edges = edges[edges[:, 0] != edges[:, 1]]
            family = FAMILIES[meta.get("general_frame_bucket") or meta["paradigm"]]
            panels[split].append((sid, family, xy, depth, edges,
                                  graph.fixed_nodes.reshape(-1).numpy()))
    return panels, split_sizes


def draw_panel(ax, panel, extent):
    sid, family, xy, depth, edges, fixed = panel
    # Draw the far members first. A light core and dark rim distinguish crossings.
    d = (depth - depth.min()) / max(float(np.ptp(depth)), 1e-12)
    order = np.minimum((d * 16).astype(int), 15)
    edge_order = np.minimum((d[edges].mean(axis=1) * 16).astype(int), 15)
    supports = np.zeros(len(xy), dtype=bool)
    supports[fixed] = True
    support_transform = ax.transData + ScaledTranslation(0, -3.5 / 72, ax.figure.dpi_scale_trans)
    for layer in range(16):
        strength = layer / 15
        lines = xy[edges[edge_order == layer]]
        for width, gray in [(1.45, .52 - .39 * strength), (.68, .86 - .18 * strength)]:
            ax.add_collection(LineCollection(lines, linewidths=width, colors=str(gray),
                                            capstyle="round", zorder=3*layer))
        nodes = order == layer
        support_xy = xy[nodes & supports]
        ax.scatter(*support_xy.T, marker="^", s=19, linewidths=0, color=str(.62 - .25*strength),
                   transform=support_transform, zorder=3*layer + 1)
        ax.scatter(*xy[nodes].T, s=10, facecolors=str(.97 - .09*strength),
                   edgecolors=str(.53 - .39*strength), linewidths=.65, zorder=3*layer + 2)
    ax.set(xlim=(-extent[0]/2, extent[0]/2), ylim=(-extent[1]/2, extent[1]/2),
           aspect="equal")
    ax.set_axis_off()
    ax.text(.5, -.025, f"Sample {sid} · {family}", ha="center", va="top",
            transform=ax.transAxes, fontsize=10)


def plot_sample_geometry(output_root=HERE):
    destination_dir = output_root / "data"
    destination_dir.mkdir(parents=True, exist_ok=True)
    panels, split_sizes = select_panels()
    # One model coordinate unit occupies the same distance on all 27 panels.
    extent = np.max([np.ptp(panel[2], axis=0) for group in panels.values()
                     for panel in group], axis=0) * [1.09, 1.12]
    plt.rcParams.update({"font.family": "DejaVu Serif", "savefig.facecolor": "white"})
    for split, group in panels.items():
        fig, axes = plt.subplots(3, 3, figsize=(12, 9.5))
        fig.subplots_adjust(left=.035, right=.965, bottom=.065, top=.90, wspace=.06, hspace=.18)
        fig.text(.04, .945, f"{split}  /  Structure geometry", fontsize=18, va="center")
        fig.text(.04, .912, f"{len(group)} randomly selected samples from {split_sizes[split]} cases",
                 fontsize=12, va="center", color=".25")
        handles = [
            Line2D([], [], color=".25", marker="o", markerfacecolor=".93", markersize=4,
                   lw=0, label="Node"),
            Line2D([], [], color=".40", marker="^", markersize=5, lw=0, label="Fixed support"),
        ]
        fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.965,.945),
                   frameon=False, ncol=2, handlelength=1, columnspacing=1.5, fontsize=10)
        for ax, panel in zip(axes.flat, group):
            draw_panel(ax, panel, extent)
        destination = destination_dir / f"{split}_geometry.png"
        fig.savefig(destination, dpi=300)
        plt.close(fig)
        print(f"{destination.name}: {[panel[0] for panel in group]}", flush=True)
