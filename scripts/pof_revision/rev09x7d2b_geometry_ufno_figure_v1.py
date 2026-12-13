#!/usr/bin/env python3
"""
REV09X7D2B — Publication-quality schematic of the submitted Geometry-U-FNO
vector-field backbone used by PI-CFO.

This is a source-grounded architecture figure, not a model implementation.
It deliberately excludes optional canonical-resolution and source-filter
branches that are not enabled in the submitted 64x64 checkpoint configuration.

Outputs:
  REV09X7D2B_geometry_ufno_architecture_v1.png
  REV09X7D2B_geometry_ufno_architecture_v1.pdf

Usage:
  python scripts/pof_revision/rev09x7d2b_geometry_ufno_figure_v1.py
  python scripts/pof_revision/rev09x7d2b_geometry_ufno_figure_v1.py --out results/pof_revision/REV09X7D2B
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch


def rounded_box(ax, xy, wh, title, body="", *,
                face="#F7F9FC", edge="#43536A", title_color="#172B4D",
                body_color="#344563", lw=1.35, radius=0.12,
                title_size=10.0, body_size=8.0, title_y=0.72,
                zorder=3, linestyle="-"):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.035,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=lw,
        linestyle=linestyle, zorder=zorder
    )
    ax.add_patch(patch)
    if body:
        ax.text(x+w/2, y+h*title_y, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color,
                zorder=zorder+1)
        ax.text(x+w/2, y+h*0.34, body, ha="center", va="center",
                fontsize=body_size, color=body_color, linespacing=1.25,
                zorder=zorder+1)
    else:
        ax.text(x+w/2, y+h/2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color,
                zorder=zorder+1)
    return patch


def arrow(ax, start, end, *, color="#53657D", lw=1.5,
          style="-|>", mutation=13, connectionstyle="arc3",
          linestyle="-", zorder=2):
    a = FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=mutation,
        linewidth=lw, color=color, connectionstyle=connectionstyle,
        linestyle=linestyle, zorder=zorder
    )
    ax.add_patch(a)
    return a


def add_node(ax, center, label="+", *, radius=0.20,
             face="#FFF4D6", edge="#A87512"):
    c = Circle(center, radius, facecolor=face, edgecolor=edge,
               linewidth=1.5, zorder=5)
    ax.add_patch(c)
    ax.text(*center, label, ha="center", va="center",
            fontsize=15, fontweight="bold", color="#805B0B", zorder=6)


def make_figure(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(18, 9.6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 18.2)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Header
    ax.text(0.45, 9.62, "Geometry-conditioned U-FNO vector-field backbone",
            fontsize=20, fontweight="bold", color="#172B4D", ha="left")
    ax.text(0.47, 9.20,
            "Submitted 64 × 64 checkpoint configuration  |  source-grounded reconstruction",
            fontsize=10.5, color="#53657D", ha="left")

    # Input streams
    rounded_box(ax, (0.45, 7.45), (1.85, 0.82), "Physical state q",
                "h, hu, hv  ·  3 channels",
                face="#EAF2FF", edge="#4472A8", title_size=9.5, body_size=7.8)
    rounded_box(ax, (0.45, 6.20), (1.85, 0.78), "Normalized grid",
                "x, y  ·  2 channels",
                face="#EEF6F2", edge="#4E8A6A", title_size=9.5, body_size=7.8)
    rounded_box(ax, (0.45, 4.95), (1.85, 0.78), "Bathymetry b",
                "b(x, y)  ·  1 channel",
                face="#FFF3E8", edge="#B87942", title_size=9.5, body_size=7.8)

    # Lifted state path
    rounded_box(ax, (2.85, 6.55), (2.00, 1.35), "Input concatenation",
                "[q, grid, b]  ·  6 channels\nDense projection  →  width 64",
                face="#F1F4F9", edge="#53657D", title_size=10, body_size=8.1)
    arrow(ax, (2.30, 7.86), (2.85, 7.55))
    arrow(ax, (2.30, 6.59), (2.85, 6.95))
    arrow(ax, (2.30, 5.34), (2.58, 5.34), color="#B87942")
    arrow(ax, (2.58, 5.34), (2.58, 6.70), color="#B87942")
    arrow(ax, (2.58, 6.70), (2.85, 6.70), color="#B87942")

    # Geometry encoding branch
    ax.text(0.48, 4.38, "GEOMETRY-CONDITIONING BRANCH",
            fontsize=8.4, fontweight="bold", color="#9A612E")
    rounded_box(ax, (2.85, 3.35), (1.75, 0.92), "Finite differences",
                "Build [b, bₓ, bᵧ]\ncentered interior; one-sided edges",
                face="#FFF7EF", edge="#B87942", title_size=9.0, body_size=7.1)
    rounded_box(ax, (4.95, 3.35), (2.05, 0.92), "Geometry CNN",
                "2 × (3×3 Conv, 16, GELU)",
                face="#FFF7EF", edge="#B87942", title_size=9.0, body_size=7.5)
    rounded_box(ax, (7.35, 3.35), (1.85, 0.92), "Geometry projection",
                "1×1 Conv  →  width 64",
                face="#FFF7EF", edge="#B87942", title_size=8.7, body_size=7.5)
    arrow(ax, (2.30, 5.34), (2.60, 5.34), color="#B87942")
    arrow(ax, (2.60, 5.34), (2.60, 3.82), color="#B87942")
    arrow(ax, (2.60, 3.82), (2.85, 3.82), color="#B87942")
    arrow(ax, (4.60, 3.81), (4.95, 3.81), color="#B87942")
    arrow(ax, (7.00, 3.81), (7.35, 3.81), color="#B87942")

    # Sequential geometry and time fusion, matching the forward pass.
    add_node(ax, (5.40, 6.98))
    arrow(ax, (4.85, 7.20), (5.18, 7.05))
    arrow(ax, (9.20, 3.81), (9.20, 5.35), color="#B87942")
    arrow(ax, (9.20, 5.35), (5.40, 5.35), color="#B87942")
    arrow(ax, (5.40, 5.35), (5.40, 6.76), color="#B87942")
    ax.text(7.35, 5.48, "geometry latent (64 channels)",
            fontsize=7.5, color="#9A612E", ha="center")
    ax.text(5.38, 7.27, "state + geometry", fontsize=6.8,
            color="#53657D", ha="center")

    rounded_box(ax, (4.65, 8.15), (2.10, 0.70), "Time input t",
                "Sinusoidal embedding · 64",
                face="#F3EEFF", edge="#8064A2", title_size=9.0, body_size=7.4)
    add_node(ax, (6.10, 6.98), radius=0.18)
    arrow(ax, (5.60, 6.98), (5.91, 6.98))
    arrow(ax, (5.70, 8.15), (6.08, 7.17), color="#8064A2")
    ax.text(6.22, 7.38, "add time", fontsize=6.8, color="#8064A2")

    # Latent trunk connector
    arrow(ax, (6.28, 6.98), (6.55, 6.98))
    ax.text(6.40, 7.25, "z", fontsize=7.2,
            color="#53657D", ha="center")

    # Operator blocks
    block_x = [6.55, 8.35, 10.15, 11.95]
    block_titles = ["Operator block 1", "Operator block 2",
                    "Operator block 3", "Operator block 4"]
    for i, x in enumerate(block_x):
        extra = "\n+ Mini-U-Net response" if i >= 2 else ""
        body = "Spectral conv (12×12)\n+ pointwise 1×1 conv" + extra
        rounded_box(
            ax, (x, 6.18), (1.55, 1.58), block_titles[i], body,
            face="#EAF5F3" if i < 2 else "#E7F2F0",
            edge="#438477", title_size=8.5, body_size=7.0,
            title_y=0.78
        )
        if i > 0:
            arrow(ax, (block_x[i-1]+1.55, 6.97), (x, 6.97))
    arrow(ax, (6.20, 6.98), (6.30, 6.98))

    # Activation note after first three blocks, no activation after last
    ax.text(9.88, 5.86, "GELU after blocks 1–3; no activation after block 4",
            fontsize=7.2, color="#53657D", ha="center")

    # Output projection and vector field
    rounded_box(ax, (13.90, 6.18), (1.65, 1.58), "Output projection",
                "Dense 128\nGELU\nDense 3",
                face="#F1F4F9", edge="#53657D", title_size=9.0, body_size=8.0)
    arrow(ax, (13.50, 6.97), (13.90, 6.97))
    rounded_box(ax, (15.80, 6.18), (1.95, 1.58), "Learned vector field",
                "Nθ(q, t, b)\n∂q/∂t  ·  3 channels",
                face="#EAF2FF", edge="#4472A8", title_size=9.3, body_size=8.0)
    arrow(ax, (15.55, 6.97), (15.80, 6.97))

    # Wrapper outside the neural backbone
    rounded_box(ax, (13.85, 3.35), (3.90, 1.05),
                "CFO wrapper  ·  outside the backbone",
                "Conditional flow matching for training  |  time integration for rollout",
                face="#FAFAFA", edge="#7B8794", title_size=9.3,
                body_size=7.8, linestyle="--")
    arrow(ax, (16.75, 6.18), (16.75, 4.40),
          color="#7B8794", linestyle="--")
    ax.text(16.95, 5.18, "vector-field\nqueries", fontsize=7.0,
            color="#7B8794", ha="left", va="center")

    # Configuration strip and implementation notes
    ax.plot([0.45, 17.75], [2.65, 2.65], color="#D8DEE8", lw=1.0)
    ax.text(0.48, 2.30, "CHECKPOINT CONFIGURATION",
            fontsize=8.2, fontweight="bold", color="#53657D")
    config = (
        "64×64 grid   ·   width 64   ·   4 operator blocks   ·   2 U-Net branches "
        "·   geometry CNN width 16 / depth 2   ·   Fourier modes 12×12   ·   Δx=Δy=5/64"
    )
    ax.text(0.48, 1.92, config, fontsize=8.4, color="#344563", ha="left")

    ax.text(0.48, 1.30,
            "Implementation notes: the geometry encoder uses [b, bₓ, bᵧ] (gradient magnitude disabled). "
            "The U-Net response is added only in blocks 3 and 4.",
            fontsize=8.0, color="#53657D", ha="left")
    ax.text(0.48, 0.88,
            "Optional canonical-resolution and final source-filter branches are omitted: they are not enabled "
            "in the submitted checkpoint configuration.",
            fontsize=8.0, color="#53657D", ha="left")

    ax.text(17.72, 0.30, "REV09X7D2B  |  source: pof-revision",
            fontsize=7.2, color="#8792A2", ha="right")

    png = outdir / "REV09X7D2B_geometry_ufno_architecture_v1.png"
    pdf = outdir / "REV09X7D2B_geometry_ufno_architecture_v1.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"PNG: {png}")
    print(f"PDF: {pdf}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("results/pof_revision/REV09X7D2B_geometry_ufno_figure_v1")
    )
    args = p.parse_args()
    make_figure(args.out)


if __name__ == "__main__":
    main()
