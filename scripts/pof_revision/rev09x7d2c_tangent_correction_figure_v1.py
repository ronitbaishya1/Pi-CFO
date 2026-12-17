#!/usr/bin/env python3
"""
REV09X7D2C — Source-grounded schematic of the frozen-checkpoint
finite-volume-inspired physical tangent correction used in REV-02I2.

Figure generation only: no training, checkpoint loading, or simulation.

Run from repository root:
  python scripts/pof_revision/rev09x7d2c_tangent_correction_figure_v1.py \
    --out results/pof_revision/REV09X7D2C_tangent_correction_figure_v1
"""
from __future__ import annotations
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle


def box(ax, x, y, w, h, title, body="", *,
        face="#F7F9FC", edge="#53657D", title_color="#172B4D",
        body_color="#344563", title_size=9.0, body_size=7.5,
        radius=0.12, lw=1.3, linestyle="-", title_frac=0.72):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.035,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=lw,
        linestyle=linestyle, zorder=3
    )
    ax.add_patch(patch)
    if body:
        ax.text(x+w/2, y+h*title_frac, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold",
                color=title_color, zorder=4)
        ax.text(x+w/2, y+h*0.30, body, ha="center", va="center",
                fontsize=body_size, color=body_color,
                linespacing=1.18, zorder=4)
    else:
        ax.text(x+w/2, y+h/2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold",
                color=title_color, zorder=4)
    return patch


def arrow(ax, p0, p1, *, color="#53657D", lw=1.4,
          mutation=12, linestyle="-", connectionstyle="arc3"):
    a = FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=mutation,
        linewidth=lw, color=color, linestyle=linestyle,
        connectionstyle=connectionstyle, zorder=2
    )
    ax.add_patch(a)
    return a


def node(ax, x, y, label="+", *, face="#FFF4D6", edge="#A87512", r=0.18):
    c = Circle((x, y), r, facecolor=face, edgecolor=edge,
               linewidth=1.4, zorder=5)
    ax.add_patch(c)
    ax.text(x, y, label, ha="center", va="center",
            fontsize=12, fontweight="bold", color="#805B0B", zorder=6)


def make_figure(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(18, 10))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(0.42, 9.62,
            "Finite-volume-inspired physical tangent correction of the frozen CFO",
            fontsize=18.5, fontweight="bold", color="#172B4D", ha="left")
    ax.text(0.44, 9.22,
            "REV-02I2 formulation  |  frozen checkpoint  |  perturbation-coordinate integration",
            fontsize=10, color="#53657D", ha="left")

    # Shared input definitions
    box(ax, 0.45, 7.08, 2.35, 1.30, "Shared inputs",
        r"$q_{\mathrm{eq}}=[\eta_0-b,\,0,\,0]$" + "\n" +
        r"$v=q-q_{\mathrm{eq}};\quad q=q_{\mathrm{eq}}+v$" + "\n" +
        r"same time $t$ and bathymetry $b$",
        face="#EAF2FF", edge="#4472A8", title_size=9.2, body_size=7.7)

    # Frozen model group
    container = FancyBboxPatch(
        (3.05, 6.15), 7.15, 2.55,
        boxstyle="round,pad=0.055,rounding_size=0.15",
        facecolor="#FBFCFE", edgecolor="#6F7F95",
        linewidth=1.4, linestyle="--", zorder=1
    )
    ax.add_patch(container)
    ax.text(3.30, 8.48,
            "FROZEN GEOMETRY-U-FNO  ·  THREE EVALUATIONS AT THE SAME (t,b)",
            fontsize=8.4, fontweight="bold", color="#53657D", ha="left")
    arrow(ax, (2.80, 7.72), (3.28, 7.72), color="#4472A8")

    # Three parallel model evaluations
    evals = [
        (3.35, "Perturbed field",
         r"$\mathcal{N}_\theta(q_{\mathrm{eq}}+v,t,b)$",
         "#EAF2FF", "#4472A8", "+"),
        (5.67, "Equilibrium field",
         r"$\mathcal{N}_\theta(q_{\mathrm{eq}},t,b)$",
         "#F1F4F9", "#53657D", r"$-$"),
        (7.99, "Neural tangent (JVP)",
         r"$D_q\mathcal{N}_\theta(q_{\mathrm{eq}},t,b)[v]$",
         "#F3EEFF", "#8064A2", r"$-$"),
    ]
    for x, title, formula, face, edge, sign in evals:
        box(ax, x, 7.10, 1.95, 0.92, title, formula,
            face=face, edge=edge, title_size=8.0, body_size=7.3,
            title_frac=0.72)
        # Output drops into a common signed sum bus
        arrow(ax, (x+0.975, 7.10), (x+0.975, 6.55), color=edge)
        ax.text(x+0.975, 6.68, sign, fontsize=9.0,
                color=edge, ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.3), zorder=5)

    # Common output bus and remainder
    ax.plot([4.325, 8.965], [6.55, 6.55], color="#8064A2", lw=1.3, zorder=2)
    arrow(ax, (8.965, 6.55), (10.45, 6.55), color="#8064A2")
    ax.text(8.60, 6.28, "JAX jax.jvp supplies the directional derivative",
            fontsize=7.1, color="#8064A2", ha="center")

    box(ax, 10.75, 6.02, 2.55, 1.18,
        "Nonlinear neural remainder",
        r"$R_\theta(v)=\mathcal{N}_\theta(q_{\mathrm{eq}}+v)$" + "\n" +
        r"$-\mathcal{N}_\theta(q_{\mathrm{eq}})$" + "\n" +
        r"$-D_q\mathcal{N}_\theta(q_{\mathrm{eq}})[v]$",
        face="#F3EEFF", edge="#8064A2", title_size=8.5, body_size=7.3)
    arrow(ax, (10.45, 6.55), (10.75, 6.55), color="#8064A2")

    # Finite-volume tangent branch
    box(ax, 0.45, 4.22, 2.35, 1.15,
        "Physical equilibrium depth",
        r"$h_0(x,y)=\eta_0-b(x,y)$" + "\ncellwise reference depth",
        face="#FFF3E8", edge="#B87942", title_size=8.8, body_size=7.9)
    box(ax, 3.35, 4.22, 2.05, 1.15,
        "Perturbation state",
        r"$v=[\delta h,\delta(hu),\delta(hv)]$",
        face="#EAF2FF", edge="#4472A8", title_size=8.8, body_size=7.7)
    box(ax, 5.95, 4.10, 2.15, 1.38,
        "Face reconstruction",
        "Cell-centred states\ncentred slopes\nboundary extrapolation",
        face="#EAF5F3", edge="#438477", title_size=8.8, body_size=7.4)
    box(ax, 8.65, 4.10, 2.15, 1.38,
        "Linearized flux balance",
        "Acoustic flux contribution\nwave-speed-based dissipation\nx- and y-flux differences",
        face="#EAF5F3", edge="#438477", title_size=8.6, body_size=7.25)
    box(ax, 11.35, 4.22, 1.95, 1.15,
        "FV physical tangent",
        r"$\mathcal{F}_{\mathrm{FV}}(v;h_0)$",
        face="#EAF5F3", edge="#438477", title_size=8.5, body_size=8.0)

    # Route the equilibrium-depth input above the perturbation box so the
    # two independent inputs remain visually distinct.
    ax.plot([2.80, 2.98, 2.98, 7.02],
            [4.92, 5.66, 5.66, 5.66],
            color="#B87942", linewidth=1.4, zorder=2)
    arrow(ax, (7.02, 5.66), (7.02, 5.48), color="#B87942")
    ax.text(4.90, 5.73, r"$h_0$ input", fontsize=7.1,
            color="#B87942", ha="center")
    arrow(ax, (5.40, 4.80), (5.95, 4.80), color="#4472A8")
    arrow(ax, (8.10, 4.80), (8.65, 4.80), color="#438477")
    arrow(ax, (10.80, 4.80), (11.35, 4.80), color="#438477")
    ax.text(7.95, 3.76,
            "Linearized finite-volume-inspired tangent; not a full nonlinear SWE finite-volume solver.",
            fontsize=7.7, color="#438477", ha="center")

    # Sum physical tangent and neural remainder
    node(ax, 14.05, 5.55, "+")
    arrow(ax, (13.30, 6.55), (14.05, 5.75), color="#8064A2")
    arrow(ax, (13.30, 4.80), (14.05, 5.35), color="#438477")
    box(ax, 14.55, 4.98, 2.95, 1.15,
        "Corrected vector field",
        r"$\mathcal{N}_{\mathrm{TC}}(v,t,b)$" + "\n" +
        r"$=\mathcal{F}_{\mathrm{FV}}(v;h_0)+R_\theta(v)$",
        face="#EAF2FF", edge="#4472A8", title_size=9.2, body_size=8.3)
    arrow(ax, (14.24, 5.55), (14.55, 5.55), color="#53657D")

    # Integration and reconstruction
    box(ax, 14.55, 3.32, 2.95, 0.98,
        "Time integration",
        "RK4 on perturbation v\nconfigured substeps",
        face="#F1F4F9", edge="#53657D", title_size=8.9, body_size=7.8)
    arrow(ax, (16.02, 4.98), (16.02, 4.30), color="#53657D")
    box(ax, 14.55, 2.02, 2.95, 0.88,
        "Reconstruct physical state",
        r"$q(t)=q_{\mathrm{eq}}+v(t)$",
        face="#EAF2FF", edge="#4472A8", title_size=8.8, body_size=8.8)
    arrow(ax, (16.02, 3.32), (16.02, 2.90), color="#53657D")

    # Ablation variants from the actual I2 script
    ax.plot([0.45, 13.45], [3.10, 3.10], color="#D8DEE8", lw=1.0)
    ax.text(0.48, 2.73, "REV-02I2 ABLATION VARIANTS",
            fontsize=8.2, fontweight="bold", color="#53657D")
    variants = [
        ("original", r"$\mathcal{N}_\theta(q_{\mathrm{eq}}+v)$",
         "#F1F4F9", "#53657D"),
        ("fixed", r"$\mathcal{N}_\theta(q_{\mathrm{eq}}+v)-\mathcal{N}_\theta(q_{\mathrm{eq}})$",
         "#F1F4F9", "#53657D"),
        ("fv_linear", r"$\mathcal{F}_{\mathrm{FV}}(v;h_0)$",
         "#EAF5F3", "#438477"),
        ("tc_cfo", r"$\mathcal{F}_{\mathrm{FV}}(v;h_0)+R_\theta(v)$",
         "#EAF2FF", "#4472A8"),
    ]
    for x, (name, formula, face, edge) in zip(
        [0.48, 3.72, 6.96, 10.20], variants
    ):
        box(ax, x, 1.25, 2.95, 0.92, name, formula,
            face=face, edge=edge, title_size=8.6, body_size=7.2,
            title_frac=0.72)

    ax.text(0.48, 0.62,
            "All four variants use the same frozen checkpoint. The correction changes the vector field; it does not retrain the neural network.",
            fontsize=7.9, color="#53657D", ha="left")
    ax.text(17.55, 0.24,
            "REV09X7D2C  |  source: rev02i2_tc_cfo_v1.py",
            fontsize=7.0, color="#8792A2", ha="right")

    png = out / "REV09X7D2C_physical_tangent_correction_v1.png"
    pdf = out / "REV09X7D2C_physical_tangent_correction_v1.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"PNG: {png}")
    print(f"PDF: {pdf}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path,
        default=Path("results/pof_revision/REV09X7D2C_tangent_correction_figure_v1")
    )
    args = parser.parse_args()
    make_figure(args.out)


if __name__ == "__main__":
    main()
