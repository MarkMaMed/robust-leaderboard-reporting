import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import numpy as np
from pathlib import Path

import argparse
_parser = argparse.ArgumentParser(description="Redraw manuscript Figures 1-3.")
_parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "out")
OUT_DIR = _parser.parse_args().output if __name__ == "__main__" else Path(__file__).resolve().parent / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Low-saturation academic palette cross-checked against:
# ColorBrewer/MetBrewer low-saturation academic palette specification
# and muted steel-blue / sage-teal / terracotta academic styling
PAL = {
    "slate_blue": "#4E728A",      # HSL(204, 28%, 42%) - primary / shared / cut 1
    "slate_light": "#8CA7BA",     # HSL(205, 25%, 64%) - surviving qualifying band
    "sage_teal": "#5B8A7E",       # HSL(165, 21%, 45%) - secondary / cut 2
    "terracotta": "#A86454",      # HSL(11, 33%, 49%)  - failure / unattainable
    "stone_gray": "#8D969E",      # HSL(208, 8%, 59%)  - separate / neutral
    "track_bg": "#E4EAEF",        # subtle domain track
    "node_fill": "#EFF3F6",       # subtle node interior
    "ink": "#242E36",             # dark slate ink
    "muted_ink": "#4E5D68",       # secondary label ink
    "grid": "#E7ECF0",            # subtle theme_bw gridline
    "frame": "#5A6872",           # theme_bw thin panel frame
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.edgecolor": PAL["frame"],
    "axes.linewidth": 0.8,
    "xtick.color": PAL["ink"],
    "ytick.color": PAL["ink"],
    "text.color": PAL["ink"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_both(fig, stem: str):
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)


def draw_fig1_common():
    """
    Figure 1: Shared-entrant coupling and reportable list size.
    Template references:
      - Panels A & B: minimalist geometric layout with theme_bw frame (【103】哑铃图 / 机器学习绘图模板)
      - Panel C: paired horizontal grouped bar layout (分组分面条形图 & 【109】CNS级柱状图)
    Strict guardrails: minimal text, zero result prose inside canvas, low-saturation palette.
    """
    fig = plt.figure(figsize=(8.8, 2.55), dpi=300)
    # Explicit matched axes positions [left, bottom, width, height] so all 3 frames align cleanly!
    h_box = 0.66
    y_bot = 0.24
    axA = fig.add_axes([0.02, y_bot, 0.30, h_box])
    axB = fig.add_axes([0.385, y_bot, 0.195, h_box])
    axC = fig.add_axes([0.675, y_bot, 0.305, h_box])

    # --- Panel A: Linear order and two incompatible cuts (true equal aspect!) ---
    # Box aspect ratio = (0.30 * 8.8) / (0.66 * 2.55) = 2.64 / 1.683 = 1.5686
    axA.set_xlim(0.0, 5.0)
    axA.set_ylim(-1.55, 1.64)
    axA.set_aspect("equal", adjustable="box")
    axA.set_facecolor("white")
    for sp in ["top", "right", "bottom", "left"]:
        axA.spines[sp].set_color(PAL["frame"])
        axA.spines[sp].set_linewidth(0.75)
    axA.set_xticks([])
    axA.set_yticks([])

    # Direction arrow cleanly between Best and Worst
    axA.text(0.32, 1.12, "Best", va="center", ha="left", fontsize=8.4, color=PAL["muted_ink"])
    axA.text(4.68, 1.12, "Worst", va="center", ha="right", fontsize=8.4, color=PAL["muted_ink"])
    axA.annotate(
        "", xy=(3.78, 1.12), xytext=(1.12, 1.12),
        arrowprops=dict(arrowstyle="-|>", color=PAL["stone_gray"], lw=1.0, mutation_scale=10),
    )

    # Horizontal track & 4 perfectly circular method nodes
    xs = [0.75, 1.92, 3.08, 4.25]
    axA.plot([xs[0], xs[-1]], [0.05, 0.05], color=PAL["track_bg"], lw=2.2, zorder=1)
    for x, lab in zip(xs, ["$b$", "$a$", "$d$", "$c$"]):
        c = patches.Circle((x, 0.05), radius=0.31, facecolor=PAL["node_fill"],
                           edgecolor=PAL["frame"], lw=1.0, zorder=3)
        axA.add_patch(c)
        axA.text(x, 0.05, lab, ha="center", va="center", fontsize=11, color=PAL["ink"], zorder=4)

    # Cut 1 between b and a
    c1 = 0.5 * (xs[0] + xs[1])
    axA.plot([c1, c1], [-0.62, 0.72], color=PAL["slate_blue"], lw=1.9, zorder=5)
    axA.scatter([c1], [0.05], marker="D", s=44, color=PAL["slate_blue"], zorder=6)
    axA.text(c1, -0.98, "$(a,b)$", ha="center", va="center", fontsize=8.8, color=PAL["slate_blue"], fontweight="bold")

    # Cut 2 between d and c
    c2 = 0.5 * (xs[2] + xs[3])
    axA.plot([c2, c2], [-0.62, 0.72], color=PAL["sage_teal"], lw=1.9, zorder=5)
    axA.scatter([c2], [0.05], marker="D", s=44, color=PAL["sage_teal"], zorder=6)
    axA.text(c2, -0.98, "$(c,d)$", ha="center", va="center", fontsize=8.8, color=PAL["sage_teal"], fontweight="bold")

    axA.set_title("A", loc="left", fontsize=11, fontweight="bold", pad=6, color=PAL["ink"])

    # --- Panel B: 2x2 attainable vs unattainable shift lattice (true square!) ---
    # Box aspect ratio = (0.195 * 8.8) / (0.66 * 2.55) = 1.716 / 1.683 ≈ 1.02 (square!)
    axB.set_xlim(-1.42, 0.42)
    axB.set_ylim(-1.42, 0.42)
    axB.set_xticks([-1, 0])
    axB.set_yticks([-1, 0])
    axB.set_xticklabels(["$-1$", "$0$"], fontsize=8.5)
    axB.set_yticklabels(["$-1$", "$0$"], fontsize=8.5)
    axB.set_xlabel(r"$\Delta(a,b)$", fontsize=9, labelpad=3)
    axB.set_ylabel(r"$\Delta(c,d)$", fontsize=9, labelpad=2)
    axB.grid(True, color=PAL["grid"], lw=0.6, zorder=0)
    axB.set_aspect("equal", adjustable="box")

    sq = patches.Rectangle((-1, -1), 1, 1, fill=False, edgecolor=PAL["stone_gray"],
                           linestyle="--", linewidth=0.9, alpha=0.65, zorder=1)
    axB.add_patch(sq)

    axB.scatter([0], [0], s=68, color=PAL["stone_gray"], edgecolor="white", lw=0.8, zorder=4)
    axB.scatter([-1], [0], s=68, color=PAL["slate_blue"], edgecolor="white", lw=0.8, zorder=4)
    axB.scatter([0], [-1], s=68, color=PAL["sage_teal"], edgecolor="white", lw=0.8, zorder=4)
    axB.scatter([-1], [-1], s=76, marker="X", color=PAL["terracotta"], lw=0.6, zorder=4)

    handles_B = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PAL["slate_blue"],
               markeredgecolor="white", markersize=6.2, label="Attainable"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor=PAL["terracotta"],
               markeredgecolor=PAL["terracotta"], markersize=6.2, label="Unattainable"),
    ]
    axB.legend(handles=handles_B, loc="upper center", bbox_to_anchor=(0.5, -0.24),
               ncol=2, frameon=False, fontsize=8.0, handletextpad=0.25, columnspacing=0.9)
    axB.set_title("B", loc="left", fontsize=11, fontweight="bold", pad=6, color=PAL["ink"])

    # --- Panel C: Paired horizontal bar comparison (【109】/ 分组分面条形图 style) ---
    groups = ["1 entrant +\n1 exit", "1 entrant"]
    sep_vals = [333, 364]
    shr_vals = [365, 404]
    y = np.arange(len(groups))
    h = 0.30

    axC.xaxis.grid(True, color=PAL["grid"], lw=0.65, zorder=0)
    axC.set_axisbelow(True)

    b_sep = axC.barh(y + h / 2 + 0.02, sep_vals, height=h, color=PAL["stone_gray"],
                     edgecolor="none", label="Separate", zorder=3)
    b_shr = axC.barh(y - h / 2 - 0.02, shr_vals, height=h, color=PAL["slate_blue"],
                     edgecolor="none", label="Shared", zorder=3)

    for bars, col in [(b_sep, PAL["muted_ink"]), (b_shr, PAL["slate_blue"])]:
        for bar in bars:
            w = bar.get_width()
            axC.text(w + 7, bar.get_y() + bar.get_height() / 2, f"{int(w)}",
                     va="center", ha="left", fontsize=8.5, fontweight="bold", color=col)

    axC.set_yticks(y)
    axC.set_yticklabels(groups, fontsize=8.5)
    axC.set_xlim(0, 470)
    axC.set_xticks([0, 100, 200, 300, 400])
    axC.tick_params(axis="x", labelsize=8.5)
    axC.tick_params(axis="y", length=0)
    axC.set_xlabel("Reportable comparisons", fontsize=9, labelpad=3)
    axC.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2,
               frameon=False, fontsize=8.0, handlelength=1.1, columnspacing=1.2)
    axC.set_title("C", loc="left", fontsize=11, fontweight="bold", pad=6, color=PAL["ink"])

    save_both(fig, "common")


def draw_fig2_cells():
    """
    Figure 2: Six comparisons under Theorem 7 (r=6, one differing score).
    Template reference: 【103】SCI科研绘图--哑铃图 (horizontal interval track + dumbbell dots + theme_bw frame).
    Strict guardrails: minimal text, zero result prose inside canvas, low-saturation palette.
    """
    r = 6
    j = 3  # ceil(r/2)
    rows = []
    for i in range(1, r + 1):
        x_start = (2 * r - j + i - 0.25) / (4 * r)
        x_end = (2 * r - j + i) / (4 * r)
        rows.append((f"$A_{i} \\to B$", x_start, x_end))

    fig, ax = plt.subplots(figsize=(6.2, 2.55), dpi=300)
    ax.set_facecolor("white")
    ax.xaxis.grid(True, color=PAL["grid"], lw=0.65, zorder=0)
    ax.set_axisbelow(True)

    y_pos = np.arange(len(rows))[::-1]
    x_min, x_max = 3 / 8, 5 / 8

    for y, (lab, xs, xe) in zip(y_pos, rows):
        ax.plot([x_min, x_max], [y, y], color=PAL["track_bg"], lw=2.0, solid_capstyle="butt", zorder=1)
        if xe < x_max - 1e-9:
            ax.plot([xe, x_max], [y, y], color=PAL["slate_light"], lw=4.2, solid_capstyle="butt", zorder=2)
        ax.plot([xs, xe], [y, y], color=PAL["terracotta"], lw=6.5, solid_capstyle="butt", zorder=3)
        ax.scatter([xs, xe], [y, y], s=26, color=PAL["terracotta"], edgecolor="white", lw=0.6, zorder=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r_[0] for r_ in rows], fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(x_min - 0.008, x_max + 0.008)
    ax.set_ylim(-0.60, len(rows) - 0.40)
    ax.set_xticks([3/8, 7/16, 1/2, 9/16, 5/8])
    ax.set_xticklabels(["$3/8$", "$7/16$", "$1/2$", "$9/16$", "$5/8$"], fontsize=8.8)
    ax.set_xlabel("Weight on metric 1 ($w_1$)", fontsize=9.2, labelpad=4)

    handles = [
        Line2D([0], [0], color=PAL["terracotta"], lw=5.5, marker="o", markersize=4.5,
               markerfacecolor=PAL["terracotta"], markeredgecolor="white", label="Failure"),
        Line2D([0], [0], color=PAL["slate_light"], lw=4.2, label="Surviving"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
              frameon=False, fontsize=8.4, handlelength=1.8, columnspacing=1.8)

    save_both(fig, "cells")


def draw_fig3_readers():
    """
    Figure 3: Four disjoint comparisons under Proposition 4 (h=4).
    Template reference: 【103】SCI科研绘图--哑铃图 (twin visual grammar to Figure 2).
    Strict guardrails: minimal text, zero result prose inside canvas, low-saturation palette.
    """
    h = 4
    rows = []
    for i in range(h):
        xs = (2 * i) / (2 * h)
        xe = (2 * i + 1) / (2 * h)
        rows.append((f"$a_{i} \\to b_{i}$", xs, xe))

    fig, ax = plt.subplots(figsize=(6.2, 2.2), dpi=300)
    ax.set_facecolor("white")
    ax.xaxis.grid(True, color=PAL["grid"], lw=0.65, zorder=0)
    ax.set_axisbelow(True)

    y_pos = np.arange(len(rows))[::-1]
    for y, (lab, xs, xe) in zip(y_pos, rows):
        ax.plot([0.0, 1.0], [y, y], color=PAL["track_bg"], lw=2.0, solid_capstyle="butt", zorder=1)
        ax.plot([xe, 1.0], [y, y], color=PAL["slate_light"], lw=4.4, solid_capstyle="butt", zorder=2)
        ax.plot([xs, xe], [y, y], color=PAL["terracotta"], lw=6.8, solid_capstyle="butt", zorder=3)
        ax.scatter([xs, xe], [y, y], s=30, color=PAL["terracotta"], edgecolor="white", lw=0.6, zorder=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r_[0] for r_ in rows], fontsize=9.2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.025, 1.025)
    ax.set_ylim(-0.60, len(rows) - 0.40)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1"], fontsize=8.8)
    ax.set_xlabel("Weight on criterion 2 ($w_2$)", fontsize=9.2, labelpad=4)

    handles = [
        Line2D([0], [0], color=PAL["terracotta"], lw=5.5, marker="o", markersize=4.5,
               markerfacecolor=PAL["terracotta"], markeredgecolor="white", label="Failure"),
        Line2D([0], [0], color=PAL["slate_light"], lw=4.2, label="Surviving"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
              frameon=False, fontsize=8.4, handlelength=1.8, columnspacing=1.8)

    save_both(fig, "readers")


if __name__ == "__main__":
    draw_fig1_common()
    draw_fig2_cells()
    draw_fig3_readers()
    print("Redrawn all 3 figures to:", OUT_DIR)
