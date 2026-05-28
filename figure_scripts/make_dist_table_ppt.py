"""
Generate a PPT-ready table image for 8 distributional indicators.
Layout:
  - Top:    3-column table (Base Metric | Measure | What It Captures)
  - Bottom: Brief explanation of Std / Gini / Max
Output: results/experiment_gae/full_analysis/dist_indicators_table.png
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os, sys
# Run from project root so output paths resolve correctly
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT = "results/experiment_gae/full_analysis"
os.makedirs(OUT, exist_ok=True)

# ── Table data: (Base Metric, Measure type, Description) ─────────────────────
table_data = [
    ("Betweenness",         "Std",  "Spread of passing control across all players"),
    ("Betweenness",         "Max",  "One player's dominance in key passing routes"),
    ("Betweenness",         "Gini", "Overall inequality of passing control"),
    ("Clustering Coeff",    "Std",  "Variation in local triangle involvement"),
    ("PageRank",            "Gini", "Inequality of passing influence across squad"),
    ("PageRank",            "Max",  "Influence held by the most central player"),
    ("Closeness",           "Std",  "Variation in how quickly each player reaches others"),
    ("Weighted Outdegree",  "Std",  "Variation in pass volume per player"),
]

# Measure-type color coding
measure_colors = {
    "Std":  "#4472C4",   # blue
    "Gini": "#ED7D31",   # orange
    "Max":  "#70AD47",   # green
}

# ── Figure: two stacked panels ────────────────────────────────────────────────
fig = plt.figure(figsize=(9.5, 6.2), facecolor="white")

# Title
fig.text(0.5, 0.975,
         "8 Distributional Indicators (GAT-detected)",
         ha="center", va="top",
         fontsize=12.5, fontweight="bold", color="#1a1a1a")

# Panel 1: table  (left=0.02, bottom=0.30, width=0.96, height=0.65)
ax_t = fig.add_axes([0.02, 0.30, 0.96, 0.65])
ax_t.set_xlim(0, 1)
ax_t.set_ylim(0, 1)
ax_t.axis("off")

# Panel 2: note   (left=0.02, bottom=0.02, width=0.96, height=0.26)
ax_n = fig.add_axes([0.02, 0.02, 0.96, 0.26])
ax_n.set_xlim(0, 1)
ax_n.set_ylim(0, 1)
ax_n.axis("off")

# ── Column layout ─────────────────────────────────────────────────────────────
col_x = [0.0,  0.26, 0.37]   # left edges
col_w = [0.26, 0.11, 0.63]   # widths  (sum = 1.0)

n_rows = len(table_data)
row_h  = 1.0 / (n_rows + 1)  # +1 for header row


def draw_cell(ax, x, y, w, h, text,
              bg="#FFFFFF", fg="#1a1a1a",
              fontsize=9.5, bold=False):
    """Draw a filled rectangle + left-aligned text."""
    rect = mpatches.Rectangle(
        (x, y), w, h,
        linewidth=0.5, edgecolor="#CCCCCC", facecolor=bg
    )
    ax.add_patch(rect)
    ax.text(x + 0.013, y + h * 0.5, text,
            fontsize=fontsize, fontweight="bold" if bold else "normal",
            color=fg, va="center", ha="left")


# ── Header row ────────────────────────────────────────────────────────────────
hy = 1.0 - row_h
for cx, cw, hdr in zip(col_x, col_w, ["Base Metric", "Measure", "What It Captures"]):
    draw_cell(ax_t, cx, hy, cw, row_h, hdr,
              bg="#2C4770", fg="white", fontsize=10, bold=True)

# ── Data rows ─────────────────────────────────────────────────────────────────
for r, (metric, measure, desc) in enumerate(table_data):
    ry  = hy - (r + 1) * row_h
    rbg = "white" if r % 2 == 0 else "#F4F4F4"

    draw_cell(ax_t, col_x[0], ry, col_w[0], row_h, metric,
              bg=rbg, bold=True, fontsize=9.5)
    draw_cell(ax_t, col_x[1], ry, col_w[1], row_h, measure,
              bg=rbg, fg=measure_colors[measure], bold=True, fontsize=9.5)
    draw_cell(ax_t, col_x[2], ry, col_w[2], row_h, desc,
              bg=rbg, fontsize=9)

# ── Note panel ────────────────────────────────────────────────────────────────
# Background rounded box
bg_box = mpatches.FancyBboxPatch(
    (0.005, 0.06), 0.990, 0.88,
    boxstyle="round,pad=0.01",
    linewidth=0.8, edgecolor="#AAAAAA", facecolor="#EEF3FA"
)
ax_n.add_patch(bg_box)

ax_n.text(0.016, 0.91, "Statistical Measures:",
          fontsize=9.5, fontweight="bold", color="#1a1a1a", va="top")

notes = [
    ("Std",  "#4472C4",
     "Standard Deviation — spread of values; larger = greater role differentiation across players"),
    ("Gini", "#ED7D31",
     "Gini Coefficient  — inequality index; 0 = all players equal,  1 = one player monopolizes"),
    ("Max",  "#70AD47",
     "Maximum Value     — peak of one player; higher = more dominant individual"),
]
for i, (label, color, desc) in enumerate(notes):
    y = 0.70 - i * 0.28
    ax_n.text(0.018, y, f"{label}:", fontsize=9, fontweight="bold",
              color=color, va="top")
    ax_n.text(0.078, y, desc, fontsize=8.8, color="#333333", va="top")

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = os.path.join(OUT, "dist_indicators_table.png")
plt.savefig(out_path, dpi=180, bbox_inches="tight",
            facecolor="white", edgecolor="none")
plt.close()
print(f"Saved → {out_path}")
