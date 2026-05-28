"""
make_mc2_table.py
-----------------
Generate a publication-quality table figure for MC2 cross-partition analysis.
Shows that within MC2, density is similar across GAT sub-groups,
but clust_std and betw_std reveal structurally distinct sub-groups.
"""

import os
import sys
# Run from project root so relative data/output paths resolve correctly
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

OUT_DIR = "results/experiment_gae/full_analysis"

# ── Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(OUT_DIR, "gat_within_km_summary.csv"))
# LaTeX MC2 (Dispersed/Transition, n=6198) corresponds to raw KMeans label C3
mc2 = df[df["KMeans Cluster"] == "C3"].reset_index(drop=True)

# ── Format values ──────────────────────────────────────────────────────────
col_labels = [
    "GAT\nSub-group", "N", "density\n(mean)", "avg_clustering\n(mean)",
    "clust_std\n(mean)", "betw_std\n(mean)"
]

rows = []
for _, r in mc2.iterrows():
    rows.append([
        r["GAT Sub-group"],
        int(r["N"]),
        f"{r['density (mean)']:.4f}",
        f"{r['avg_clustering (mean)']:.4f}",
        f"{r['clust_std (mean)']:.4f}",
        f"{r['betw_std (mean)']:.4f}",
    ])

# ── Color scheme ───────────────────────────────────────────────────────────
# Row colors for 4 GAT sub-groups
GAT_COLORS = ["#AED6F1", "#A9DFBF", "#F9E79F", "#F1948A"]
# Column highlighting: last 2 columns are "new indicators" → light yellow
NEW_INDICATOR_COL_BG = "#FFF9C4"   # light yellow for new indicators
NORMAL_COL_BG        = "#FFFFFF"

n_rows = len(rows)
n_cols = len(col_labels)

fig, ax = plt.subplots(figsize=(11, 3.8))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

# Column widths (proportional)
col_widths = [0.11, 0.08, 0.14, 0.18, 0.17, 0.17]
col_x = [0.05]
for w in col_widths[:-1]:
    col_x.append(col_x[-1] + w)

BOTTOM_MARGIN = 0.12   # space for annotations + legend
header_h = 0.18
row_h    = (1.0 - BOTTOM_MARGIN - header_h) / n_rows
header_y = 1.0 - header_h

# ── Draw header ────────────────────────────────────────────────────────────
for j, (label, x, w) in enumerate(zip(col_labels, col_x, col_widths)):
    is_new = j >= 4
    bg = "#F4D03F" if is_new else "#2C3E50"
    fc = "#000000" if is_new else "#FFFFFF"
    rect = FancyBboxPatch((x, header_y), w - 0.005, header_h - 0.02,
                           boxstyle="round,pad=0.005",
                           facecolor=bg, edgecolor="#CCCCCC", linewidth=0.8)
    ax.add_patch(rect)
    ax.text(x + w/2 - 0.003, header_y + header_h/2 - 0.01, label,
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=fc,
            linespacing=1.3)

# ── Draw data rows ─────────────────────────────────────────────────────────
for i, row in enumerate(rows):
    y = header_y - (i + 1) * row_h
    row_bg = GAT_COLORS[i]
    for j, (val, x, w) in enumerate(zip(row, col_x, col_widths)):
        is_new = j >= 4
        bg = "#FFF3CD" if is_new else row_bg
        rect = FancyBboxPatch((x, y + 0.01), w - 0.005, row_h - 0.015,
                               boxstyle="round,pad=0.003",
                               facecolor=bg, edgecolor="#CCCCCC", linewidth=0.6)
        ax.add_patch(rect)
        fw = "bold" if is_new else "normal"
        ax.text(x + w/2 - 0.003, y + row_h/2, str(val),
                ha="center", va="center", fontsize=9, fontweight=fw, color="#1A1A1A")

# ── Vertical separator before new indicator columns ────────────────────────
sep_x = col_x[4] - 0.01
ax.plot([sep_x, sep_x], [0.07, header_y + header_h - 0.02],
        color="#E67E22", linewidth=2.0, linestyle="--", zorder=5)

# ── Annotations ───────────────────────────────────────────────────────────
ann_y = BOTTOM_MARGIN * 0.65
ax.text(0.05 + sum(col_widths[:4])/2, ann_y,
        "← Metrics-based indicators (similar within MC2) →",
        ha="center", va="center", fontsize=8, color="#555555", style="italic")
ax.text(col_x[4] + sum(col_widths[4:])/2 - 0.003, ann_y,
        "← New distributional indicators →",
        ha="center", va="center", fontsize=8, color="#B7770D", fontweight="bold")

# ── Title ──────────────────────────────────────────────────────────────────
fig.suptitle(
    "MC2 Cross-Partition: GAT-GAE Sub-groups within KMeans Cluster MC2 (Dispersed / Transition, n=6,198)\n"
    "Density is similar across sub-groups; structural role heterogeneity (clust_std, betw_std) differs significantly",
    fontsize=9.5, y=1.01, color="#1A1A1A"
)

# ── Legend ────────────────────────────────────────────────────────────────
legend_patches = [
    mpatches.Patch(facecolor=GAT_COLORS[i], edgecolor="#999999",
                   label=f"GAT Sub-group C{i}") for i in range(4)
]
legend_patches.append(
    mpatches.Patch(facecolor="#FFF3CD", edgecolor="#E67E22",
                   label="New distributional indicators")
)
ax.legend(handles=legend_patches, loc="lower right",
          bbox_to_anchor=(1.0, -0.08), ncol=5, fontsize=7.5,
          framealpha=0.9, edgecolor="#CCCCCC")

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "mc2_cross_partition_table.png")
plt.savefig(out_path, dpi=180, bbox_inches="tight")
plt.close()
print(f"Saved → {out_path}")
