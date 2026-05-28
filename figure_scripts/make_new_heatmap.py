"""
make_new_heatmap.py
-------------------
Generates an updated GAT-GAE cluster profile heatmap combining:
  - 8 valid distributional indicators (GAT-detected, left panel)
  - 6 traditional aggregate metrics (right panel)
Adds tactical style names to each cluster row.

Output: latex/section5_3_result_v2/gae_k4_heatmap.png  (overwrites old)
"""

import os
import sys
# Run from project root so relative data paths resolve correctly
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import matplotlib.font_manager as fm

# Register and use Microsoft YaHei for CJK support
_msyh_path = r"C:\Windows\Fonts\msyh.ttc"
if os.path.exists(_msyh_path):
    fm.fontManager.addfont(_msyh_path)
    plt.rcParams["font.family"] = "Microsoft YaHei"

# ── Paths ─────────────────────────────────────────────────────────────────
OUT_DIR  = "latex/section5_3_result_v2"
DIST_CSV = "results/experiment_gae/gae_k4_dist_profile_zscore.csv"
MET_CSV  = "results/experiment_gae/gae_k4_metric_profile_zscore.csv"
OUT_FILE = os.path.join(OUT_DIR, "gae_k4_heatmap.png")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────
dist_df = pd.read_csv(DIST_CSV, index_col=0)
met_df  = pd.read_csv(MET_CSV,  index_col=0)

# Keep only 8 valid distributional indicators (drop invalid degree_ratio columns)
VALID_DIST = [
    "betweenness_std", "betweenness_max", "betweenness_gini",
    "clust_coeff_std",
    "pagerank_gini", "pagerank_max",
    "closeness_std",
    "weighted_outdeg_std",
]
dist_df = dist_df[VALID_DIST]

# ── Cluster sizes ──────────────────────────────────────────────────────────
CLUSTER_N = {0: 2953, 1: 5339, 2: 2601, 3: 5302}

# ── Tactical style names ───────────────────────────────────────────────────
# Based on combined analysis of 6 metrics + 8 distributional indicators:
# C0: High avg_clust + high clust_std + low betw → multiple local triangle groups
# C1: Low across all → sparse, uniform, direct play
# C2: Highest density + avg_clust + extreme betw_std/max → single-hub dense network
# C3: Average metrics, moderate betw hierarchy, high pagerank_gini → balanced
TACTICAL = {
    0: "Multi-Hub Positional Play",
    1: "Sparse Uniform Direct",
    2: "Dense Single-Hub Build-up",
    3: "Balanced Transitional",
}
TACTICAL_ZH = {
    0: "多核位置战术",
    1: "稀疏均质直接型",
    2: "密集单核驱动型",
    3: "平衡过渡型",
}

# ── Short display labels ───────────────────────────────────────────────────
DIST_LABELS = [
    "Betw.\nStd", "Betw.\nMax", "Betw.\nGini",
    "CC\nStd",
    "PR\nGini", "PR\nMax",
    "Clos.\nStd", "Outdeg\nStd",
]
MET_LABELS = [
    "Density", "Deg.\nCent.", "Avg\nClust.",
    "Pass\nWt.", "Entropy", "Pass\nFlow",
]

# ── Figure setup ───────────────────────────────────────────────────────────
K   = 4
N_D = len(VALID_DIST)   # 8
N_M = len(met_df.columns)  # 6

# GridSpec: [left panel | divider | right panel | colorbar]
fig = plt.figure(figsize=(17, 5.2))
gs  = gridspec.GridSpec(
    1, 4,
    width_ratios=[N_D, 0.15, N_M, 0.55],
    wspace=0.03,
    left=0.24, right=0.96, top=0.82, bottom=0.22,
)
ax_dist = fig.add_subplot(gs[0])
ax_div  = fig.add_subplot(gs[1])
ax_met  = fig.add_subplot(gs[2])
ax_cb   = fig.add_subplot(gs[3])

CMAP = "RdYlGn"
VMIN, VMAX = -2.0, 2.0
norm = Normalize(vmin=VMIN, vmax=VMAX)

cluster_row_labels = [
    f"C{i}  (n={CLUSTER_N[i]:,})"
    for i in range(K)
]

# ── Draw left panel (distributional) ──────────────────────────────────────
im_d = ax_dist.imshow(
    dist_df.values, cmap=CMAP, aspect="auto", vmin=VMIN, vmax=VMAX
)
ax_dist.set_xticks(range(N_D))
ax_dist.set_xticklabels(DIST_LABELS, fontsize=8.5, ha="center")
ax_dist.set_yticks(range(K))
ax_dist.set_yticklabels(cluster_row_labels, fontsize=8.5, va="center", linespacing=1.4)
ax_dist.tick_params(axis="x", top=False, bottom=True, pad=4)
ax_dist.tick_params(axis="y", left=False, pad=6)

# Cell annotations
for i in range(K):
    for j in range(N_D):
        val = dist_df.values[i, j]
        txt_color = "black" if abs(val) < 1.3 else "white"
        ax_dist.text(j, i, f"{val:+.2f}", ha="center", va="center",
                     fontsize=7.5, color=txt_color, fontweight="bold")

# Section header
ax_dist.set_title("← 8 Distributional Indicators (GAT-detected) →",
                  fontsize=9, pad=6, style="italic", color="#1a5276")

# ── Draw divider (blank axis with vertical line) ──────────────────────────
ax_div.set_visible(False)
fig.add_artist(plt.Line2D(
    [ax_dist.get_position().x1 + 0.002,
     ax_dist.get_position().x1 + 0.002],
    [0.18, 0.88],
    transform=fig.transFigure,
    color="black", linewidth=2.5, clip_on=False,
))

# ── Draw right panel (metrics) ─────────────────────────────────────────────
im_m = ax_met.imshow(
    met_df.values, cmap=CMAP, aspect="auto", vmin=VMIN, vmax=VMAX
)
ax_met.set_xticks(range(N_M))
ax_met.set_xticklabels(MET_LABELS, fontsize=8.5, ha="center")
ax_met.set_yticks([])
ax_met.tick_params(axis="x", top=False, bottom=True, pad=4)

# Cell annotations
for i in range(K):
    for j in range(N_M):
        val = met_df.values[i, j]
        txt_color = "black" if abs(val) < 1.3 else "white"
        ax_met.text(j, i, f"{val:+.2f}", ha="center", va="center",
                    fontsize=7.5, color=txt_color, fontweight="bold")

ax_met.set_title("← 6 Aggregate Metrics →",
                 fontsize=9, pad=6, style="italic", color="#1a5276")

# ── Colorbar ───────────────────────────────────────────────────────────────
sm = ScalarMappable(cmap=CMAP, norm=norm)
sm.set_array([])
cb = plt.colorbar(sm, cax=ax_cb)
cb.set_label("Z-score", fontsize=9)
cb.ax.tick_params(labelsize=8)

# ── Overall title ──────────────────────────────────────────────────────────
fig.suptitle(
    "GAT-GAE Unsupervised Cluster Profiles (K=4) — Tactical Style Naming\n"
    "Z-score normalized across all 16,195 team-match samples",
    fontsize=11, fontweight="bold", y=0.97,
)

# ── Save ───────────────────────────────────────────────────────────────────
plt.savefig(OUT_FILE, dpi=180, bbox_inches="tight", facecolor="white")
plt.close()
print(f"Saved → {OUT_FILE}")
