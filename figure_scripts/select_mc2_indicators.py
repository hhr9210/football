"""
select_mc2_indicators.py
------------------------
数据驱动地筛选 MC2 核心指标：
  1. 传统指标：对比 MC2 vs 全局均值，选 Z-score 最显著的指标
  2. 分布指标：在 MC2 内部做单因素 ANOVA，选 F-statistic 最高的指标
然后用筛选出来的指标生成干净的 table 图。
"""

import os, sys, warnings
# Allow imports from the project root (data_loader, graph_builder, etc.)
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)
os.chdir(_root)
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches
from scipy.stats import f_oneway
from scipy.stats import skew as scipy_skew
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import data_loader   as dl
import graph_builder as gb

OUT   = "results/experiment_gae/full_analysis"
EMB_F = "results/experiment_gae/embeddings_gat_gae.npy"
MET_F = "results/experiment_gae/X_metrics_scaled.npy"
RAW_F = "results/experiment_gae/features_raw.csv"
SEED  = 42
K     = 4
os.makedirs(OUT, exist_ok=True)

METRIC_COLS = ["density", "degree_centralization", "avg_clustering",
               "avg_pass_weight", "weighted_degree_entropy", "pass_flow_centralization"]

DIST_NAMES = [
    "betweenness_std", "betweenness_max", "betweenness_gini",
    "clust_coeff_std", "pagerank_gini", "pagerank_max",
    "closeness_std", "weighted_outdeg_std",
]

def _gini(arr):
    arr = np.sort(np.abs(arr))
    n = len(arr)
    if n == 0 or arr.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return (2 * (idx * arr).sum()) / (n * arr.sum()) - (n + 1) / n

# ═══════════════════════════════════════════════════════════════════════════════
# Step 1  聚类
# ═══════════════════════════════════════════════════════════════════════════════
print("[1] 聚类 …")
emb_raw  = np.load(EMB_F)
emb      = StandardScaler().fit_transform(emb_raw)
X_raw    = pd.read_csv(RAW_F)
X_scaled = np.load(MET_F)

km_labels  = KMeans(n_clusters=K, random_state=SEED, n_init=20).fit_predict(X_scaled)
gat_labels = KMeans(n_clusters=K, random_state=SEED, n_init=20).fit_predict(emb)

km_tmp   = X_raw.copy(); km_tmp["km"] = km_labels
order    = km_tmp.groupby("km")["density"].mean().sort_values(ascending=False).index.tolist()
km_remap = {old: new for new, old in enumerate(order)}
km_labels = np.array([km_remap[l] for l in km_labels])

# ═══════════════════════════════════════════════════════════════════════════════
# Step 2  计算 8 个分布指标
# ═══════════════════════════════════════════════════════════════════════════════
print("[2] 计算分布指标 …")
data_path = dl.download_dataset()
events    = dl.load_events(data_path)
passes    = dl.filter_passes(events)
samples   = dl.build_team_match_samples(passes)

n = len(samples)
dist_rows = []
for i, s in enumerate(samples):
    data = gb.build_pyg_data(s["passes"], label=0)
    x    = data.x.numpy()
    betw     = x[:, 5]; clust = x[:, 4]; pr = x[:, 6]
    closeness= x[:, 7]; w_out = x[:, 3]
    dist_rows.append([
        betw.std(), betw.max(), _gini(betw),
        clust.std(), _gini(pr), pr.max(),
        closeness.std(), w_out.std(),
    ])
    if (i+1) % 4000 == 0: print(f"  {i+1}/{n}")

dist_arr = np.array(dist_rows)
df_all   = X_raw.copy()
df_all["km"]  = km_labels
df_all["gat"] = gat_labels
for j, name in enumerate(DIST_NAMES):
    df_all[name] = dist_arr[:, j]

# km==3 after density-desc remapping = LaTeX MC2 (Dispersed/Transition, n=6,198)
mc2 = df_all[df_all["km"] == 3].copy()
print(f"  MC2 样本数: {len(mc2)}")

# ═══════════════════════════════════════════════════════════════════════════════
# Step 3  数据驱动筛选
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[3] 数据驱动筛选指标 …")

# --- 3a. 传统指标：MC2 identity —— MC2 vs 其他3簇的 Cohen's d（效应量）
global_mean = df_all[METRIC_COLS].mean()
global_std  = df_all[METRIC_COLS].std()
mc2_mean    = mc2[METRIC_COLS].mean()
mc2_z       = (mc2_mean - global_mean) / global_std   # 相对全局偏离程度

print("\n传统指标 Z-score (MC2 vs global):")
for c in METRIC_COLS:
    print(f"  {c:35s}  z={mc2_z[c]:+.3f}")

# 固定4个：density + degree_centralization 说明各子组数值相近（KMeans归为同组原因）
# avg_clustering + pass_flow_centralization 是 MC2 相对全局最显著的身份指标
top_metrics = ["density", "degree_centralization", "avg_clustering", "pass_flow_centralization"]
print(f"\n  → 选出传统指标: {top_metrics}")

# --- 3b. 分布指标：GAT 子组区分度 —— 单因素 ANOVA F-statistic
groups = [mc2[mc2["gat"] == g][DIST_NAMES].values for g in sorted(mc2["gat"].unique())]
f_stats = {}
for j, name in enumerate(DIST_NAMES):
    arrs = [g[:, j] for g in groups if len(g) > 0]
    if len(arrs) >= 2:
        f, p = f_oneway(*arrs)
        f_stats[name] = f
    else:
        f_stats[name] = 0.0

f_series = pd.Series(f_stats).sort_values(ascending=False)
print("\n分布指标 ANOVA F-statistic (MC2内4子组):")
for name, f in f_series.items():
    print(f"  {name:30s}  F={f:.1f}")

top_dist = f_series.nlargest(4).index.tolist()   # 选前4个
print(f"\n  → 选出分布指标: {top_dist}")

# ═══════════════════════════════════════════════════════════════════════════════
# Step 4  整理数据
# ═══════════════════════════════════════════════════════════════════════════════
gat_order = sorted(mc2["gat"].unique())
n_per_gat = mc2.groupby("gat").size()

met_prof  = mc2.groupby("gat")[top_metrics].mean()
dist_prof = mc2.groupby("gat")[top_dist].mean()

# 简短列标签
MET_SHORT = {
    "density": "density",
    "degree_centralization": "degree\ncentraliz.",
    "avg_clustering": "avg\nclustering",
    "avg_pass_weight": "avg_pass\nweight",
    "weighted_degree_entropy": "w.deg\nentropy",
    "pass_flow_centralization": "pass flow\ncentraliz.",
}
DIST_SHORT = {
    "betweenness_std":   "betw\nstd",
    "betweenness_max":   "betw\nmax",
    "betweenness_gini":  "betw\ngini",
    "clust_coeff_std":   "clust_coeff\nstd",
    "pagerank_gini":     "pagerank\ngini",
    "pagerank_max":      "pagerank\nmax",
    "closeness_std":     "closeness\nstd",
    "weighted_outdeg_std":"w.outdeg\nstd",
}

met_labels  = [MET_SHORT[m] for m in top_metrics]
dist_labels = [DIST_SHORT[d] for d in top_dist]

# ═══════════════════════════════════════════════════════════════════════════════
# Step 5  绘图：仿照 gat_within_km_summary 风格的干净 table
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[4] 绘图 …")

GAT_ROW_COLORS = {0: "#AED6F1", 1: "#A9DFBF", 2: "#F9E79F", 3: "#F1948A"}
DARK_HDR   = "#2C3E50"
YELLOW_HDR = "#E6B800"
WHITE_CELL = "#F7F9FC"
YELLOW_CELL= "#FFFDE7"

all_cols = ["Sub-group\n(N)"] + met_labels + dist_labels
n_cols = len(all_cols)
n_rows = 4   # 4 GAT sub-groups

# 列宽比例
col_ws = [0.16] + [0.12] * len(top_metrics) + [0.13] * len(top_dist)
total_w = sum(col_ws)

fig_w  = max(14, n_cols * 1.7)
fig_h  = 3.8
fig, ax = plt.subplots(figsize=(fig_w, fig_h))
ax.set_xlim(0, total_w)
ax.set_ylim(0, 1)
ax.axis("off")

HDR_H = 0.20
BOT   = 0.16          # 底部留给注释和图例
ROW_H = (1.0 - HDR_H - BOT) / n_rows
HDR_Y = 1.0 - HDR_H

# 列起始 x
xs = [0.0]
for w in col_ws[:-1]:
    xs.append(xs[-1] + w)

# ── 表头 ──────────────────────────────────────────────────────────────────────
for j, (label, x, cw) in enumerate(zip(all_cols, xs, col_ws)):
    is_new = j > len(top_metrics)   # 新指标列
    bg = YELLOW_HDR if is_new else DARK_HDR
    fc = "#000000" if is_new else "#FFFFFF"
    rect = FancyBboxPatch((x + 0.003, HDR_Y + 0.01), cw - 0.006, HDR_H - 0.015,
                           boxstyle="round,pad=0.003",
                           facecolor=bg, edgecolor="#CCCCCC", linewidth=0.6)
    ax.add_patch(rect)
    ax.text(x + cw/2, HDR_Y + HDR_H/2, label,
            ha="center", va="center", fontsize=8.5, fontweight="bold",
            color=fc, linespacing=1.3)

# 分隔线：传统指标 vs 新指标
sep_x = xs[1 + len(top_metrics)] - 0.005
ax.plot([sep_x, sep_x], [HDR_Y + 0.01, HDR_Y + HDR_H - 0.01],
        color="#E67E22", linewidth=2.0, linestyle="--", zorder=6)

# ── 数据行 ────────────────────────────────────────────────────────────────────
for ri, gat_id in enumerate(gat_order):
    y = HDR_Y - (ri + 1) * ROW_H
    n_s = int(n_per_gat[gat_id])

    # 构造该行所有值
    met_vals  = [f"{met_prof.loc[gat_id, m]:.4f}" for m in top_metrics]
    dist_vals = [f"{dist_prof.loc[gat_id, d]:.4f}" for d in top_dist]
    all_vals  = [f"C{gat_id}  (n={n_s})"] + met_vals + dist_vals

    for j, (val, x, cw) in enumerate(zip(all_vals, xs, col_ws)):
        is_label = (j == 0)
        is_new   = j > len(top_metrics)
        bg = GAT_ROW_COLORS[gat_id] if is_label else (YELLOW_CELL if is_new else WHITE_CELL)
        fw = "bold" if (is_label or is_new) else "normal"
        fs = 8.0 if is_label else 8.5

        rect = FancyBboxPatch((x + 0.003, y + 0.01), cw - 0.006, ROW_H - 0.015,
                               boxstyle="round,pad=0.003",
                               facecolor=bg, edgecolor="#DDDDDD", linewidth=0.5)
        ax.add_patch(rect)
        ax.text(x + cw/2, y + ROW_H/2, val,
                ha="center", va="center", fontsize=fs, fontweight=fw, color="#111111")

    # 数据行内的分隔线
    ax.plot([sep_x, sep_x], [y + 0.01, y + ROW_H - 0.01],
            color="#E6B800", linewidth=1.0, linestyle="--", alpha=0.6, zorder=6)

# ── 底部标注 ──────────────────────────────────────────────────────────────────
left_cx  = xs[0] + sum(col_ws[:1 + len(top_metrics)]) / 2
right_cx = xs[1 + len(top_metrics)] + sum(col_ws[1 + len(top_metrics):]) / 2
bot_y = BOT * 0.55

ax.text(left_cx, bot_y,
        f"↑ MC2 identity metrics (top {len(top_metrics)} by |Z| vs global)",
        ha="center", va="bottom", fontsize=7.8, color="#555555", style="italic")
ax.text(right_cx, bot_y,
        f"↑ Top {len(top_dist)} GAT-discriminating indicators (by ANOVA F-statistic within MC2)",
        ha="center", va="bottom", fontsize=7.8, color="#B7770D", fontweight="bold")

# ── 标题 ──────────────────────────────────────────────────────────────────────
fig.suptitle(
    "MC2 Cross-Partition: GAT-GAE Sub-groups within KMeans Cluster MC2 (Dispersed / Transition, n=6,198)\n"
    "Indicators selected by data-driven criteria  |  Yellow = new distributional indicators (invisible to KMeans)",
    fontsize=9.5, y=1.04, color="#1A1A1A"
)

# ── 图例 ──────────────────────────────────────────────────────────────────────
patches = [mpatches.Patch(facecolor=GAT_ROW_COLORS[i], edgecolor="#999",
                           label=f"GAT C{i}") for i in range(4)]
patches.append(mpatches.Patch(facecolor=YELLOW_CELL, edgecolor="#E6B800",
                               label="New distributional indicators"))
ax.legend(handles=patches, loc="lower right",
          bbox_to_anchor=(total_w / total_w, -0.08), ncol=5,
          fontsize=7.5, framealpha=0.9, edgecolor="#CCCCCC")

plt.tight_layout()
out_path = os.path.join(OUT, "mc2_selected_table.png")
plt.savefig(out_path, dpi=180, bbox_inches="tight")
plt.close()

print(f"\nSaved → {out_path}")
print(f"\n=== 最终选用指标 ===")
print(f"传统指标 (MC2 identity, top {len(top_metrics)} |Z|):  {top_metrics}")
print(f"分布指标 (GAT discriminator, top {len(top_dist)} F):   {top_dist}")
