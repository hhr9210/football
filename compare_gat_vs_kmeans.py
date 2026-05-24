"""
compare_gat_vs_kmeans.py
------------------------
可视化证明：KMeans 把归为同一类的比赛，GAT 能识别出其中的结构差异。

生成三张图：
  1. scatter_same_cluster.png  — 散点图：左=KMeans同色，右=GAT染出子结构
  2. profile_within_km.png     — 条形图：KMeans某簇内，GAT子组的拓扑特征差异
  3. cross_heatmap.png         — 热图：GAT簇 × KMeans簇 的交叉分布
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import os

OUT = "results/experiment_gae/comparison_figures"
os.makedirs(OUT, exist_ok=True)

# ── 加载数据 ─────────────────────────────────────────────────────────────────
emb = np.load("results/experiment_gae/embeddings_gat_gae.npy")   # (16195, 32)
X   = np.load("results/experiment_gae/X_metrics_scaled.npy")     # (16195, 6)
df  = pd.read_csv("results/experiment_gae/features_raw.csv")     # 6 topology cols

METRIC_COLS = list(df.columns)
METRIC_NAMES = {
    "density":                 "Graph Density",
    "degree_centralization":   "Degree Centralization",
    "avg_clustering":          "Avg Clustering Coeff",
    "avg_pass_weight":         "Avg Pass Weight",
    "weighted_degree_entropy": "Weighted Degree Entropy",
    "pass_flow_centralization":"Pass Flow Centralization",
}

# ── 聚类 ─────────────────────────────────────────────────────────────────────
km_labels  = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(X)
gat_labels = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(emb)

# 挑出样本最多的 KMeans 簇作为演示
km_cluster_id = np.bincount(km_labels).argmax()
mask = (km_labels == km_cluster_id)
print(f"KMeans 最大簇 C{km_cluster_id}：{mask.sum()} 场比赛")

# 该簇内GAT分出多少种子结构
gat_sub = gat_labels[mask]
uniq, counts = np.unique(gat_sub, return_counts=True)
print("  GAT在该簇内的分布:", dict(zip(uniq, counts)))

# ── 图1：左=KMeans同色，右=GAT染色 ────────────────────────────────────────────
pca2 = PCA(n_components=2).fit(emb)
coords = pca2.transform(emb)          # 全部样本在GAT嵌入PCA上的坐标

COLORS = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左：只显示KMeans最大簇（全部同色灰），其余淡化
ax = axes[0]
ax.scatter(coords[~mask, 0], coords[~mask, 1],
           c="#DDDDDD", s=5, alpha=0.3, linewidths=0, rasterized=True)
ax.scatter(coords[mask, 0], coords[mask, 1],
           c="#2196F3", s=12, alpha=0.7, linewidths=0, rasterized=True)
ax.set_title(f"K-Means View\n(C{km_cluster_id}: {mask.sum()} matches, all same color)",
             fontsize=13)
ax.set_xlabel("GAT Embedding PC1"); ax.set_ylabel("GAT Embedding PC2")
ax.tick_params(labelleft=False, labelbottom=False)
patch = mpatches.Patch(color="#2196F3", label=f"KMeans C{km_cluster_id} (internal structure invisible)")
ax.legend(handles=[patch], fontsize=10, loc="upper right")

# 右：同样的比赛，用GAT标签染色，显示内部结构差异
ax = axes[1]
ax.scatter(coords[~mask, 0], coords[~mask, 1],
           c="#DDDDDD", s=5, alpha=0.3, linewidths=0, rasterized=True)
sub_colors = [COLORS[g] for g in gat_sub]
ax.scatter(coords[mask, 0], coords[mask, 1],
           c=sub_colors, s=12, alpha=0.8, linewidths=0, rasterized=True)
ax.set_title(f"GAT-GAE View\n(Same {mask.sum()} matches — GAT reveals {len(uniq)} topological sub-groups)",
             fontsize=13)
ax.set_xlabel("GAT Embedding PC1"); ax.set_ylabel("GAT Embedding PC2")
ax.tick_params(labelleft=False, labelbottom=False)
legend_patches = [mpatches.Patch(color=COLORS[g], label=f"GAT-C{g} ({c} matches)")
                  for g, c in zip(uniq, counts)]
ax.legend(handles=legend_patches, fontsize=10, loc="upper right")

plt.suptitle(f"Matches K-Means groups as one cluster (C{km_cluster_id}) — GAT reveals internal topology differences",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(f"{OUT}/scatter_same_cluster.png", dpi=150, bbox_inches="tight")
plt.close()
print("[ok] scatter_same_cluster.png")

# ── 图2：KMeans同簇内，GAT子组的拓扑特征差异条形图 ─────────────────────────────
sub_df = df[mask].copy()
sub_df["gat_sub"] = gat_sub

means = sub_df.groupby("gat_sub")[METRIC_COLS].mean()

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()

for i, col in enumerate(METRIC_COLS):
    ax = axes[i]
    vals  = [means.loc[g, col] if g in means.index else 0 for g in uniq]
    bars  = ax.bar([f"GAT-C{g}" for g in uniq], vals,
                   color=[COLORS[g] for g in uniq], edgecolor="white", width=0.6)
    ax.axhline(0, color="gray", lw=0.8, linestyle="--")
    ax.set_title(METRIC_NAMES.get(col, col), fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean value (raw space)", fontsize=9)
    ax.tick_params(axis="x", labelsize=11)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

plt.suptitle(
    f"Inside K-Means C{km_cluster_id}: topology differences across {len(uniq)} GAT sub-groups\n"
    f"({mask.sum()} matches look identical to K-Means, but passing network structure differs substantially)",
    fontsize=13, fontweight="bold", y=1.01
)
plt.tight_layout()
plt.savefig(f"{OUT}/profile_within_km.png", dpi=150, bbox_inches="tight")
plt.close()
print("[ok] profile_within_km.png")

# ── 图3：GAT簇 × KMeans簇 交叉热图（百分比） ────────────────────────────────────
cross = pd.crosstab(
    pd.Series(gat_labels, name="GAT簇"),
    pd.Series(km_labels,  name="KMeans簇")
)
# 行归一化：每个GAT簇里KMeans成分比例
cross_pct = cross.div(cross.sum(axis=1), axis=0) * 100

fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(cross_pct.values, cmap="Blues", vmin=0, vmax=100)
plt.colorbar(im, ax=ax, label="% of GAT cluster belonging to each K-Means cluster")

ax.set_xticks(range(4))
ax.set_yticks(range(4))
ax.set_xticklabels([f"KM-C{i}" for i in cross_pct.columns], fontsize=12)
ax.set_yticklabels([f"GAT-C{i}" for i in cross_pct.index], fontsize=12)
ax.set_xlabel("K-Means Cluster", fontsize=12)
ax.set_ylabel("GAT-GAE Cluster", fontsize=12)

for i in range(4):
    for j in range(4):
        val = cross_pct.values[i, j]
        ax.text(j, i, f"{val:.0f}%",
                ha="center", va="center", fontsize=12,
                color="white" if val > 55 else "black")

ax.set_title("GAT-GAE Cluster × K-Means Cluster Distribution\n(Diagonal=100% means identical; scattered=different structures found)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/cross_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("[ok] cross_heatmap.png")

# ── 打印文字摘要供论文引用 ────────────────────────────────────────────────────
print("\n── Summary for paper ──")
print(f"KMeans C{km_cluster_id}: {mask.sum()} matches grouped as one cluster")
print(f"GAT identifies {len(uniq)} topological sub-structures within it:")
for g, c in zip(uniq, counts):
    row = means.loc[g]
    print(f"  GAT-C{g}（{c}场）: density={row['density']:.3f}, "
          f"degree_central={row['degree_centralization']:.3f}, "
          f"avg_clustering={row['avg_clustering']:.3f}")
