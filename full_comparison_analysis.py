"""
full_comparison_analysis.py
---------------------------
完整的 KMeans vs GAT-GAE 对比分析。

对每个 KMeans 簇（C0~C3）：
  1. 用 6 个传统指标描述该簇的战术特征（均值±std）
  2. 展示 GAT 在该簇内如何细分（子组分布 + 关键区分指标）
  3. 找出 density 最相近但 GAT 分类不同的一对比赛，画传球网络图

输出：
  results/experiment_gae/full_analysis/
    ├── table_kmeans_profiles.png       KMeans 4 簇传统指标画像
    ├── table_gat_within_km.png         各 KMeans 簇内 GAT 子组关键差异
    ├── km_c0_networks.png              KMeans C0 内对比传球图
    ├── km_c1_networks.png              KMeans C1 内对比传球图
    ├── km_c2_networks.png              KMeans C2 内对比传球图
    ├── km_c3_networks.png              KMeans C3 内对比传球图
    └── overview_bar.png                所有簇的 clustering_std / betw_std 对比
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import networkx as nx
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import data_loader   as dl
import graph_builder as gb

warnings.filterwarnings("ignore")

# ── 配置 ─────────────────────────────────────────────────────────────────────
OUT    = "results/experiment_gae/full_analysis"
EMB_F  = "results/experiment_gae/embeddings_gat_gae.npy"
MET_F  = "results/experiment_gae/X_metrics_scaled.npy"
RAW_F  = "results/experiment_gae/features_raw.csv"
SEED   = 42
K      = 4
os.makedirs(OUT, exist_ok=True)

METRIC_COLS = ["density", "degree_centralization", "avg_clustering",
               "avg_pass_weight", "weighted_degree_entropy", "pass_flow_centralization"]
METRIC_LABELS = ["Density", "Degree\nCentralization", "Avg Clustering", 
                 "Avg Pass\nWeight", "Weighted Degree\nEntropy", "Pass Flow\nCentralization"]
NODE_COLS = ["in_degree","out_degree","w_in_deg","w_out_deg",
             "clustering","betweenness","pagerank","closeness","in_out_ratio"]
COLORS = ["#2196F3","#FF5722","#4CAF50","#9C27B0"]

# 战术命名（根据之前分析）
KM_NAMES = {
    0: "Possession / Tiki-Taka\n(high density, high clustering)",
    1: "Direct / Transition\n(low density, low clustering)",
    2: "Structured Build-up\n(mid density, high centralization)",
    3: "Balanced / Mixed\n(avg density, distributed)",
}
GAT_NAMES = {
    0: "Structured Triangle\n(high clust_std, hub+triangle)",
    1: "Uniform Sparse\n(low clust_std, equal roles)",
    2: "Dense Multi-hub\n(highest betw_std)",
    3: "Chain / Layered\n(mid betw_std, linear flow)",
}

# ═══════════════════════════════════════════════════════════════════════════════
# 1. 加载 & 聚类
# ═══════════════════════════════════════════════════════════════════════════════
print("[1] 加载数据 & 聚类 …")
emb_raw  = np.load(EMB_F)
emb      = StandardScaler().fit_transform(emb_raw)
X_raw    = pd.read_csv(RAW_F)
X_scaled = np.load(MET_F)

km_labels  = KMeans(n_clusters=K, random_state=SEED, n_init=20).fit_predict(X_scaled)
gat_labels = KMeans(n_clusters=K, random_state=SEED, n_init=20).fit_predict(emb)

# 按 KMeans C0 density 均值排序，给 KM 簇重新排序编号（从高到低 density）
km_order = X_raw.copy()
km_order["km"] = km_labels
order = km_order.groupby("km")["density"].mean().sort_values(ascending=False).index.tolist()
km_remap = {old: new for new, old in enumerate(order)}
km_labels = np.array([km_remap[l] for l in km_labels])

print(f"  KMeans 分布: {dict(zip(*np.unique(km_labels, return_counts=True)))}")
print(f"  GAT 分布:    {dict(zip(*np.unique(gat_labels, return_counts=True)))}")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. 重建图，提取节点特征统计量
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[2] 重建图，提取节点特征统计量 …")
data_path = dl.download_dataset()
events    = dl.load_events(data_path)
passes    = dl.filter_passes(events)
samples   = dl.build_team_match_samples(passes)

n = len(samples)
node_means = np.zeros((n, len(NODE_COLS)))
node_stds  = np.zeros((n, len(NODE_COLS)))
nx_graphs  = []

for i, s in enumerate(samples):
    data = gb.build_pyg_data(s["passes"], label=0)
    x    = data.x.numpy()
    node_means[i] = x.mean(axis=0)
    node_stds[i]  = x.std(axis=0)
    nx_graphs.append(gb.build_networkx_graph(s["passes"]))
    if (i+1) % 3000 == 0:
        print(f"  {i+1}/{n}")
print(f"  完成 {n} 场")

# ── 汇总 DataFrame ─────────────────────────────────────────────────────────
df = X_raw.copy()
df["km"]  = km_labels
df["gat"] = gat_labels
for j, col in enumerate(NODE_COLS):
    df[f"nd_mean_{col}"] = node_means[:, j]
    df[f"nd_std_{col}"]  = node_stds[:, j]

# 关键区分特征（组内方差，反映角色分化程度）
df["clust_std"] = node_stds[:, 4]   # idx 4 = clustering
df["betw_std"]  = node_stds[:, 5]   # idx 5 = betweenness
df["indeg_std"] = node_stds[:, 0]   # idx 0 = in_degree

# ═══════════════════════════════════════════════════════════════════════════════
# 3. 图1：KMeans 4簇传统指标画像（雷达图 + 表格）
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[3] 绘制 KMeans 4 簇传统指标画像 …")

km_profile = df.groupby("km")[METRIC_COLS].mean()
km_counts  = df.groupby("km").size()

# 标准化到 [0,1] 范围用于雷达图
km_norm = (km_profile - km_profile.min()) / (km_profile.max() - km_profile.min() + 1e-9)

angles = np.linspace(0, 2*np.pi, len(METRIC_COLS), endpoint=False).tolist()
angles += angles[:1]

fig, axes = plt.subplots(2, 2, figsize=(13, 10), subplot_kw=dict(polar=True))
fig.suptitle("KMeans Cluster Profiles — 6 Traditional Graph Metrics\n"
             "(Radar chart normalized per metric)", fontsize=12, fontweight="bold")

for ax, km_id in zip(axes.flat, range(K)):
    vals = km_norm.loc[km_id].tolist()
    vals += vals[:1]
    ax.plot(angles, vals, color=COLORS[km_id], linewidth=2)
    ax.fill(angles, vals, color=COLORS[km_id], alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(METRIC_LABELS, fontsize=7)
    ax.set_yticks([0.25, 0.5, 0.75])
    ax.set_yticklabels(["0.25","0.5","0.75"], fontsize=6)
    ax.set_title(f"KMeans-C{km_id}  (n={km_counts[km_id]})\n"
                 f"density={km_profile.loc[km_id,'density']:.4f}  "
                 f"avg_clust={km_profile.loc[km_id,'avg_clustering']:.4f}",
                 fontsize=9, pad=12, color=COLORS[km_id], fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "table_kmeans_profiles.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  → table_kmeans_profiles.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. 图2：各 KMeans 簇内，GAT 子组的关键区分指标汇总表
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[4] 生成 GAT 子组区分指标汇总表 …")

rows = []
for km_id in range(K):
    sub = df[df["km"] == km_id]
    for gat_id in range(K):
        g = sub[sub["gat"] == gat_id]
        if len(g) == 0:
            continue
        rows.append({
            "KMeans Cluster": f"C{km_id}",
            "GAT Sub-group":  f"C{gat_id}",
            "N": len(g),
            "density (mean)":       f"{g['density'].mean():.4f}",
            "avg_clustering (mean)":f"{g['avg_clustering'].mean():.4f}",
            "clust_std (mean)":     f"{g['clust_std'].mean():.4f}",
            "betw_std (mean)":      f"{g['betw_std'].mean():.4f}",
        })

summary_df = pd.DataFrame(rows)
summary_df.to_csv(os.path.join(OUT, "gat_within_km_summary.csv"), index=False)

# 画成可视表格
fig, ax = plt.subplots(figsize=(15, len(rows)*0.45 + 1.5))
ax.axis("off")
tbl = ax.table(
    cellText=summary_df.values,
    colLabels=summary_df.columns,
    cellLoc="center", loc="center",
    bbox=[0, 0, 1, 1]
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
# 行底色：按 KMeans 簇着色
km_id_col = list(summary_df.columns).index("KMeans Cluster")
for r in range(1, len(rows)+1):
    km_val = summary_df.iloc[r-1]["KMeans Cluster"]
    cidx   = int(km_val[1])
    base   = matplotlib.colors.to_rgba(COLORS[cidx], alpha=0.15)
    for c in range(len(summary_df.columns)):
        tbl[r, c].set_facecolor(base)
# 高亮 clust_std / betw_std 列
for c_name in ["clust_std (mean)", "betw_std (mean)"]:
    c_idx = list(summary_df.columns).index(c_name)
    for r in range(len(rows)+1):
        tbl[r, c_idx].set_facecolor("#FFF9C4")
# 表头
for c in range(len(summary_df.columns)):
    tbl[0, c].set_facecolor("#37474F")
    tbl[0, c].set_text_props(color="white", fontweight="bold")

ax.set_title(
    "GAT Sub-group Distribution Within Each KMeans Cluster\n"
    "Yellow = features invisible to KMeans (intra-match node distribution)",
    fontsize=10, fontweight="bold", pad=10
)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "table_gat_within_km.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  → table_gat_within_km.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. 图3-6：每个 KMeans 簇内，挑出对比传球网络图
#    策略：在该 KMeans 簇内，找 GAT 分类差异最大的两个子组，
#          各取一场 density 最接近的比赛
# ═══════════════════════════════════════════════════════════════════════════════

def find_matching_pair(sub_df, gat_a, gat_b, metric="density", n_sample=400, seed=42):
    """在同一 KMeans 簇内，找两个 GAT 子组中 metric 最接近的一对"""
    rng = np.random.default_rng(seed)
    idx_a = sub_df[sub_df["gat"] == gat_a].index.tolist()
    idx_b = sub_df[sub_df["gat"] == gat_b].index.tolist()
    sa = rng.choice(idx_a, min(n_sample, len(idx_a)), replace=False)
    sb = rng.choice(idx_b, min(n_sample, len(idx_b)), replace=False)
    best_diff, best_i, best_j = np.inf, sa[0], sb[0]
    vals_a = sub_df.loc[sa, metric].values
    vals_b = sub_df.loc[sb, metric].values
    for i_pos, i in enumerate(sa):
        for j_pos, j in enumerate(sb):
            d = abs(vals_a[i_pos] - vals_b[j_pos])
            if d < best_diff:
                best_diff, best_i, best_j = d, i, j
    return int(best_i), int(best_j), best_diff


def draw_pass_network(G, ax, title, stats_text, seed=42):
    if len(G.nodes()) == 0:
        ax.text(0.5, 0.5, "Empty", ha="center", va="center")
        ax.set_title(title); ax.axis("off"); return
    pos = nx.spring_layout(G, seed=seed, weight="weight")
    deg = dict(G.degree(weight="weight"))
    node_sizes  = [max(150, deg.get(nd, 1) * 100) for nd in G.nodes()]
    weights     = [G[u][v].get("weight", 1) for u, v in G.edges()]
    max_w       = max(weights) if weights else 1
    edge_widths = [0.5 + 4.5 * w / max_w for w in weights]
    bc          = nx.betweenness_centrality(G, weight="weight", normalized=True)
    node_colors = [bc.get(nd, 0) for nd in G.nodes()]
    vmax        = max(node_colors) if node_colors else 1
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes,
                           node_color=node_colors, cmap="YlOrRd",
                           vmin=0, vmax=vmax, alpha=0.9)
    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths,
                           edge_color="#555", alpha=0.55,
                           arrowsize=7, connectionstyle="arc3,rad=0.1")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=5.5)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.text(0.02, 0.02, stats_text, transform=ax.transAxes, fontsize=7.5,
            va="bottom", bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", alpha=0.85))
    ax.axis("off")


print("\n[5] 为每个 KMeans 簇绘制对比传球网络图 …")

# 找每个 KMeans 簇内 clust_std 差异最大的两个 GAT 子组
for km_id in range(K):
    sub = df[df["km"] == km_id].copy()
    gat_in_km = sub.groupby("gat")["clust_std"].mean().sort_values()
    if len(gat_in_km) < 2:
        print(f"  KM-C{km_id}: 子组不足，跳过")
        continue
    gat_lo = int(gat_in_km.index[0])   # 最低 clust_std
    gat_hi = int(gat_in_km.index[-1])  # 最高 clust_std

    clust_lo = gat_in_km.iloc[0]
    clust_hi = gat_in_km.iloc[-1]
    n_lo     = len(sub[sub["gat"] == gat_lo])
    n_hi     = len(sub[sub["gat"] == gat_hi])

    print(f"\n  KM-C{km_id}: GAT-C{gat_lo}(clust_std={clust_lo:.4f}, n={n_lo}) "
          f"vs GAT-C{gat_hi}(clust_std={clust_hi:.4f}, n={n_hi})")

    si_lo, si_hi, dens_diff = find_matching_pair(sub, gat_lo, gat_hi, "density")
    print(f"    配对样本: idx={si_lo} vs idx={si_hi}, density差={dens_diff:.4f}")

    G_lo = nx_graphs[si_lo]
    G_hi = nx_graphs[si_hi]

    def stats_text(idx, gat_id):
        r = df.iloc[idx]
        return (f"KMeans: C{km_id}  |  GAT: C{gat_id}\n"
                f"density       = {r['density']:.4f}\n"
                f"avg_clustering= {r['avg_clustering']:.4f}\n"
                f"clust_std     = {r['clust_std']:.4f}\n"
                f"betw_std      = {r['betw_std']:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        f"KMeans Cluster C{km_id} — Same Aggregate Statistics, Different Topology\n"
        f"Left: GAT-C{gat_lo} (uniform roles, low clustering variance)   "
        f"Right: GAT-C{gat_hi} (role differentiation, high clustering variance)",
        fontsize=10, fontweight="bold"
    )
    draw_pass_network(
        G_lo, axes[0],
        f"Match A  [GAT-C{gat_lo}]\nUniform roles — no dominant hub",
        stats_text(si_lo, gat_lo)
    )
    draw_pass_network(
        G_hi, axes[1],
        f"Match B  [GAT-C{gat_hi}]\nRole differentiation — clustered triangles or hub",
        stats_text(si_hi, gat_hi)
    )

    plt.tight_layout()
    fname = os.path.join(OUT, f"km_c{km_id}_networks.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    → km_c{km_id}_networks.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. 总览条形图：所有 KMeans 簇的 clust_std / betw_std 分布
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[6] 绘制总览条形图 …")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Node Distribution Variance Across All KMeans Clusters & GAT Sub-groups\n"
             "(Metrics invisible to KMeans, captured by GAT-GAE)",
             fontsize=11, fontweight="bold")

for ax, feat, label in zip(axes,
                            ["clust_std", "betw_std"],
                            ["Clustering Coeff Std\n(within-match node distribution)",
                             "Betweenness Centrality Std\n(within-match node distribution)"]):
    bar_data = df.groupby(["km", "gat"])[feat].mean().reset_index()
    x = np.arange(K)
    width = 0.2
    for g in range(K):
        vals = [bar_data[(bar_data["km"]==km) & (bar_data["gat"]==g)][feat].values
                for km in range(K)]
        vals = [v[0] if len(v) > 0 else 0 for v in vals]
        ax.bar(x + g*width, vals, width, label=f"GAT-C{g}",
               color=COLORS[g], alpha=0.8)
    ax.set_xticks(x + width*1.5)
    ax.set_xticklabels([f"KMeans-C{k}" for k in range(K)])
    ax.set_ylabel(label, fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "overview_bar.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  → overview_bar.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 7. 终端打印论文可引用数据
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  论文可引用数据汇总")
print("="*70)
print("\n── KMeans 4 簇传统指标均值 ──")
print(df.groupby("km")[METRIC_COLS].mean().round(4).to_string())
print("\n── 各 KMeans 簇内 GAT 子组的 clust_std / betw_std（KMeans看不到的） ──")
agg = df.groupby(["km","gat"])[["density","avg_clustering","clust_std","betw_std"]].mean().round(4)
print(agg.to_string())

print(f"\n所有图片已保存至: {OUT}/")
print("文件清单:")
for f in sorted(os.listdir(OUT)):
    print(f"  {f}")
