"""
make_mc2_network_ppt.py
-----------------------
PPT 第二页：MC2 内 4 个 GAT 子组的传球网络对比（2×2 布局）
按 clust_coeff_std 从低到高排列：C1 → C3 → C0 → C2
每张图：节点颜色=聚类系数，节点大小=加权度，注释框=关键指标

输出：results/experiment_gae/full_analysis/mc2_network_comparison.png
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
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import networkx as nx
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

METRIC_COLS = ["density","degree_centralization","avg_clustering",
               "avg_pass_weight","weighted_degree_entropy","pass_flow_centralization"]

def _gini(arr):
    arr = np.sort(np.abs(arr))
    n = len(arr)
    if n == 0 or arr.sum() == 0: return 0.0
    idx = np.arange(1, n+1)
    return (2*(idx*arr).sum()) / (n*arr.sum()) - (n+1)/n

# ── Step 1  聚类 ──────────────────────────────────────────────────────────────
print("[1] 聚类 …")
emb_raw  = np.load(EMB_F)
emb      = StandardScaler().fit_transform(emb_raw)
X_raw    = pd.read_csv(RAW_F)
X_scaled = np.load(MET_F)

km_labels  = KMeans(n_clusters=K, random_state=SEED, n_init=20).fit_predict(X_scaled)
gat_labels = KMeans(n_clusters=K, random_state=SEED, n_init=20).fit_predict(emb)

km_tmp    = X_raw.copy(); km_tmp["km"] = km_labels
order     = km_tmp.groupby("km")["density"].mean().sort_values(ascending=False).index.tolist()
km_remap  = {old:new for new,old in enumerate(order)}
km_labels = np.array([km_remap[l] for l in km_labels])

# ── Step 2  重建图 + 节点特征 ─────────────────────────────────────────────────
print("[2] 重建图 …")
data_path = dl.download_dataset()
events    = dl.load_events(data_path)
passes    = dl.filter_passes(events)
samples   = dl.build_team_match_samples(passes)

n = len(samples)
clust_stds  = np.zeros(n)
betw_stds   = np.zeros(n)
betw_maxes  = np.zeros(n)
nx_graphs   = []
pyg_xs      = []

for i, s in enumerate(samples):
    data = gb.build_pyg_data(s["passes"], label=0)
    x    = data.x.numpy()
    clust_stds[i] = x[:, 4].std()
    betw_stds[i]  = x[:, 5].std()
    betw_maxes[i] = x[:, 5].max()
    nx_graphs.append(gb.build_networkx_graph(s["passes"]))
    pyg_xs.append(x)
    if (i+1) % 4000 == 0: print(f"  {i+1}/{n}")

print(f"  完成 {n} 场")

df = X_raw.copy()
df["km"]         = km_labels
df["gat"]        = gat_labels
df["clust_std"]  = clust_stds
df["betw_std"]   = betw_stds
df["betw_max"]   = betw_maxes

mc2 = df[df["km"] == 3].copy()   # km==3 = lowest density = LaTeX MC2 (n=6,198)

# ── Step 3  每个子组选代表性样本（最接近子组中位数的样本）──────────────────────
print("[3] 选代表性样本 …")

# 按 clust_coeff_std 从低到高排列子组
gat_order_by_clust = (mc2.groupby("gat")["clust_std"].mean()
                         .sort_values().index.tolist())
print("  GAT 子组 clust_std 排序:", gat_order_by_clust)

rep_idx = {}    # gat_id -> sample index
rep_stats = {}  # gat_id -> dict of stats

for gat_id in gat_order_by_clust:
    sub = mc2[mc2["gat"] == gat_id]
    # 代表性样本：clust_std 最接近该子组中位数 + density 适中（排除极端小图）
    target_clust = sub["clust_std"].median()
    target_dens  = sub["density"].median()
    # 过滤掉节点过少的图（<6个节点）
    valid_idx = [i for i in sub.index if len(nx_graphs[i].nodes()) >= 6]
    if not valid_idx:
        valid_idx = sub.index.tolist()
    sub_valid = sub.loc[valid_idx]
    # 综合 clust_std 和 density 的距离
    dist = ((sub_valid["clust_std"] - target_clust).abs() / (sub["clust_std"].std() + 1e-9)
           + (sub_valid["density"]  - target_dens ).abs() / (sub["density"].std()  + 1e-9))
    best_i = int(dist.idxmin())
    rep_idx[gat_id] = best_i
    r = sub.loc[best_i]
    rep_stats[gat_id] = {
        "density":        r["density"],
        "avg_clustering": r["avg_clustering"],
        "clust_std":      clust_stds[best_i],
        "betw_std":       betw_stds[best_i],
        "betw_max":       betw_maxes[best_i],
        "n_nodes":        len(nx_graphs[best_i].nodes()),
        "n_edges":        len(nx_graphs[best_i].edges()),
    }
    print(f"  GAT-C{gat_id}: idx={best_i}, "
          f"density={rep_stats[gat_id]['density']:.4f}, "
          f"clust_std={rep_stats[gat_id]['clust_std']:.4f}, "
          f"betw_max={rep_stats[gat_id]['betw_max']:.4f}")

# 子组画像均值（用于 panel 标题）
gat_profile = mc2.groupby("gat")[["density","avg_clustering","clust_std","betw_std","betw_max"]].mean()

# ── Step 4  绘图：两张 1×2 图 ────────────────────────────────────────────────
print("[4] 绘图（两张 1×2 对比图）…")

# 配对方案
# 图1：clust_std 最极端对比  → C1(lowest) vs C0(highest)
# 图2：betw_max 对比         → C3(no hub) vs C2(extreme hub)
gat_order_by_clust_list = gat_order_by_clust   # e.g. [1, 3, 2, 0]
pair1 = (gat_order_by_clust_list[0], gat_order_by_clust_list[-1])   # lowest vs highest clust_std
pair2 = (gat_order_by_clust_list[1], gat_order_by_clust_list[2])    # remaining two

GAT_COLORS_BG  = {0: "#D6EAF8", 1: "#D5F5E3", 2: "#FEF9E7", 3: "#FADBD8"}
GAT_COLORS_BDR = {0: "#2E86C1", 1: "#27AE60", 2: "#B7770D", 3: "#C0392B"}
cmap_node = plt.cm.YlOrRd

def draw_panel(ax, gat_id, subtitle, focus_metric):
    idx = rep_idx[gat_id]
    G   = nx_graphs[idx]

    if len(G.nodes()) == 0:
        ax.text(0.5, 0.5, "Empty graph", ha="center", va="center")
        ax.axis("off"); return

    np.random.seed(SEED + gat_id * 7)
    pos = nx.spring_layout(G, seed=SEED + gat_id * 7, weight="weight", k=1.8)

    nodes    = list(G.nodes())
    G_undir  = G.to_undirected()
    clust_nx = nx.clustering(G_undir, weight="weight")
    node_colors = [clust_nx.get(nd, 0.0) for nd in nodes]

    wdeg       = dict(G.degree(weight="weight"))
    node_sizes = [max(180, wdeg.get(nd, 1) * 100) for nd in nodes]

    weights     = [G[u][v].get("weight", 1) for u, v in G.edges()]
    max_w       = max(weights) if weights else 1
    edge_widths = [0.5 + 4.0 * w / max_w for w in weights]

    nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=nodes,
                           node_size=node_sizes,
                           node_color=node_colors, cmap=cmap_node,
                           vmin=0, vmax=0.8, alpha=0.93)
    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths,
                           edge_color="#444", alpha=0.55,
                           arrowsize=9, connectionstyle="arc3,rad=0.08")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=6,
                            font_color="#111", font_weight="bold")

    stats = rep_stats[gat_id]
    gmean = gat_profile.loc[gat_id]
    n_sub = int(mc2[mc2["gat"] == gat_id].shape[0])

    ann = (
        f"density        = {stats['density']:.4f}\n"
        f"avg_clustering = {stats['avg_clustering']:.4f}\n"
        f"clust_std      = {stats['clust_std']:.4f}\n"
        f"betw_std       = {stats['betw_std']:.4f}\n"
        f"betw_max       = {stats['betw_max']:.4f}\n"
        f"─────────────────────\n"
        f"Sub-group mean  (n={n_sub})\n"
        f"clust_std ≈ {gmean['clust_std']:.4f}\n"
        f"betw_max  ≈ {gmean['betw_max']:.4f}"
    )
    ax.text(0.02, 0.02, ann, transform=ax.transAxes, fontsize=8,
            va="bottom", ha="left", family="monospace",
            bbox=dict(boxstyle="round,pad=0.45",
                      fc=GAT_COLORS_BG[gat_id], ec=GAT_COLORS_BDR[gat_id],
                      alpha=0.93, linewidth=1.8))

    ax.set_title(f"GAT  C{gat_id}  —  {subtitle}",
                 fontsize=12, fontweight="bold",
                 color=GAT_COLORS_BDR[gat_id], pad=6)
    # 扩大 axes 边距，左右不对称：右侧空间更大以防止标签被截断
    xl = ax.get_xlim(); yl = ax.get_ylim()
    xw = xl[1] - xl[0]; yh = yl[1] - yl[0]
    ax.set_xlim(xl[0] - xw * 0.14, xl[1] + xw * 0.24)
    ax.set_ylim(yl[0] - yh * 0.13, yl[1] + yh * 0.13)
    ax.axis("off")


# ── 图 1：clust_std 对比 ──────────────────────────────────────────────────────
gid_lo, gid_hi = pair1
clust_lo = gat_profile.loc[gid_lo, "clust_std"]
clust_hi = gat_profile.loc[gid_hi, "clust_std"]

# GridSpec: 两个网络面板 + 第三列专属给 colorbar
fig1 = plt.figure(figsize=(17, 7))
gs1  = fig1.add_gridspec(1, 3, width_ratios=[10, 10, 0.55], wspace=0.04,
                         left=0.01, right=0.97, top=0.84, bottom=0.14)
ax1_L    = fig1.add_subplot(gs1[0, 0])
ax1_R    = fig1.add_subplot(gs1[0, 1])
cbar_ax1 = fig1.add_subplot(gs1[0, 2])

draw_panel(ax1_L, gid_lo,
           f"Uniform roles  (clust_std ≈ {clust_lo:.3f})",
           "clust_std")
draw_panel(ax1_R, gid_hi,
           f"Role differentiation  (clust_std ≈ {clust_hi:.3f})",
           "clust_std")

sm = plt.cm.ScalarMappable(cmap=cmap_node, norm=mcolors.Normalize(0, 0.8))
sm.set_array([])
cbar1 = fig1.colorbar(sm, cax=cbar_ax1)
cbar1.set_label("Node Clustering Coefficient\n(deeper = denser local triangle)", fontsize=9)

fig1.suptitle(
    "MC2  ·  Figure 1 of 2:  Role Uniformity vs. Role Differentiation\n"
    "Both sub-groups belong to the same KMeans cluster (similar density & avg_clustering).\n"
    "clust_coeff_std captures the spread of clustering roles across players — invisible to KMeans.",
    fontsize=10.5, y=0.97, linespacing=1.7
)
fig1.text(
    0.5, 0.07,
    "Node color = clustering coefficient (yellow=0, red=high)  |  "
    "Node size = weighted degree  |  Edge width = pass frequency\n"
    "LEFT:  all nodes similar color → every player has the same structural role\n"
    "RIGHT: mixed colors → some players form tight triangles, others are isolated — clust_std detects this",
    ha="center", va="top", fontsize=8.5, color="#444",
    bbox=dict(boxstyle="round,pad=0.4", fc="#F8F9FA", ec="#CCC", alpha=0.9)
)
out1 = os.path.join(OUT, "mc2_network_pair1_clust.png")
plt.savefig(out1, dpi=160, bbox_inches="tight")
plt.close()
print(f"  Saved → {out1}")

# ── 图 2：betw_max 对比 ───────────────────────────────────────────────────────
gid_a, gid_b = pair2
# 确保 gid_b 是 betw_max 更高的那个
if gat_profile.loc[gid_a, "betw_max"] > gat_profile.loc[gid_b, "betw_max"]:
    gid_a, gid_b = gid_b, gid_a

betw_a = gat_profile.loc[gid_a, "betw_max"]
betw_b = gat_profile.loc[gid_b, "betw_max"]

# GridSpec: 两个网络面板 + 第三列专属给 colorbar
fig2 = plt.figure(figsize=(17, 7))
gs2  = fig2.add_gridspec(1, 3, width_ratios=[10, 10, 0.55], wspace=0.04,
                         left=0.01, right=0.97, top=0.84, bottom=0.14)
ax2_L    = fig2.add_subplot(gs2[0, 0])
ax2_R    = fig2.add_subplot(gs2[0, 1])
cbar_ax2 = fig2.add_subplot(gs2[0, 2])

draw_panel(ax2_L, gid_a,
           f"No dominant hub  (betw_max ≈ {betw_a:.3f})",
           "betw_max")
draw_panel(ax2_R, gid_b,
           f"Hub-dominated  (betw_max ≈ {betw_b:.3f})",
           "betw_max")

cbar2 = fig2.colorbar(sm, cax=cbar_ax2)
cbar2.set_label("Node Clustering Coefficient\n(deeper = denser local triangle)", fontsize=9)

fig2.suptitle(
    "MC2  ·  Figure 2 of 2:  No Dominant Hub vs. Hub-Dominated Structure\n"
    "Both sub-groups belong to the same KMeans cluster (similar density & avg_clustering).\n"
    "betweenness_max captures whether one player monopolises passing routes — invisible to KMeans.",
    fontsize=10.5, y=0.97, linespacing=1.7
)
fig2.text(
    0.5, 0.07,
    "Node size = weighted degree (larger = more passes)  |  "
    "Edge width = pass frequency\n"
    "LEFT:  no node is significantly larger → passing load spread evenly\n"
    "RIGHT: one node is visibly larger with more/thicker edges → single playmaker dominates distribution",
    ha="center", va="top", fontsize=8.5, color="#444",
    bbox=dict(boxstyle="round,pad=0.4", fc="#F8F9FA", ec="#CCC", alpha=0.9)
)
out2 = os.path.join(OUT, "mc2_network_pair2_betw.png")
plt.savefig(out2, dpi=160, bbox_inches="tight")
plt.close()
print(f"  Saved → {out2}")
print("\nDone.")
