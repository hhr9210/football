"""
interpret_gae_clusters.py
-------------------------
Extracts node-level feature distributions for each GAT-GAE K=4 cluster
to provide topological interpretation of unsupervised clustering results.

For each cluster:
  - Mean of each node feature (aggregated across all nodes in all graphs)
  - Distribution comparison across clusters
  - Heatmap + violin plots for publication

Usage:
    python interpret_gae_clusters.py
"""

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.stats import skew


def _gini(arr: np.ndarray) -> float:
    """Gini coefficient for a 1-D non-negative array."""
    arr = np.abs(arr)
    if arr.sum() == 0 or len(arr) == 0:
        return 0.0
    arr = np.sort(arr)
    n = len(arr)
    idx = np.arange(1, n + 1)
    return float((2 * (idx * arr).sum()) / (n * arr.sum()) - (n + 1) / n)

import data_loader       as dl
import graph_builder     as gb

OUT_DIR = "results/experiment_gae"
EMB_DIR = "results/experiment_gae"
K       = 4
SEED    = 42

NODE_FEAT_NAMES = [
    "in_degree",
    "out_degree",
    "weighted_in_degree",
    "weighted_out_degree",
    "clustering_coeff",
    "betweenness",
    "pagerank",
    "closeness",
    "in_out_ratio",
]

METRIC_NAMES = [
    "density", "degree_centralization", "avg_clustering",
    "avg_pass_weight", "weighted_degree_entropy", "pass_flow_centralization",
]


def main():
    print("\n" + "=" * 60)
    print("  GAT-GAE CLUSTER TOPOLOGICAL INTERPRETATION  (K=4)")
    print("=" * 60)

    # ── 1. Load embeddings → cluster ───────────────────────────────────────
    print("\n[1] Loading GAT-GAE embeddings and clustering K=4 …")
    X_gat_raw = np.load(os.path.join(EMB_DIR, "embeddings_gat_gae.npy"))
    X_gat     = StandardScaler().fit_transform(X_gat_raw)
    labels    = KMeans(n_clusters=K, random_state=SEED, n_init=20).fit_predict(X_gat)
    counts    = dict(zip(*np.unique(labels, return_counts=True)))
    print(f"  Cluster counts: {counts}")

    # ── 2. Load raw graphs to get node features ────────────────────────────
    print("\n[2] Rebuilding graphs to extract node features …")
    data_path = dl.download_dataset()
    events    = dl.load_events(data_path)
    passes    = dl.filter_passes(events)
    samples   = dl.build_team_match_samples(passes)
    samples   = gb.build_all_graphs(samples)
    print(f"  Loaded {len(samples)} samples")

    # ── 3. For each graph collect node feature statistics ──────────────────
    print("\n[3] Aggregating node features per graph …")
    # indices in NODE_FEAT_NAMES:
    #   4=clustering_coeff  5=betweenness  6=pagerank  7=closeness
    #   3=weighted_out_degree  8=in_out_ratio
    graph_node_means = []   # (n_graphs, 9)  – kept for backward compat
    graph_dist_rows  = []   # (n_graphs, 10) – new distributional stats

    for s in samples:
        data = gb.build_pyg_data(s["passes"], label=0)
        x    = data.x.numpy()          # (n_nodes, 9)
        graph_node_means.append(x.mean(axis=0))

        row = [
            x[:, 5].std(),               # betweenness_std
            x[:, 5].max(),               # betweenness_max
            _gini(x[:, 5]),              # betweenness_gini
            x[:, 4].std(),               # clust_coeff_std
            _gini(x[:, 6]),              # pagerank_gini
            x[:, 6].max(),               # pagerank_max
            x[:, 8].std(),               # degree_ratio_std
            float(skew(x[:, 8])),        # degree_ratio_skewness
            x[:, 7].std(),               # closeness_std
            x[:, 3].std(),               # weighted_outdeg_std
        ]
        graph_dist_rows.append(row)

    graph_node_means = np.array(graph_node_means)   # (16195, 9)
    graph_dist_arr   = np.array(graph_dist_rows)    # (16195, 10)

    DIST_FEAT_NAMES = [
        "betweenness_std", "betweenness_max", "betweenness_gini",
        "clust_coeff_std",
        "pagerank_gini", "pagerank_max",
        "degree_ratio_std", "degree_ratio_skewness",
        "closeness_std",
        "weighted_outdeg_std",
    ]

    # ── 4. Build per-cluster profiles ────────────────────────────────────
    print("\n[4] Building cluster profiles …")
    df_node = pd.DataFrame(graph_node_means, columns=NODE_FEAT_NAMES)
    df_node["cluster"] = labels

    df_dist = pd.DataFrame(graph_dist_arr, columns=DIST_FEAT_NAMES)
    df_dist["cluster"] = labels

    # Also load 6-dim metrics for combined profile
    X_metrics = np.load(os.path.join(EMB_DIR, "X_metrics_scaled.npy"))
    import feature_extraction as fe
    df_metrics = pd.DataFrame(
        pd.read_csv(os.path.join(EMB_DIR, "features_raw.csv"))
    )
    df_metrics["cluster"] = labels

    # Node feature profile
    prof_node_raw  = df_node.groupby("cluster")[NODE_FEAT_NAMES].mean()
    grand_m = df_node[NODE_FEAT_NAMES].mean()
    grand_s = df_node[NODE_FEAT_NAMES].std()
    prof_node_z = (prof_node_raw - grand_m) / grand_s

    # Distributional profile
    prof_dist_raw = df_dist.groupby("cluster")[DIST_FEAT_NAMES].mean()
    gd_m = df_dist[DIST_FEAT_NAMES].mean()
    gd_s = df_dist[DIST_FEAT_NAMES].std().replace(0, 1)
    prof_dist_z  = (prof_dist_raw - gd_m) / gd_s

    # Metric profile
    prof_met_raw = df_metrics.groupby("cluster")[METRIC_NAMES].mean()
    gm2 = df_metrics[METRIC_NAMES].mean()
    gs2 = df_metrics[METRIC_NAMES].std()
    prof_met_z   = (prof_met_raw - gm2) / gs2

    # ── 5. Print profiles ──────────────────────────────────────────────────
    print("\n  GAT-GAE K=4 ── Node Feature Profile (z-score):")
    print(prof_node_z.round(3).to_string())

    print("\n  GAT-GAE K=4 ── 6-Metric Profile (z-score):")
    print(prof_met_z.round(3).to_string())

    # Save CSVs
    prof_node_z.to_csv(os.path.join(OUT_DIR, "gae_k4_node_profile_zscore.csv"))
    prof_dist_z.to_csv(os.path.join(OUT_DIR, "gae_k4_dist_profile_zscore.csv"))
    prof_met_z.to_csv(os.path.join(OUT_DIR,  "gae_k4_metric_profile_zscore.csv"))

    # ── 6. Combined heatmap (node features + metrics side by side) ─────────
    print("\n[5] Plotting combined heatmap …")

    all_feats = NODE_FEAT_NAMES + METRIC_NAMES
    combined  = pd.concat([prof_node_z, prof_met_z], axis=1)

    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(combined.values, cmap="RdYlGn", aspect="auto", vmin=-2, vmax=2)
    ax.set_xticks(range(len(all_feats)))
    ax.set_xticklabels(all_feats, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(K))
    ax.set_yticklabels([f"Cluster {i}  (n={counts.get(i,0)})" for i in range(K)])
    # Separator between node feats and metrics
    ax.axvline(len(NODE_FEAT_NAMES) - 0.5, color="black", linewidth=2)
    ax.text(len(NODE_FEAT_NAMES) / 2 - 0.5, -0.7, "← Node Features →",
            ha="center", fontsize=8, transform=ax.transData)
    ax.text(len(NODE_FEAT_NAMES) + len(METRIC_NAMES) / 2 - 0.5, -0.7,
            "← Graph Metrics →", ha="center", fontsize=8, transform=ax.transData)
    plt.colorbar(im, ax=ax, label="Z-score")
    ax.set_title(
        f"GAT-GAE Unsupervised Clusters (K={K}) — Node Feature + Metric Profiles\n"
        "Left of line: topological node features  |  Right: aggregate graph metrics"
    )
    plt.tight_layout()
    hm_path = os.path.join(OUT_DIR, f"gae_k{K}_combined_heatmap.png")
    plt.savefig(hm_path, dpi=150)
    plt.close()
    print(f"  Saved → {hm_path}")

    # ── 6b. Distributional heatmap ────────────────────────────────────────
    print("\n[6b] Plotting distributional heatmap …")
    fig, ax = plt.subplots(figsize=(13, 4))
    im = ax.imshow(prof_dist_z.values, cmap="RdYlGn", aspect="auto", vmin=-2, vmax=2)
    ax.set_xticks(range(len(DIST_FEAT_NAMES)))
    ax.set_xticklabels(DIST_FEAT_NAMES, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(K))
    ax.set_yticklabels([f"Cluster {i}  (n={counts.get(i,0)})" for i in range(K)])
    for i in range(K):
        for j in range(len(DIST_FEAT_NAMES)):
            ax.text(j, i, f"{prof_dist_z.values[i, j]:.2f}",
                    ha="center", va="center", fontsize=7)
    plt.colorbar(im, ax=ax, label="Z-score")
    ax.set_title(
        f"GAT-GAE Clusters (K={K}) — Distributional Node-Feature Profile\n"
        "(std / max / Gini / skewness of per-player structural features)"
    )
    plt.tight_layout()
    dist_hm_path = os.path.join(OUT_DIR, f"gae_k{K}_dist_heatmap.png")
    plt.savefig(dist_hm_path, dpi=150)
    plt.close()
    print(f"  Saved → {dist_hm_path}")

    # ── 7. Tactical interpretation ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TACTICAL INTERPRETATION")
    print("=" * 60)

    ROLE_THRES = 0.4   # z-score threshold for "notably high/low"

    for c in range(K):
        row_n = prof_node_z.loc[c]
        row_d = prof_dist_z.loc[c]
        row_m = prof_met_z.loc[c]
        n_cnt = counts.get(c, 0)
        print(f"\n  Cluster {c}  (n={n_cnt}, {100*n_cnt/len(labels):.1f}%)")

        # Node features (mean)
        hi_n = [f for f in NODE_FEAT_NAMES if row_n[f] >  ROLE_THRES]
        lo_n = [f for f in NODE_FEAT_NAMES if row_n[f] < -ROLE_THRES]
        # Distributional stats
        hi_d = [f for f in DIST_FEAT_NAMES if row_d[f] >  ROLE_THRES]
        lo_d = [f for f in DIST_FEAT_NAMES if row_d[f] < -ROLE_THRES]
        # Metrics
        hi_m = [f for f in METRIC_NAMES if row_m[f] >  ROLE_THRES]
        lo_m = [f for f in METRIC_NAMES if row_m[f] < -ROLE_THRES]

        print(f"    Node feats HIGH : {hi_n if hi_n else '—'}")
        print(f"    Node feats LOW  : {lo_n if lo_n else '—'}")
        print(f"    Dist stats HIGH : {hi_d if hi_d else '—'}")
        print(f"    Dist stats LOW  : {lo_d if lo_d else '—'}")
        print(f"    Metrics   HIGH  : {hi_m if hi_m else '—'}")
        print(f"    Metrics   LOW   : {lo_m if lo_m else '—'}")

    print()

    # ── 8. Violin plots for 3 most discriminative features ─────────────────
    # Pick features with highest variance across cluster means
    node_var = prof_node_z.var(axis=0).sort_values(ascending=False)
    top3_node = node_var.index[:3].tolist()
    met_var   = prof_met_z.var(axis=0).sort_values(ascending=False)
    top3_met  = met_var.index[:3].tolist()

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    for ax, feat in zip(axes[0], top3_node):
        data_by_cluster = [
            df_node.loc[df_node["cluster"] == c, feat].values for c in range(K)
        ]
        parts = ax.violinplot(data_by_cluster, positions=range(K), showmedians=True)
        for pc, col in zip(parts["bodies"], colors):
            pc.set_facecolor(col); pc.set_alpha(0.7)
        ax.set_xticks(range(K)); ax.set_xticklabels([f"C{c}" for c in range(K)])
        ax.set_title(feat, fontsize=9); ax.grid(True, alpha=0.3)

    for ax, feat in zip(axes[1], top3_met):
        data_by_cluster = [
            df_metrics.loc[df_metrics["cluster"] == c, feat].values for c in range(K)
        ]
        parts = ax.violinplot(data_by_cluster, positions=range(K), showmedians=True)
        for pc, col in zip(parts["bodies"], colors):
            pc.set_facecolor(col); pc.set_alpha(0.7)
        ax.set_xticks(range(K)); ax.set_xticklabels([f"C{c}" for c in range(K)])
        ax.set_title(feat, fontsize=9); ax.grid(True, alpha=0.3)

    axes[0][0].set_ylabel("Node feature value")
    axes[1][0].set_ylabel("Metric value")
    fig.suptitle(f"GAT-GAE K={K}: Distribution of Most Discriminative Features\n"
                 "Top row: node features  |  Bottom row: graph metrics", fontsize=10)
    plt.tight_layout()
    vp_path = os.path.join(OUT_DIR, f"gae_k{K}_violin.png")
    plt.savefig(vp_path, dpi=150)
    plt.close()
    print(f"  Saved violin → {vp_path}")
    print()


if __name__ == "__main__":
    main()
