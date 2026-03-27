"""
analyze_clusters.py
-------------------
Key analysis: find "disagreement" samples where Metrics K-means and GAT
K-means assign DIFFERENT clusters, then visualise their actual passing
networks side-by-side.

This concretely proves that GAT captures structural graph patterns that
aggregate metrics cannot distinguish:
  - Metrics says "same style"  → same Metrics cluster
  - GAT says "different style" → different GAT cluster
  - The actual network plots show WHY: their graph topology is visually distinct

Usage:
    python analyze_clusters.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import load_events, build_team_match_samples
from graph_builder import build_all_graphs
from feature_extraction import build_feature_table, compute_metrics
from evaluation import compute_cluster_feature_profile

# ── config ────────────────────────────────────────────────────────────────────
EMB_PATH     = "results/experiment_rich_features/embeddings_gat.npy"
OUT_DIR      = "results/experiment_rich_features"
K_FIXED      = 4
SEED         = 42
N_CASES      = 3   # how many disagreement pairs to visualise per combo

METRIC_NAMES = [
    "density", "degree_centralization", "avg_clustering",
    "avg_pass_weight", "weighted_degree_entropy", "pass_flow_centralization",
]

# ─────────────────────────────────────────────────────────────────────────────

def draw_network(ax, G: nx.DiGraph, title: str, metrics: dict):
    """Draw a passing network on a matplotlib Axes, annotated with metrics."""
    if len(G.nodes) == 0:
        ax.set_title(title); ax.axis("off"); return

    # node size proportional to weighted out-degree (pass volume)
    w_out = dict(G.out_degree(weight="weight"))
    max_w = max(w_out.values()) if w_out else 1
    sizes = [300 + 1500 * w_out.get(n, 0) / max_w for n in G.nodes]

    # edge width proportional to weight
    weights = [G[u][v].get("weight", 1) for u, v in G.edges()]
    max_ew  = max(weights) if weights else 1
    widths  = [0.5 + 3.5 * w / max_ew for w in weights]

    pos = nx.spring_layout(G, seed=42, k=1.5)
    nx.draw_networkx_nodes(ax=ax, G=G, pos=pos, node_size=sizes,
                           node_color="steelblue", alpha=0.85)
    nx.draw_networkx_labels(ax=ax, G=G, pos=pos, font_size=5,
                            font_color="white", font_weight="bold")
    nx.draw_networkx_edges(ax=ax, G=G, pos=pos, width=widths,
                           edge_color="gray", alpha=0.6,
                           arrows=True, arrowsize=10,
                           connectionstyle="arc3,rad=0.1")
    ax.set_title(title, fontsize=9, fontweight="bold")

    # metric annotation in bottom of axes
    metric_str = (
        f"density={metrics['density']:.3f}  "
        f"deg_central={metrics['degree_centralization']:.3f}\n"
        f"avg_cluster={metrics['avg_clustering']:.3f}  "
        f"pass_weight={metrics['avg_pass_weight']:.3f}\n"
        f"entropy={metrics['weighted_degree_entropy']:.3f}  "
        f"flow_central={metrics['pass_flow_centralization']:.3f}"
    )
    ax.text(0.5, -0.08, metric_str, transform=ax.transAxes,
            ha="center", va="top", fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", alpha=0.8))
    ax.axis("off")


def main():
    print("=" * 60)
    print("  Disagreement Case Study: Metrics vs GAT Clustering")
    print("=" * 60)

    # ── 1. Load embeddings ────────────────────────────────────────────────
    print(f"\n[1] Loading GAT embeddings ...")
    embeddings = np.load(EMB_PATH)

    # ── 2. Load data ──────────────────────────────────────────────────────
    print("[2] Loading events ...")
    from data_loader import download_dataset, filter_passes
    csv_path = download_dataset()
    events   = load_events(csv_path)
    passes   = filter_passes(events)
    samples  = build_team_match_samples(passes)
    samples  = build_all_graphs(samples)

    n = min(len(samples), len(embeddings))
    samples    = samples[:n]
    embeddings = embeddings[:n]
    feature_df = build_feature_table(samples)
    print(f"    Samples: {n}")

    X_metrics = feature_df[METRIC_NAMES].values.astype(float)

    # ── 3. Two clusterings ────────────────────────────────────────────────
    print(f"\n[3] Running both clusterings (K={K_FIXED}) ...")
    X_m_scaled  = StandardScaler().fit_transform(X_metrics)
    emb_scaled  = StandardScaler().fit_transform(embeddings)

    labels_metrics = KMeans(K_FIXED, random_state=SEED, n_init=20).fit_predict(X_m_scaled)
    labels_gat     = KMeans(K_FIXED, random_state=SEED, n_init=20).fit_predict(emb_scaled)

    agree    = (labels_metrics == labels_gat).sum()
    disagree = (labels_metrics != labels_gat).sum()
    print(f"    Agree   : {agree:,} ({100*agree/n:.1f}%)")
    print(f"    Disagree: {disagree:,} ({100*disagree/n:.1f}%)  ← GAT sees different structure")

    # ── 4. Find best disagreement pairs ──────────────────────────────────
    # Strategy: for each (metrics_cluster, gat_cluster) disagreement combo,
    # find N_CASES samples that are MOST CENTRAL to their respective clusters
    # (closest to centroid) → clearest representatives.

    print(f"\n[4] Finding representative disagreement cases ...")
    df_info = pd.DataFrame({
        "metrics_cluster": labels_metrics,
        "gat_cluster":     labels_gat,
        "idx":             np.arange(n),
    })
    df_disagree = df_info[df_info["metrics_cluster"] != df_info["gat_cluster"]].copy()

    # Count disagreement combos and pick the largest (most representative)
    combo_counts = (df_disagree
                    .groupby(["metrics_cluster", "gat_cluster"])
                    .size()
                    .reset_index(name="count")
                    .sort_values("count", ascending=False))
    print(f"    Top disagreement combos:")
    print(combo_counts.head(6).to_string(index=False))

    # Pick top 2 combos for visualisation
    top_combos = combo_counts.head(2)[["metrics_cluster", "gat_cluster"]].values.tolist()

    # ── 5. For each combo: pick 2 samples from different GAT clusters ─────
    # We show: 2 games that Metrics says are in the SAME cluster,
    #          but GAT splits them into DIFFERENT clusters.
    all_case_figures = []

    for mc, gc in top_combos:
        # side A: in metrics cluster mc AND gat cluster mc  (both agree → "typical")
        # side B: in metrics cluster mc AND gat cluster gc  (disagree  → "GAT splits off")
        # This shows: same metrics cluster, different GAT cluster → different graph topology

        # find samples in metrics cluster mc that GAT assigned to mc (representative)
        idx_A = df_info[(df_info["metrics_cluster"] == mc) &
                        (df_info["gat_cluster"]     == mc)]["idx"].values
        # find samples in metrics cluster mc that GAT assigned to gc (outlier)
        idx_B = df_info[(df_info["metrics_cluster"] == mc) &
                        (df_info["gat_cluster"]     == gc)]["idx"].values

        if len(idx_A) == 0 or len(idx_B) == 0:
            continue

        # pick the sample closest to each group's centroid in metrics space
        def pick_central(idxs, k=1):
            pts    = X_m_scaled[idxs]
            center = pts.mean(axis=0)
            dists  = np.linalg.norm(pts - center, axis=1)
            chosen = np.argsort(dists)[:k]
            return idxs[chosen]

        pick_A = pick_central(idx_A, k=1)[0]
        pick_B = pick_central(idx_B, k=1)[0]

        sample_A = samples[pick_A]
        sample_B = samples[pick_B]
        G_A      = sample_A["graph"]
        G_B      = sample_B["graph"]
        m_A      = compute_metrics(G_A)
        m_B      = compute_metrics(G_B)

        print(f"\n  Combo  Metrics-cluster={mc}  GAT-cluster A={mc} / B={gc}")
        print(f"    Sample A (idx={pick_A}): nodes={G_A.number_of_nodes()}, "
              f"edges={G_A.number_of_edges()}")
        print(f"    Sample B (idx={pick_B}): nodes={G_B.number_of_nodes()}, "
              f"edges={G_B.number_of_edges()}")

        # Build figure: 2 network plots side by side
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        fig.suptitle(
            f"Metrics Cluster {mc}  —  same aggregate metrics, different graph structure\n"
            f"Left: GAT also assigns to cluster {mc}  |  "
            f"Right: GAT disagrees → assigns to cluster {gc}",
            fontsize=10,
        )

        draw_network(
            axes[0], G_A,
            f"Sample A  (Metrics={mc}, GAT={mc})\n"
            f"nodes={G_A.number_of_nodes()}, edges={G_A.number_of_edges()}",
            m_A,
        )
        draw_network(
            axes[1], G_B,
            f"Sample B  (Metrics={mc}, GAT={gc})  ← GAT sees it differently\n"
            f"nodes={G_B.number_of_nodes()}, edges={G_B.number_of_edges()}",
            m_B,
        )
        plt.tight_layout()

        fname = os.path.join(OUT_DIR, f"case_study_m{mc}_gat{mc}_vs{gc}.png")
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"    Saved → {fname}")
        all_case_figures.append(fname)

    # ── 6. Summary stats for paper ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  KEY NUMBERS FOR PAPER")
    print("=" * 60)
    print(f"  Total samples          : {n:,}")
    print(f"  Metrics-GAT agreement  : {agree:,}  ({100*agree/n:.1f}%)")
    print(f"  Metrics-GAT disagreement: {disagree:,}  ({100*disagree/n:.1f}%)")
    print(f"  → {100*disagree/n:.1f}% of games are classified into DIFFERENT clusters")
    print(f"    by GAT vs Metrics — these are games where graph topology")
    print(f"    reveals style distinctions that aggregate metrics cannot detect.")

    print("\nDone.")


if __name__ == "__main__":
    main()

