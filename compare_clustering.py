"""
compare_clustering.py
---------------------
Systematic comparison of traditional clustering methods vs GAT-GAE.

Design:
  Part A  Dynamic-K scan (K=2..8): KMeans, Agglomerative, GAT-GAE
          → Shows each method's natural K preference
  Part B  Fixed K=4 comparison table
          → Main result table for the paper
  Part C  Label cross-analysis: KMeans(K=4) vs Hierarchical(K=4) vs GAT-GAE(K=4)
          → ARI / NMI / cross-tabulation
  Part D  Dendrogram (Hierarchical only)
          → Visual justification for K=4 as natural break

Usage:
    python compare_clustering.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    adjusted_rand_score, normalized_mutual_info_score,
)
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage

OUT_DIR = "results/comparison"
EMB_DIR = "results/experiment_gae"
K_RANGE = range(2, 9)
K_FIXED = 4
SEED    = 42
os.makedirs(OUT_DIR, exist_ok=True)

# Node feature names (for later interpretation)
NODE_FEAT_NAMES = [
    "in_degree", "out_degree", "weighted_in_degree", "weighted_out_degree",
    "clustering_coeff", "betweenness", "pagerank", "closeness", "in_out_ratio",
]


# ── helpers ─────────────────────────────────────────────────────────────────

def eval_metrics(X, labels):
    ss   = min(5000, len(X))
    sil  = float(silhouette_score(X, labels, sample_size=ss, random_state=SEED))
    chi  = float(calinski_harabasz_score(X, labels))
    dbi  = float(davies_bouldin_score(X, labels))
    return {"silhouette": round(sil, 4), "chi": round(chi, 1), "dbi": round(dbi, 4)}


def kmeans_labels(X, k):
    return KMeans(n_clusters=k, random_state=SEED, n_init=20).fit_predict(X)


def hier_labels(X, k, linkage_method="ward"):
    return AgglomerativeClustering(n_clusters=k, linkage=linkage_method).fit_predict(X)


# ── Part A: Dynamic-K scan ──────────────────────────────────────────────────

def part_a(X_metrics, X_gat):
    print("\n" + "=" * 60)
    print("  PART A — Dynamic-K Scan (K=2..8)")
    print("=" * 60)

    methods = {
        "KMeans":       lambda k: kmeans_labels(X_metrics, k),
        "Hierarchical": lambda k: hier_labels(X_metrics, k),
        "GAT-GAE":      lambda k: kmeans_labels(X_gat, k),
    }
    spaces = {
        "KMeans":       X_metrics,
        "Hierarchical": X_metrics,
        "GAT-GAE":      X_gat,
    }

    scan_results = {}
    for name, fn in methods.items():
        X = spaces[name]
        print(f"\n  {name}")
        print(f"  {'K':>4}  {'Silhouette':>12}  {'CHI':>10}  {'DBI':>8}")
        print("  " + "-" * 40)
        best_k, best_sil = 2, -1
        scan_results[name] = {}
        for k in K_RANGE:
            lbl = fn(k)
            m   = eval_metrics(X, lbl)
            scan_results[name][k] = {**m, "labels": lbl}
            print(f"  {k:>4}  {m['silhouette']:>12.4f}  {m['chi']:>10.1f}  {m['dbi']:>8.4f}")
            if m["silhouette"] > best_sil:
                best_sil = m["silhouette"]; best_k = k
        print(f"  → Best K = {best_k}  (Sil={best_sil:.4f})")
        scan_results[name]["best_k"] = best_k

    # Plot K-curves
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"KMeans": "#4C72B0", "Hierarchical": "#55A868", "GAT-GAE": "#DD8452"}
    for name, data in scan_results.items():
        ks   = sorted(k for k in data if isinstance(k, int))
        sils = [data[k]["silhouette"] for k in ks]
        bk   = data["best_k"]
        ax.plot(ks, sils, marker="o", label=name, color=colors[name])
        ax.axvline(bk, color=colors[name], linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("K"); ax.set_ylabel("Silhouette (own space)")
    ax.set_title("Dynamic-K Scan: Traditional vs GAT-GAE\n(each in its own feature space)")
    ax.set_xticks(list(K_RANGE)); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "partA_k_scan.png"), dpi=150)
    plt.close()
    print(f"\n  Saved → {OUT_DIR}/partA_k_scan.png")
    return scan_results


# ── Part B: Fixed K=4 comparison table ─────────────────────────────────────

def part_b(X_metrics, X_gat):
    print("\n" + "=" * 60)
    print(f"  PART B — Fixed K={K_FIXED} Comparison Table")
    print("=" * 60)

    rows = []

    # Traditional methods (evaluated in 6-dim metrics space)
    for name, fn in [("KMeans",       lambda: kmeans_labels(X_metrics, K_FIXED)),
                     ("Agglomerative_ward",   lambda: hier_labels(X_metrics, K_FIXED, "ward")),
                     ("Agglomerative_complete", lambda: hier_labels(X_metrics, K_FIXED, "complete")),
                     ("Agglomerative_average", lambda: hier_labels(X_metrics, K_FIXED, "average"))]:
        lbl = fn()
        m   = eval_metrics(X_metrics, lbl)
        row = {"method": name, "space": "6-dim metrics", "K": K_FIXED,
               **m, "labels": lbl}
        rows.append(row)
        print(f"  {name:<28}  Sil={m['silhouette']:.4f}  CHI={m['chi']:.1f}  DBI={m['dbi']:.4f}")

    # GAT-GAE (evaluated in own 32-dim space)
    lbl_gat = kmeans_labels(X_gat, K_FIXED)
    m_gat   = eval_metrics(X_gat, lbl_gat)
    rows.append({"method": "GAT-GAE", "space": "32-dim GAT", "K": K_FIXED,
                 **m_gat, "labels": lbl_gat})
    print(f"  {'GAT-GAE':<28}  Sil={m_gat['silhouette']:.4f}  CHI={m_gat['chi']:.1f}  DBI={m_gat['dbi']:.4f}")

    # Save table (without labels column)
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "labels"} for r in rows])
    df.to_csv(os.path.join(OUT_DIR, "partB_fixed_k4_table.csv"), index=False)
    print(f"\n  Saved → {OUT_DIR}/partB_fixed_k4_table.csv")

    return rows


# ── Part C: Cross-analysis of labels ───────────────────────────────────────

def part_c(rows, X_metrics):
    print("\n" + "=" * 60)
    print("  PART C — Label Cross-Analysis (ARI / NMI)")
    print("=" * 60)

    # Use KMeans as the reference
    ref_row  = next(r for r in rows if r["method"] == "KMeans")
    ref_lbl  = ref_row["labels"]
    gat_lbl  = next(r for r in rows if r["method"] == "GAT-GAE")["labels"]

    print(f"\n  Reference: KMeans(K={K_FIXED})")
    print(f"  {'Method':<28}  {'ARI':>8}  {'NMI':>8}  {'Disagree%':>10}")
    print("  " + "-" * 58)

    ari_rows = []
    for r in rows:
        if r["method"] == "KMeans":
            continue
        ari  = adjusted_rand_score(ref_lbl, r["labels"])
        nmi  = normalized_mutual_info_score(ref_lbl, r["labels"])
        dis  = 100 * (ref_lbl != r["labels"]).mean()
        print(f"  {r['method']:<28}  {ari:>8.4f}  {nmi:>8.4f}  {dis:>10.1f}%")
        ari_rows.append({"method": r["method"], "ARI_vs_KMeans": round(ari, 4),
                         "NMI_vs_KMeans": round(nmi, 4), "disagree_pct": round(dis, 1)})

    pd.DataFrame(ari_rows).to_csv(os.path.join(OUT_DIR, "partC_ari_nmi.csv"), index=False)

    # 2x2 cross-tab: KMeans vs GAT-GAE
    cross = pd.crosstab(
        pd.Series(ref_lbl, name="KMeans_cluster"),
        pd.Series(gat_lbl, name="GAT_cluster"),
    )
    cross_pct = cross.div(cross.sum().sum()) * 100
    print(f"\n  KMeans(K=4) × GAT-GAE(K=4) cross-tabulation (%):")
    print(cross_pct.round(1).to_string())
    cross.to_csv(os.path.join(OUT_DIR, "partC_crosstab_kmeans_gat.csv"))

    # Heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cross_pct.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(cross_pct.shape[1]))
    ax.set_xticklabels([f"GAT-C{c}" for c in cross_pct.columns])
    ax.set_yticks(range(cross_pct.shape[0]))
    ax.set_yticklabels([f"KM-C{r}" for r in cross_pct.index])
    for r in range(cross_pct.shape[0]):
        for c in range(cross_pct.shape[1]):
            ax.text(c, r, f"{cross_pct.values[r,c]:.1f}%",
                    ha="center", va="center", fontsize=9)
    plt.colorbar(im, ax=ax, label="%")
    ax.set_title(f"KMeans(K=4) × GAT-GAE(K=4)\nLabel Agreement (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "partC_crosstab.png"), dpi=150)
    plt.close()
    print(f"\n  Saved → {OUT_DIR}/partC_crosstab.png")
    return ref_lbl, gat_lbl


# ── Part D: Dendrogram ──────────────────────────────────────────────────────

def part_d(X_metrics):
    print("\n" + "=" * 60)
    print("  PART D — Hierarchical Dendrogram")
    print("=" * 60)

    # Sub-sample for readability (dendrogram with 16k points is unreadable)
    rng  = np.random.default_rng(SEED)
    idx  = rng.choice(len(X_metrics), size=300, replace=False)
    X_sub = X_metrics[idx]

    Z = linkage(X_sub, method="ward")

    fig, ax = plt.subplots(figsize=(14, 5))
    dendrogram(Z, ax=ax, truncate_mode="lastp", p=40,
               leaf_rotation=90, leaf_font_size=7,
               color_threshold=Z[-3, 2])   # colour at K≈4 cut
    ax.axhline(Z[-3, 2], color="red", linestyle="--", linewidth=1.2,
               label=f"K=4 cut (height={Z[-3,2]:.2f})")
    ax.axhline(Z[-1, 2], color="orange", linestyle=":", linewidth=1.0,
               label=f"K=2 cut (height={Z[-1,2]:.2f})")
    ax.set_title("Ward Linkage Dendrogram (300-sample subset)\n"
                 "Red dashed = K=4 cut  |  Orange dotted = K=2 cut")
    ax.set_ylabel("Merge distance"); ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "partD_dendrogram.png"), dpi=150)
    plt.close()
    print(f"  Saved → {OUT_DIR}/partD_dendrogram.png")


# ── main ────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  CLUSTERING COMPARISON EXPERIMENT")
    print("=" * 60)

    # Load data
    X_metrics = np.load(os.path.join(EMB_DIR, "X_metrics_scaled.npy"))
    X_gat_raw = np.load(os.path.join(EMB_DIR, "embeddings_gat_gae.npy"))
    X_gat     = StandardScaler().fit_transform(X_gat_raw)
    print(f"  Metrics: {X_metrics.shape}   GAT-GAE: {X_gat.shape}")

    scan  = part_a(X_metrics, X_gat)
    rows  = part_b(X_metrics, X_gat)
    km4, gat4 = part_c(rows, X_metrics)
    part_d(X_metrics)

    print("\n" + "=" * 60)
    print("  ALL DONE  →  results/comparison/")
    print("=" * 60)


if __name__ == "__main__":
    main()
