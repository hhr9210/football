"""
evaluation.py
-------------
Evaluation, comparison, and visualisation of all classification models.

This module aggregates results from both traditional ML baselines and GNN
models into a unified comparison framework.

Public API  (original)
----------------------
  build_comparison_table(results)       → pd.DataFrame
  print_comparison_table(results)       → None (prints to stdout)
  plot_confusion_matrices(results, save_dir)
  plot_model_comparison(results, save_dir)
  plot_training_history(history, model_name, save_dir)
  save_all(results, gnn_histories, save_dir)

Public API  (NEW – research extensions)
----------------------------------------
  compute_clustering_comparison(labels_a, labels_b) → dict (ARI, NMI)
  plot_cluster_mapping_matrix(labels_a, labels_b, save_path)
  plot_embedding(embeddings, labels, method, title, save_path)
  compute_cluster_feature_profile(feature_df, labels, metric_names) → pd.DataFrame
  plot_cluster_profiles(profile_df, save_path)
  save_clustering_results(cluster_info, save_dir)
  print_subcluster_insights(labels_metrics, labels_gnn)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for server / CI
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def build_comparison_table(results: dict) -> pd.DataFrame:
    """
    Build a summary DataFrame from a results dict.

    Parameters
    ----------
    results : dict  mapping model_name → dict with keys
                    'accuracy', 'macro_f1', 'input_type'

    Returns
    -------
    pd.DataFrame with columns: Model, Input, Accuracy, Macro F1
    """
    rows = []
    for name, res in results.items():
        rows.append(
            {
                "Model":    name,
                "Input":    res.get("input_type", "metrics"),
                "Accuracy": round(float(res["accuracy"]), 4),
                "Macro F1": round(float(res["macro_f1"]), 4),
            }
        )
    df = pd.DataFrame(rows).sort_values("Macro F1", ascending=False).reset_index(drop=True)
    return df


def print_comparison_table(results: dict) -> None:
    """Print a formatted comparison table to stdout."""
    df = build_comparison_table(results)
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON SUMMARY")
    print("=" * 60)
    print(df.to_string(index=False))
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Confusion matrix plots
# ---------------------------------------------------------------------------

def plot_confusion_matrices(
    results: dict,
    save_dir: str = "outputs",
    class_names: list | None = None,
) -> None:
    """
    Plot and save a confusion matrix for each model in results.

    Parameters
    ----------
    results    : dict  model_name → dict with 'y_true', 'y_pred'
    save_dir   : directory where PNG files are saved
    class_names: optional list of class label strings
    """
    os.makedirs(save_dir, exist_ok=True)

    for name, res in results.items():
        y_true = np.array(res["y_true"])
        y_pred = np.array(res["y_pred"])

        cm   = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=class_names,
        )
        fig, ax = plt.subplots(figsize=(6, 5))
        disp.plot(ax=ax, colorbar=True, cmap="Blues")
        ax.set_title(f"Confusion Matrix – {name}")
        plt.tight_layout()

        safe_name = name.replace(" ", "_").replace("/", "-")
        path      = os.path.join(save_dir, f"cm_{safe_name}.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  Saved confusion matrix → {path}")


# ---------------------------------------------------------------------------
# Bar-chart model comparison
# ---------------------------------------------------------------------------

def plot_model_comparison(
    results: dict,
    save_dir: str = "outputs",
) -> None:
    """
    Grouped bar chart comparing Accuracy and Macro F1 across all models.

    Parameters
    ----------
    results  : dict  model_name → dict with 'accuracy', 'macro_f1'
    save_dir : output directory
    """
    os.makedirs(save_dir, exist_ok=True)

    df = build_comparison_table(results)
    x  = np.arange(len(df))
    w  = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(df) * 1.5), 6))
    bars1 = ax.bar(x - w / 2, df["Accuracy"], w, label="Accuracy", color="#4C72B0")
    bars2 = ax.bar(x + w / 2, df["Macro F1"], w, label="Macro F1", color="#DD8452")

    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_title("Classification Performance: Traditional ML vs GNN")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"].tolist(), rotation=20, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend()

    # Annotate bars
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center", va="bottom", fontsize=8,
        )

    plt.tight_layout()
    path = os.path.join(save_dir, "model_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved comparison chart → {path}")


# ---------------------------------------------------------------------------
# Training history plot
# ---------------------------------------------------------------------------

def plot_training_history(
    history: dict,
    model_name: str = "GNN",
    save_dir: str = "outputs",
) -> None:
    """
    Plot train / val loss and validation accuracy over epochs.

    Parameters
    ----------
    history    : dict with lists 'train_loss', 'val_loss', 'val_acc'
    model_name : used in the figure title and filename
    save_dir   : output directory
    """
    os.makedirs(save_dir, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss subplot
    axes[0].plot(epochs, history["train_loss"], label="Train loss", color="#4C72B0")
    axes[0].plot(epochs, history["val_loss"],   label="Val loss",   color="#DD8452")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_title(f"{model_name} – Loss curves")
    axes[0].legend()

    # Accuracy subplot
    axes[1].plot(epochs, history["val_acc"], label="Val accuracy", color="#55A868")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"{model_name} – Validation accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()

    plt.tight_layout()
    safe_name = model_name.replace(" ", "_")
    path = os.path.join(save_dir, f"history_{safe_name}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved training history → {path}")


# ---------------------------------------------------------------------------
# Convenience: save everything at once
# ---------------------------------------------------------------------------

def save_all(
    results: dict,
    gnn_histories: dict,
    save_dir: str = "outputs",
    class_names: list | None = None,
) -> None:
    """
    Run all evaluation outputs in one call.

    Parameters
    ----------
    results       : unified results dict (ML + GNN entries)
    gnn_histories : dict  gnn_model_name → history dict
    save_dir      : root output directory
    class_names   : optional list of class label strings for confusion matrices
    """
    print_comparison_table(results)

    # Save comparison table as CSV
    os.makedirs(save_dir, exist_ok=True)
    df = build_comparison_table(results)
    csv_path = os.path.join(save_dir, "comparison_table.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved comparison table → {csv_path}")

    plot_confusion_matrices(results, save_dir=save_dir, class_names=class_names)
    plot_model_comparison(results, save_dir=save_dir)

    for gnn_name, history in gnn_histories.items():
        plot_training_history(history, model_name=gnn_name, save_dir=save_dir)


# ===========================================================================
# NEW – Research-grade clustering comparison and analysis
# ===========================================================================

def compute_clustering_comparison(
    labels_a: np.ndarray,
    labels_b: np.ndarray,
    name_a: str = "Metrics",
    name_b: str = "GNN",
) -> dict:
    """
    Compute Adjusted Rand Index (ARI) and Normalised Mutual Information (NMI)
    between two clustering assignments.

    ARI measures how much the two partitions agree (corrected for chance).
    NMI captures the shared information between them, normalised to [0, 1].
    Both metrics are independent of cluster label permutations.

    Parameters
    ----------
    labels_a / labels_b : np.ndarray of int  (same length)
    name_a / name_b     : human-readable names for logging

    Returns
    -------
    dict with keys: method_a, method_b, ari, nmi,
                    k_a (nb of unique clusters in a), k_b (nb in b)
    """
    ari = float(adjusted_rand_score(labels_a, labels_b))
    nmi = float(normalized_mutual_info_score(labels_a, labels_b, average_method="arithmetic"))
    return {
        "method_a": name_a,
        "method_b": name_b,
        "k_a":      int(len(np.unique(labels_a))),
        "k_b":      int(len(np.unique(labels_b))),
        "ari":      round(ari, 4),
        "nmi":      round(nmi, 4),
    }


def plot_cluster_mapping_matrix(
    labels_a: np.ndarray,
    labels_b: np.ndarray,
    name_a: str = "Metrics clusters",
    name_b: str = "GNN clusters",
    save_path: str | None = None,
) -> None:
    """
    Heatmap showing how metric-based clusters map to GNN-based clusters.

    Each cell (i, j) shows the count of samples assigned to metrics-cluster i
    AND gnn-cluster j.  This reveals whether GNN clusters correspond to,
    split, or merge the metric-based groupings.

    Parameters
    ----------
    labels_a  : cluster assignments from method A (rows)
    labels_b  : cluster assignments from method B (columns)
    save_path : file path to save; shows interactive plot if None
    """
    ka = sorted(np.unique(labels_a).tolist())
    kb = sorted(np.unique(labels_b).tolist())
    mat = np.zeros((len(ka), len(kb)), dtype=int)

    for i, ca in enumerate(ka):
        for j, cb in enumerate(kb):
            mat[i, j] = int(np.sum((labels_a == ca) & (labels_b == cb)))

    fig, ax = plt.subplots(figsize=(max(6, len(kb) + 1), max(5, len(ka) + 1)))
    im = ax.imshow(mat, cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="Sample count")

    ax.set_xticks(range(len(kb)))
    ax.set_yticks(range(len(ka)))
    ax.set_xticklabels([f"{name_b} {c}" for c in kb])
    ax.set_yticklabels([f"{name_a} {c}" for c in ka])
    ax.set_xlabel(name_b)
    ax.set_ylabel(name_a)
    ax.set_title(f"Cluster Mapping: {name_a} vs {name_b}")

    for i in range(len(ka)):
        for j in range(len(kb)):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center",
                    fontsize=11, color="black" if mat[i, j] < mat.max() * 0.7 else "white")

    plt.tight_layout()
    _save_or_show(save_path)
    if save_path:
        print(f"  Saved cluster mapping matrix → {save_path}")


def plot_embedding(
    embeddings: np.ndarray,
    labels: np.ndarray,
    method: str = "pca",
    title: str = "GNN Embedding",
    save_path: str | None = None,
) -> None:
    """
    2-D scatter plot of GNN graph embeddings coloured by cluster assignment.

    Use this to visualise whether the GNN's internal representation of
    passing networks separates tactical styles more clearly than the
    hand-crafted metric space.

    Parameters
    ----------
    embeddings : np.ndarray (n_graphs, embedding_dim)
    labels     : np.ndarray of int  cluster assignments
    method     : 'pca' or 'tsne'
    title      : figure title
    save_path  : save to file if given, else show interactively
    """
    method = method.lower()
    if method == "tsne":
        perp = min(30, max(5, len(embeddings) // 5))
        reducer = TSNE(n_components=2, random_state=42, perplexity=perp)
        reduced = reducer.fit_transform(embeddings)
        axis_label = "t-SNE"
    else:
        reducer = PCA(n_components=2)
        reduced = reducer.fit_transform(embeddings)
        var_ratio = reducer.explained_variance_ratio_
        axis_label = "PC"
        title += f"  (PCA var: {var_ratio[0]:.1%} + {var_ratio[1]:.1%})"

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(reduced[:, 0], reduced[:, 1],
                    c=labels, cmap="tab10", alpha=0.75, s=40, edgecolors="none")
    plt.colorbar(sc, ax=ax, label="Cluster")
    ax.set_title(title)
    ax.set_xlabel(f"{axis_label} 1")
    ax.set_ylabel(f"{axis_label} 2")
    plt.tight_layout()
    _save_or_show(save_path)
    if save_path:
        print(f"  Saved embedding plot → {save_path}")


def compute_cluster_feature_profile(
    feature_df: pd.DataFrame,
    labels: np.ndarray,
    metric_names: list,
) -> pd.DataFrame:
    """
    Compute mean feature value per cluster.

    Returns a DataFrame with one row per cluster and one column per metric,
    useful for characterising what each cluster means tactically.

    Parameters
    ----------
    feature_df   : original (un-scaled) feature table
    labels       : cluster assignments aligned with feature_df rows
    metric_names : list of column names to use

    Returns
    -------
    pd.DataFrame  index = cluster label, columns = metric_names
    """
    df = feature_df[metric_names].copy()
    df["cluster"] = labels
    profile = df.groupby("cluster")[metric_names].mean().round(4)
    return profile


def plot_cluster_profiles(
    profile_df: pd.DataFrame,
    title: str = "Average feature profile per cluster",
    save_path: str | None = None,
) -> None:
    """
    Dual-panel cluster feature profile: z-score bar chart + heatmap.

    Z-score normalization (per column) ensures all metrics are on the same
    scale, making cross-cluster differences visible regardless of raw units.

    Parameters
    ----------
    profile_df : output of compute_cluster_feature_profile
    save_path  : save path or None for interactive display
    """
    # ── z-score normalise across clusters (per metric column) ────────────
    zscore_df = profile_df.copy().astype(float)
    for col in zscore_df.columns:
        mu  = zscore_df[col].mean()
        std = zscore_df[col].std(ddof=0)
        zscore_df[col] = (zscore_df[col] - mu) / (std + 1e-9)

    n_clusters = len(profile_df)
    n_metrics  = len(profile_df.columns)
    x          = np.arange(n_metrics)
    width      = 0.8 / n_clusters
    cmap       = plt.get_cmap("tab10")

    fig, axes = plt.subplots(1, 2, figsize=(max(14, n_metrics * 2), 5))

    # ── Left panel: z-score bar chart ─────────────────────────────────────
    ax = axes[0]
    for i, (cluster_id, row) in enumerate(zscore_df.iterrows()):
        offset = (i - n_clusters / 2 + 0.5) * width
        ax.bar(x + offset, row.values, width,
               label=f"Cluster {cluster_id}", color=cmap(i), alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(profile_df.columns.tolist(), rotation=30, ha="right")
    ax.set_ylabel("Z-score (relative to cluster mean)")
    ax.set_title(f"{title}\n(z-score normalised)")
    ax.legend(fontsize=8)

    # ── Right panel: heatmap ──────────────────────────────────────────────
    ax2 = axes[1]
    import matplotlib.colors as mcolors
    im = ax2.imshow(zscore_df.values, aspect="auto", cmap="RdYlGn",
                    vmin=-2, vmax=2)
    ax2.set_xticks(range(n_metrics))
    ax2.set_xticklabels(profile_df.columns.tolist(), rotation=30, ha="right")
    ax2.set_yticks(range(n_clusters))
    ax2.set_yticklabels([f"Cluster {i}" for i in profile_df.index])
    ax2.set_title("Feature heatmap\n(red = below avg, green = above avg)")
    plt.colorbar(im, ax=ax2, label="Z-score")
    # Annotate cells with z-score values
    for r in range(n_clusters):
        for c in range(n_metrics):
            ax2.text(c, r, f"{zscore_df.values[r, c]:+.2f}",
                     ha="center", va="center", fontsize=7,
                     color="black")

    plt.tight_layout()
    _save_or_show(save_path)
    if save_path:
        print(f"  Saved cluster profile plot → {save_path}")


def save_clustering_results(
    cluster_info: list,
    save_dir: str = "outputs",
) -> None:
    """
    Save a list of clustering result dicts to CSV and a text summary.

    Each dict in cluster_info should have keys:
      method, k, silhouette, ari (optional), nmi (optional)

    Parameters
    ----------
    cluster_info : list of dicts
    save_dir     : output directory
    """
    os.makedirs(save_dir, exist_ok=True)
    df = pd.DataFrame(cluster_info)

    csv_path = os.path.join(save_dir, "cluster_analysis.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved cluster analysis → {csv_path}")

    txt_path = os.path.join(save_dir, "ari_nmi_scores.txt")
    with open(txt_path, "w") as f:
        f.write("Clustering Comparison Scores\n")
        f.write("=" * 50 + "\n\n")
        for row in cluster_info:
            f.write(f"Method : {row.get('method', '?')}\n")
            f.write(f"K      : {row.get('k', '?')}\n")
            f.write(f"Silhouette: {row.get('silhouette', 'N/A')}\n")
            if "ari" in row:
                f.write(f"ARI    : {row['ari']}\n")
                f.write(f"NMI    : {row['nmi']}\n")
            f.write("\n")
    print(f"  Saved ARI/NMI scores → {txt_path}")


def print_subcluster_insights(
    labels_metrics: np.ndarray,
    labels_gnn: np.ndarray,
) -> None:
    """
    Detect and print cases where the GNN splits a metrics cluster into
    multiple sub-clusters, or merges several metrics clusters into one.

    This analysis supports the thesis argument that GNNs discover finer-
    grained or differently-organised tactical structure.
    """
    print("\n" + "=" * 60)
    print("  STRUCTURAL INSIGHT: Metrics vs GNN Clusters")
    print("=" * 60)

    m_clusters = sorted(np.unique(labels_metrics).tolist())
    g_clusters = sorted(np.unique(labels_gnn).tolist())

    for mc in m_clusters:
        mask = labels_metrics == mc
        n_total = int(mask.sum())
        gnn_sub = np.unique(labels_gnn[mask]).tolist()
        if len(gnn_sub) > 1:
            print(
                f"  Metrics cluster {mc} (n={n_total}) is SPLIT by GNN into "
                f"{len(gnn_sub)} sub-clusters: {gnn_sub}"
            )
            print(
                f"    → GNN reveals finer-grained structures within metrics cluster {mc}"
            )
        elif len(gnn_sub) == 1:
            print(
                f"  Metrics cluster {mc} (n={n_total}) maps cleanly "
                f"→ GNN cluster {gnn_sub[0]}"
            )

    for gc in g_clusters:
        mask = labels_gnn == gc
        n_total = int(mask.sum())
        met_sub = np.unique(labels_metrics[mask]).tolist()
        if len(met_sub) > 1:
            print(
                f"  GNN cluster {gc} (n={n_total}) MERGES metrics clusters: {met_sub}"
            )
            print(
                f"    → These styles share structural graph patterns the metrics do not distinguish"
            )

    print()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _save_or_show(save_path: str | None) -> None:
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()
