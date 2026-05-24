"""
clustering.py
-------------
Performs K-means clustering on the 6 style metrics (or GNN embeddings) and
assigns pseudo-labels to every team-match sample.

Why K-means for pseudo-labels?
-------------------------------
Football tactical styles are not pre-labelled in any public dataset.
K-means provides an unsupervised way to discover data-driven groupings
among team-match samples using their structural passing metrics.  The
resulting cluster indices serve as **pseudo-labels** for the supervised
GNN and ML classifiers trained downstream.

K = 4 is a reasonable starting point (possession, counter-attack,
pressing / gegenpressing, direct/long-ball) but is easily configurable.

Two clustering strategies are supported:

  Fixed-K  – use the same K for metrics and GNN (fair side-by-side comparison)
  Dynamic-K – find the best K independently for each view via silhouette score
              (discovers the natural number of tactical structures per method)

Public API
----------
  fit_kmeans(feature_df, k, random_state) → (KMeans, labels, scaler, X_scaled)
  assign_labels(feature_df, labels)       → pd.DataFrame  (adds 'label' col)
  evaluate_clustering(X_scaled, labels)   → dict of quality metrics
  visualise_clusters(X_scaled, labels, method, save_path)

  # NEW
  find_optimal_k(X, k_range, random_state) → (best_k, scores_per_k)
  cluster_embeddings(embeddings, k, random_state) → (labels, silhouette)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from feature_extraction import METRIC_NAMES


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fit_kmeans(
    feature_df: pd.DataFrame,
    k: int = 4,
    random_state: int = 42,
):
    """
    Standardise the 6 metrics and fit a K-means model.

    Parameters
    ----------
    feature_df : pd.DataFrame
        Feature table produced by feature_extraction.build_feature_table().
    k : int
        Number of clusters (tactical style categories).
    random_state : int
        Reproducibility seed.

    Returns
    -------
    kmeans  : fitted sklearn.cluster.KMeans
    labels  : np.ndarray of int, shape (n_samples,)
    scaler  : fitted sklearn.preprocessing.StandardScaler
    X_scaled: np.ndarray, shape (n_samples, 6)  – standardised features
    """
    X = feature_df[METRIC_NAMES].values.astype(float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=20)
    labels = kmeans.fit_predict(X_scaled)

    return kmeans, labels, scaler, X_scaled


def assign_labels(feature_df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """
    Attach cluster labels to the feature table.

    Parameters
    ----------
    feature_df : pd.DataFrame
    labels     : np.ndarray (output of fit_kmeans)

    Returns
    -------
    pd.DataFrame with an additional 'label' column.
    """
    df = feature_df.copy()
    df["label"] = labels.astype(int)
    return df


def evaluate_clustering(X_scaled: np.ndarray, labels: np.ndarray) -> dict:
    """
    Compute quality metrics for the clustering result.

    Returns
    -------
    dict with keys:
        silhouette_score       : float  (higher is better, range [-1, 1])
        calinski_harabasz      : float  (higher is better; ratio of between/within dispersion)
        davies_bouldin         : float  (lower is better; avg cluster similarity)
        n_clusters             : int
        cluster_sizes          : dict {cluster_id: count}
    """
    unique, counts = np.unique(labels, return_counts=True)
    n_unique = len(unique)
    sil = float(silhouette_score(X_scaled, labels, sample_size=min(5000, len(labels)), random_state=42)) if n_unique >= 2 else float("nan")
    chi = float(calinski_harabasz_score(X_scaled, labels)) if n_unique >= 2 else float("nan")
    dbi = float(davies_bouldin_score(X_scaled, labels)) if n_unique >= 2 else float("nan")
    return {
        "silhouette_score":  round(sil, 4),
        "calinski_harabasz": round(chi, 2),
        "davies_bouldin":    round(dbi, 4),
        "n_clusters":        int(n_unique),
        "cluster_sizes":     dict(zip(unique.tolist(), counts.tolist())),
    }


def visualise_clusters(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    method: str = "pca",
    save_path: str | None = None,
) -> None:
    """
    2-D scatter plot of clusters via PCA or t-SNE.

    Parameters
    ----------
    X_scaled  : standardised feature matrix
    labels    : cluster assignment array
    method    : 'pca' or 'tsne'
    save_path : if provided, save the figure to this path instead of showing it
    """
    method = method.lower()
    if method == "tsne":
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X_scaled) - 1))
        reduced = reducer.fit_transform(X_scaled)
        title = "t-SNE visualisation of tactical style clusters"
    else:
        reducer = PCA(n_components=2)
        reduced = reducer.fit_transform(X_scaled)
        title = "PCA visualisation of tactical style clusters"

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        reduced[:, 0], reduced[:, 1],
        c=labels, cmap="tab10", alpha=0.7, s=40, edgecolors="none",
    )
    plt.colorbar(scatter, ax=ax, label="Cluster / Style")
    ax.set_title(title)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


# ---------------------------------------------------------------------------
# NEW: Dynamic-K selection
# ---------------------------------------------------------------------------

def find_optimal_k(
    X: np.ndarray,
    k_range: tuple = (2, 8),
    random_state: int = 42,
) -> tuple:
    """
    Sweep K from k_range[0] to k_range[1] (inclusive) and return the K with
    the highest silhouette score.

    Used for the *dynamic-K* experiment mode, where metrics clustering and
    GNN-embedding clustering are allowed to pick their own best K
    independently.  This reveals whether the two views of the data naturally
    organise themselves into the same number of tactical styles.

    Parameters
    ----------
    X           : np.ndarray, shape (n_samples, n_features)
                  Already standardised feature / embedding matrix.
    k_range     : (k_min, k_max) inclusive search range.
    random_state: reproducibility seed.

    Returns
    -------
    best_k  : int
    scores  : dict  {k: silhouette_score}  for every K tried
    """
    k_min, k_max = k_range
    scores = {}
    for k in range(k_min, k_max + 1):
        if k >= len(X):
            break
        km = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        lbl = km.fit_predict(X)
        scores[k] = float(silhouette_score(X, lbl, sample_size=min(5000, len(lbl)), random_state=42))

    best_k = max(scores, key=scores.__getitem__)
    return best_k, scores


def cluster_embeddings(
    embeddings: np.ndarray,
    k: int,
    random_state: int = 42,
) -> tuple:
    """
    Run K-means directly on GNN graph embeddings (no extra standardisation
    because embeddings are already compact learned representations).

    Parameters
    ----------
    embeddings  : np.ndarray, shape (n_graphs, embedding_dim)
    k           : number of clusters
    random_state: seed

    Returns
    -------
    labels      : np.ndarray of int, shape (n_graphs,)
    sil_score   : float   silhouette score for this clustering
    """
    # Light standardisation keeps different embedding dimensions on equal footing
    scaler = StandardScaler()
    emb_scaled = scaler.fit_transform(embeddings)

    km = KMeans(n_clusters=k, random_state=random_state, n_init=20)
    labels = km.fit_predict(emb_scaled)
    sil = float(silhouette_score(emb_scaled, labels, sample_size=min(5000, len(labels)), random_state=42)) if k > 1 else 0.0
    return labels, sil


# ---------------------------------------------------------------------------
# NEW: Multi-seed stability test
# ---------------------------------------------------------------------------

def stability_test(
    X: np.ndarray,
    k: int,
    n_seeds: int = 10,
) -> dict:
    """
    Run K-Means with ``n_seeds`` different random seeds and report the
    distribution of Silhouette Scores.  A small standard deviation indicates
    that the cluster structure is robust and not an artefact of random
    initialisation.

    Parameters
    ----------
    X       : standardised feature / embedding matrix
    k       : number of clusters
    n_seeds : how many independent K-Means runs to perform

    Returns
    -------
    dict with keys:
        mean_silhouette : float
        std_silhouette  : float
        all_scores      : list[float]   (one per seed)
    """
    scores = []
    for seed in range(n_seeds):
        km  = KMeans(n_clusters=k, random_state=seed, n_init=20)
        lbl = km.fit_predict(X)
        sil = float(
            silhouette_score(X, lbl, sample_size=min(5000, len(X)), random_state=42)
        )
        scores.append(sil)
    return {
        "mean_silhouette": round(float(np.mean(scores)), 4),
        "std_silhouette":  round(float(np.std(scores)),  4),
        "all_scores":      [round(s, 4) for s in scores],
    }


# ---------------------------------------------------------------------------
# NEW: Permutation significance test
# ---------------------------------------------------------------------------

def permutation_significance_test(
    X: np.ndarray,
    labels: np.ndarray,
    n_perms: int = 200,
    random_state: int = 42,
) -> dict:
    """
    Test whether the observed Silhouette Score is significantly better than
    what would be expected from a random label assignment.

    Procedure
    ---------
    1. Compute the actual Silhouette Score for the given labels.
    2. Repeat ``n_perms`` times: randomly permute labels and recompute Silhouette.
    3. p-value = fraction of permutations achieving >= actual score.

    A p-value < 0.05 indicates that the clustering captures genuine structure
    (not just noise).

    Parameters
    ----------
    X            : feature matrix (same space used to compute actual Silhouette)
    labels       : cluster assignment array
    n_perms      : number of permutations (200 gives stable p-value estimates)
    random_state : seed for reproducibility

    Returns
    -------
    dict with keys:
        actual_silhouette : float
        perm_mean         : float  (mean Silhouette over permutations)
        perm_std          : float
        p_value           : float  (fraction of perms >= actual; lower is better)
        significant       : bool   (p_value < 0.05)
    """
    rng = np.random.default_rng(random_state)
    actual = float(
        silhouette_score(X, labels, sample_size=min(5000, len(X)), random_state=42)
    )
    perm_scores = []
    for _ in range(n_perms):
        shuffled = rng.permutation(labels)
        try:
            sil = float(
                silhouette_score(X, shuffled, sample_size=min(5000, len(X)), random_state=42)
            )
        except ValueError:
            continue
        perm_scores.append(sil)

    perm_arr = np.array(perm_scores)
    p_val    = float(np.mean(perm_arr >= actual))
    return {
        "actual_silhouette": round(actual, 4),
        "perm_mean":         round(float(perm_arr.mean()), 4),
        "perm_std":          round(float(perm_arr.std()),  4),
        "p_value":           round(p_val, 4),
        "significant":       p_val < 0.05,
    }
