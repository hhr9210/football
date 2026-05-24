"""
train_gae.py
------------
Trains unsupervised Graph AutoEncoders (GCN-GAE and GAT-GAE) and produces
a methodologically clean comparison with traditional metrics-based clustering.

WHY THIS SCRIPT EXISTS
-----------------------
The main pipeline (main.py) uses metrics KMeans pseudo-labels to supervise
the GNN (cross-entropy loss).  This creates a circular dependency:
  "GNN learns to separate KMeans classes → its embedding space separates those
   classes → Silhouette in own space is high → but that's just training target".

This script removes the circular dependency entirely:
  - GCN/GAT encoder learns to reconstruct each passing graph's edge structure
    (binary cross-entropy on positive vs. randomly sampled negative edges).
  - NO cluster labels are ever shown to the GNN.
  - After training, graph-level embeddings are obtained by pooling node
    representations → KMeans is applied independently.
  - Results are directly comparable with metrics KMeans on equal footing.

COMPARISON PRODUCED
-------------------
For each K-Means result, the script evaluates in THREE ways:
  1. Own embedding space (how well the method separates in its own space)
  2. Original 6-dim metrics space with GAE labels (fair cross-space check)
  3. Permutation significance test (p-value, original space)

Usage
-----
    # Auto-download dataset and run (CPU, ~10-20 min)
    python train_gae.py

    # Specify path if data already downloaded
    python train_gae.py --data path/to/events.csv

    # Quick test with fewer epochs
    python train_gae.py --epochs 50 --patience 10

Output:  results/experiment_gae/
"""

import argparse
import json
import os
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ── pipeline modules ─────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_loader as dl
import feature_extraction as fe
import graph_builder as gb
import gnn_model as gm
import train_gnn as tg


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _header(text: str) -> None:
    print("\n" + "=" * 62)
    print(f"  {text}")
    print("=" * 62)


def _kmeans(X: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    return KMeans(n_clusters=k, random_state=seed, n_init=20).fit_predict(X)


def _eval_in_space(X: np.ndarray, labels: np.ndarray) -> dict:
    """Silhouette / CHI / DBI evaluated in space X."""
    n_uniq = len(np.unique(labels))
    if n_uniq < 2:
        return {"silhouette": float("nan"), "chi": float("nan"), "dbi": float("nan")}
    ss = min(5000, len(X))
    return {
        "silhouette": round(float(silhouette_score(X, labels, sample_size=ss, random_state=42)), 4),
        "chi":        round(float(calinski_harabasz_score(X, labels)), 2),
        "dbi":        round(float(davies_bouldin_score(X, labels)), 4),
    }


def _stability(X: np.ndarray, k: int, n_seeds: int = 10) -> tuple:
    """Mean ± std Silhouette over n_seeds K-Means runs (own space)."""
    ss = min(5000, len(X))
    scores = [
        float(silhouette_score(X, _kmeans(X, k, seed=s), sample_size=ss, random_state=42))
        for s in range(n_seeds)
    ]
    return round(float(np.mean(scores)), 4), round(float(np.std(scores)), 4)


def _perm_test(
    X_orig: np.ndarray,
    labels: np.ndarray,
    n_perms: int = 200,
    seed: int = 42,
) -> tuple:
    """
    Permutation significance test (always in original 6-dim metrics space).
    Returns (actual_sil, perm_mean, p_value).
    """
    rng = np.random.default_rng(seed)
    ss  = min(5000, len(X_orig))
    actual = float(silhouette_score(X_orig, labels, sample_size=ss, random_state=42))
    perm_scores = []
    for _ in range(n_perms):
        shuffled = rng.permutation(labels)
        try:
            perm_scores.append(
                float(silhouette_score(X_orig, shuffled, sample_size=ss, random_state=42))
            )
        except ValueError:
            continue
    arr   = np.array(perm_scores)
    p_val = float(np.mean(arr >= actual))
    return round(actual, 4), round(float(arr.mean()), 4), round(p_val, 4)


def _pca_scatter(X: np.ndarray, labels: np.ndarray, title: str, save_path: str) -> None:
    reducer = PCA(n_components=2)
    X2      = reducer.fit_transform(X)
    ev      = reducer.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(X2[:, 0], X2[:, 1], c=labels, cmap="tab10",
                    alpha=0.6, s=15, edgecolors="none")
    plt.colorbar(sc, ax=ax)
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}%)")
    ax.set_title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def _save_training_curve(history: dict, name: str, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history["train_loss"], label="Train reconstruction loss", color="#4C72B0")
    ax.plot(history["val_loss"],   label="Val reconstruction loss",   color="#DD8452")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary cross-entropy (reconstruction)")
    ax.set_title(f"{name}-GAE Unsupervised Training Curve")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(args) -> pd.DataFrame:
    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  [Config] device={device}  K={args.k}  "
          f"epochs={args.epochs}  out_dim={args.out_dim}")

    # ── 1. Load data ──────────────────────────────────────────────────────────
    _header("STEP 1 – Loading data")
    data_path = args.data
    if not os.path.isfile(data_path):
        data_path = dl.download_dataset()
    events  = dl.load_events(data_path)
    passes  = dl.filter_passes(events)
    samples = dl.build_team_match_samples(passes)
    samples = gb.build_all_graphs(samples)
    print(f"  Team-match samples: {len(samples):,}")

    # ── 2. Compute 6 metrics ─────────────────────────────────────────────────
    _header("STEP 2 – 6 style metrics")
    feat_df  = fe.build_feature_table(samples)
    X_raw    = feat_df[fe.METRIC_NAMES].values.astype(float)
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    np.save(os.path.join(args.out_dir, "X_metrics_scaled.npy"), X_scaled)
    feat_df[fe.METRIC_NAMES].to_csv(
        os.path.join(args.out_dir, "features_raw.csv"), index=False
    )
    print(f"  Feature matrix: {X_scaled.shape}")

    # ── 3. Metrics KMeans (reference baseline) ───────────────────────────────
    _header(f"STEP 3 – Metrics K-Means (K={args.k})  [reference baseline]")
    labels_metrics  = _kmeans(X_scaled, args.k, seed=args.seed)
    m_metrics       = _eval_in_space(X_scaled, labels_metrics)
    if args.n_perms > 0:
        stab_m, std_m   = _stability(X_scaled, args.k)
        act_m, pm_m, pv_m = _perm_test(X_scaled, labels_metrics, n_perms=args.n_perms)
    else:
        stab_m, std_m, act_m, pm_m, pv_m = 0.0, 0.0, 0.0, 0.0, 1.0
    print(f"  Sil={m_metrics['silhouette']}  CHI={m_metrics['chi']}  DBI={m_metrics['dbi']}")
    print(f"  Stability: {stab_m} ± {std_m}  |  p-value: {pv_m}")
    _pca_scatter(X_scaled, labels_metrics, f"Metrics K-Means (K={args.k})",
                 os.path.join(args.out_dir, "pca_metrics.png"))

    # ── 4. Build PyG dataset (NO labels) ─────────────────────────────────────
    _header("STEP 4 – Building PyG graphs (label-free)")
    # Shared cache (independent of --out-dir so any run reuses it)
    _cache_path = "results/dataset_cache.pt"
    os.makedirs("results", exist_ok=True)
    if os.path.exists(_cache_path):
        print(f"  Loading cached dataset from {_cache_path}")
        dataset = torch.load(_cache_path, weights_only=False)
    else:
        dataset = [gb.build_pyg_data(s["passes"], label=-1) for s in samples]
        torch.save(dataset, _cache_path)
        print(f"  Saved dataset cache to {_cache_path}")
    print(f"  PyG graphs: {len(dataset)}")

    # ── 5. Train GAE for each model type ─────────────────────────────────────
    gae_cfg = {
        "epochs":       args.epochs,
        "lr":           args.lr,
        "weight_decay": 1e-4,
        "batch_size":   args.batch_size,
        "patience":     args.patience,
        "device":       device,
        "seed":         args.seed,
    }

    gae_store = {}   # name → {"labels": ..., "emb_scaled": ...}

    for model_type in args.models:
        name = model_type.upper()
        _header(f"STEP 5 – Training {name}-GAE  (unsupervised, no labels)")

        encoder = gm.build_unsupervised_encoder(
            model_type,
            hidden_dim=args.hidden,
            out_dim=args.out_dim,
            heads=args.heads,
            dropout=args.dropout,
        )
        gae, history = tg.train_gae(encoder, dataset, cfg=gae_cfg)

        # Save weights & training curve
        torch.save(
            gae.state_dict(),
            os.path.join(args.out_dir, f"{model_type}_gae.pt"),
        )
        _save_training_curve(
            history, name,
            save_path=os.path.join(args.out_dir, f"history_{model_type}_gae.png"),
        )

        # Extract graph-level embeddings
        emb_raw    = tg.extract_gae_graph_embeddings(
            gae, dataset, device=device, batch_size=args.batch_size
        )
        emb_scaled = StandardScaler().fit_transform(emb_raw)
        np.save(os.path.join(args.out_dir, f"embeddings_{model_type}_gae.npy"), emb_raw)
        print(f"  {name}-GAE embeddings: {emb_raw.shape}")

        # PCA explained variance
        pca_check    = PCA(n_components=min(5, emb_raw.shape[1]))
        pca_check.fit(emb_scaled)
        cum_var      = np.cumsum(pca_check.explained_variance_ratio_)
        print(f"  PCA explained variance (top-5): "
              f"{[round(float(v)*100, 1) for v in pca_check.explained_variance_ratio_]}%")
        print(f"  PC1 alone explains: {pca_check.explained_variance_ratio_[0]*100:.1f}%  "
              f"(< 80% is healthy multi-dimensional structure)")

        # Cluster own space
        labels_own   = _kmeans(emb_scaled, args.k, seed=args.seed)
        m_own_space  = _eval_in_space(emb_scaled, labels_own)
        if args.n_perms > 0:
            stab_e, std_e = _stability(emb_scaled, args.k)
        else:
            stab_e, std_e = 0.0, 0.0
        print(f"  {name}-GAE own space | Sil={m_own_space['silhouette']}  "
              f"CHI={m_own_space['chi']}  DBI={m_own_space['dbi']}")
        print(f"  Stability (own space): {stab_e} ± {std_e}")

        gae_store[name] = {
            "labels":     labels_own,
            "emb_scaled": emb_scaled,
        }

        # PCA own clusters
        _pca_scatter(
            emb_scaled, labels_own,
            title=f"{name}-GAE Embeddings K-Means (K={args.k})",
            save_path=os.path.join(args.out_dir, f"pca_{model_type}_gae_own.png"),
        )
        # PCA GAE space coloured by metrics labels (disagreement view)
        _pca_scatter(
            emb_scaled, labels_metrics,
            title=f"{name}-GAE space coloured by Metrics labels",
            save_path=os.path.join(args.out_dir, f"pca_{model_type}_gae_by_metrics.png"),
        )

    # ── 6. Cross-space + full comparison table ────────────────────────────────
    _header("STEP 6 – Full comparison (cross-space, stability, significance)")
    print(f"\n  {'Method':<28} {'Sil(own)':>9} {'Sil(6d)':>9} "
          f"{'CHI(6d)':>9} {'DBI(6d)':>9} {'Stab ±':>12} "
          f"{'p-val':>7} {'ARI':>7} {'NMI':>7}")
    print("  " + "-" * 100)

    rows = []

    # Baseline
    rows.append({
        "Method":               "Metrics K-Means",
        "Sil (own space)":      m_metrics["silhouette"],
        "Sil (6-dim space)":    m_metrics["silhouette"],
        "CHI (6-dim space)":    m_metrics["chi"],
        "DBI (6-dim space)":    m_metrics["dbi"],
        "Stability Mean":       stab_m,
        "Stability Std":        std_m,
        "p-value":              pv_m,
        "Significant (p<.05)":  pv_m < 0.05,
        "ARI vs Metrics":       1.0,
        "NMI vs Metrics":       1.0,
        "Disagree %":           0.0,
    })
    print(f"  {'Metrics K-Means':<28} "
          f"{m_metrics['silhouette']:>9.4f} {m_metrics['silhouette']:>9.4f} "
          f"{m_metrics['chi']:>9.1f} {m_metrics['dbi']:>9.4f} "
          f"{stab_m:>7.4f}±{std_m:<4.4f} {pv_m:>7.4f} {'—':>7} {'—':>7}")

    for name, res in gae_store.items():
        labels_gae = res["labels"]
        emb_scaled = res["emb_scaled"]

        m_own   = _eval_in_space(emb_scaled, labels_gae)
        m_orig  = _eval_in_space(X_scaled,   labels_gae)
        if args.n_perms > 0:
            stab_e, std_e = _stability(emb_scaled, args.k)
            act_e, pm_e, pv_e = _perm_test(X_scaled, labels_gae, n_perms=args.n_perms)
        else:
            stab_e, std_e, act_e, pm_e, pv_e = 0.0, 0.0, 0.0, 0.0, 1.0

        ari      = round(float(adjusted_rand_score(labels_metrics, labels_gae)), 4)
        nmi      = round(float(normalized_mutual_info_score(
            labels_metrics, labels_gae, average_method="arithmetic")), 4)
        disagree = round(float(np.mean(labels_metrics != labels_gae)) * 100, 1)

        rows.append({
            "Method":               f"{name}-GAE K-Means",
            "Sil (own space)":      m_own["silhouette"],
            "Sil (6-dim space)":    m_orig["silhouette"],
            "CHI (6-dim space)":    m_orig["chi"],
            "DBI (6-dim space)":    m_orig["dbi"],
            "Stability Mean":       stab_e,
            "Stability Std":        std_e,
            "p-value":              pv_e,
            "Significant (p<.05)":  pv_e < 0.05,
            "ARI vs Metrics":       ari,
            "NMI vs Metrics":       nmi,
            "Disagree %":           disagree,
        })
        print(f"  {name+'-GAE K-Means':<28} "
              f"{m_own['silhouette']:>9.4f} {m_orig['silhouette']:>9.4f} "
              f"{m_orig['chi']:>9.1f} {m_orig['dbi']:>9.4f} "
              f"{stab_e:>7.4f}±{std_e:<4.4f} {pv_e:>7.4f} {ari:>7.4f} {nmi:>7.4f}")
        print(f"    Disagreement with Metrics: {disagree}%")

    # ── 7. Save results ───────────────────────────────────────────────────────
    _header("STEP 7 – Saving results")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "gae_comparison_table.csv"), index=False)

    # Cross-space bar chart
    methods  = [r["Method"] for r in rows]
    sil_own  = [r["Sil (own space)"]   for r in rows]
    sil_orig = [r["Sil (6-dim space)"] for r in rows]
    x = np.arange(len(methods))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - w/2, sil_own,  w, label="Sil (own space)",   color="#4C72B0")
    b2 = ax.bar(x + w/2, sil_orig, w, label="Sil (6-dim space, fair)", color="#DD8452")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                f"{h:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha="right")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Unsupervised GAE vs Metrics — Cross-Space Silhouette\n"
                 "(Blue = each method's own space; Orange = fair 6-dim comparison)")
    ax.legend()
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "gae_cross_space_comparison.png"), dpi=150)
    plt.close()

    # Save config
    cfg_out = vars(args).copy()
    cfg_out.update({"timestamp": datetime.now().isoformat(timespec="seconds"),
                    "device_resolved": device})
    with open(os.path.join(args.out_dir, "experiment_config.json"), "w") as f:
        json.dump(cfg_out, f, indent=2)

    print(f"\n  Saved to: {os.path.abspath(args.out_dir)}/")
    print(f"    gae_comparison_table.csv")
    print(f"    gae_cross_space_comparison.png")
    print(f"    embeddings_*_gae.npy  (for further analysis)")
    print(f"    history_*_gae.png     (training curves)")
    print(f"    pca_*.png             (cluster visualizations)")

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Unsupervised GAE for football tactical style clustering",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data",       default=".",   help="Path to events.csv or directory.")
    parser.add_argument("--k",          type=int,   default=4)
    parser.add_argument("--hidden",     type=int,   default=64)
    parser.add_argument("--out-dim",    type=int,   default=32,
                        help="Node embedding dimension (output of encoder).")
    parser.add_argument("--heads",      type=int,   default=4)
    parser.add_argument("--dropout",    type=float, default=0.3)
    parser.add_argument("--epochs",     type=int,   default=200)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int,   default=64)
    parser.add_argument("--patience",   type=int,   default=20)
    parser.add_argument("--n-perms",    type=int,   default=200,
                        help="Permutations for significance test.")
    parser.add_argument("--models",     nargs="+",  default=["gcn", "gat"],
                        choices=["gcn", "gat"])
    parser.add_argument("--device",     default=None)
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--out-dir",    default="results/experiment_gae")
    return parser.parse_args()


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    run(parse_args())
