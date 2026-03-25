"""
main.py
-------
Orchestrates the full football team style classification pipeline.

Research question
-----------------
"Can graph neural networks capture tactical structures in football passing
networks beyond handcrafted network metrics?"

Pipeline overview
-----------------
1.  Load & preprocess Kaggle football event data       (data_loader)
2.  Build per-team-match passing networks              (graph_builder)
3.  Compute 6 style metrics per sample                 (feature_extraction)
4.  Clustering experiment (fixed-K and/or dynamic-K)  (clustering)
5.  Train & evaluate traditional ML baselines          (baselines)
6.  Train GCN and GAT models                           (gnn_model, train_gnn)
7.  Extract GNN embeddings                             (train_gnn)
8.  Cluster GNN embeddings and compare with metrics    (clustering, evaluation)
9.  Unified evaluation, plots, and thesis outputs      (evaluation)

Experiment modes  (--mode)
--------------------------
  fixed    – Use the same K for both metrics and GNN clustering.
             Enables a fair, apples-to-apples comparison.
  dynamic  – Find the best K separately for each method via silhouette score.
             Reveals whether metrics and GNN naturally organise data into
             the same number of tactical style groups.
  both     – Run both experiments back-to-back (default).

Usage
-----
    python main.py [options]

Key options
-----------
    --data       Path to events.csv (auto-downloaded if absent)
    --mode       fixed | dynamic | both   (default: both)
    --k          Fixed K for comparison mode (default: 4)
    --k-range    K search range for dynamic mode, e.g. 2 8 (default: 2 8)
    --no-gnn     Skip GNN training (ML baselines + metrics clustering only)
    --out-dir    Output directory (default: outputs)
"""

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch_geometric.loader import DataLoader

# ── Pipeline modules ──────────────────────────────────────────────────────────
import data_loader as dl
import graph_builder as gb
import feature_extraction as fe
import clustering as cl
import baselines as bl
import gnn_model as gm
import train_gnn as tg
import evaluation as ev


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Football Team Style Classification – Thesis Experiment Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data", default=".",
        help="Path to events.csv or directory. Auto-downloaded via kagglehub if absent.",
    )
    parser.add_argument(
        "--mode", default="both", choices=["fixed", "dynamic", "both"],
        help="Clustering experiment mode.",
    )
    parser.add_argument("--k",          type=int,   default=4,
                        help="Number of clusters for fixed-K mode.")
    parser.add_argument("--k-range",    type=int,   nargs=2, default=[2, 8],
                        metavar=("K_MIN", "K_MAX"),
                        help="K search range for dynamic-K mode.")
    parser.add_argument("--hidden",     type=int,   default=64)
    parser.add_argument("--epochs",     type=int,   default=200)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--dropout",    type=float, default=0.3)
    parser.add_argument("--heads",      type=int,   default=4)
    parser.add_argument("--batch-size", type=int,   default=32)
    parser.add_argument("--out-dir",    default="outputs")
    parser.add_argument("--device",     default=None,
                        help="'cpu' or 'cuda'. Auto-detected if omitted.")
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--no-gnn",     action="store_true",
                        help="Skip GNN training (ML baselines + metrics only).")
    parser.add_argument("--models",     nargs="+", default=["gcn", "gat"],
                        choices=["gcn", "gat"],
                        help="Which GNN models to train (default: gcn gat).")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def auto_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def save_config(args, save_dir: str) -> None:
    """Persist experiment configuration as JSON for reproducibility."""
    cfg = vars(args).copy()
    cfg["timestamp"] = datetime.now().isoformat(timespec="seconds")
    cfg["device_resolved"] = args.device or auto_device()
    path = os.path.join(save_dir, "experiment_config.json")
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"  Experiment config saved → {path}")


def _header(text: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Sub-pipeline: train one GNN model
# ---------------------------------------------------------------------------

def _train_one_gnn(model_type, train_list, val_list, test_list, args, device):
    """Train a single GNN (gcn or gat) and return results tuple."""
    model = gm.build_model(
        model_type,
        num_classes=args.k,
        hidden_dim=args.hidden,
        dropout=args.dropout,
        heads=args.heads,
    )
    gnn_cfg = {
        "epochs":     args.epochs,
        "lr":         args.lr,
        "batch_size": args.batch_size,
        "dropout":    args.dropout,
        "device":     device,
    }
    model, history = tg.train_gnn(model, train_list, val_list, cfg=gnn_cfg)
    test_loader = DataLoader(test_list, batch_size=args.batch_size, shuffle=False)
    dev = torch.device(device)
    _, acc, y_true, y_pred = tg.evaluate_gnn(model, test_loader, dev)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return model, history, acc, macro_f1, y_true, y_pred


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args):
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device or auto_device()

    print(f"\n[Config] device={device} | mode={args.mode} | k={args.k} "
          f"| k-range={args.k_range} | seed={args.seed}")
    print(f"[Config] output dir: {os.path.abspath(args.out_dir)}\n")
    save_config(args, args.out_dir)

    # ── STEP 1: Data loading ─────────────────────────────────────────────────
    _header("STEP 1 – Loading and preprocessing event data")
    data_path = args.data
    if not os.path.isfile(data_path):
        data_path = dl.download_dataset()

    events = dl.load_events(data_path)
    print(f"  Raw events: {len(events):,} rows × {events.shape[1]} columns")
    passes = dl.filter_passes(events)
    print(f"  Pass events: {len(passes):,}")
    samples = dl.build_team_match_samples(passes)
    print(f"  Team-match samples: {len(samples):,}")
    if len(samples) == 0:
        sys.exit("ERROR: No valid team-match samples found. Check your CSV.")

    # ── STEP 2: Passing networks ─────────────────────────────────────────────
    _header("STEP 2 – Constructing passing networks")
    samples = gb.build_all_graphs(samples)
    print(f"  Avg nodes: {np.mean([s['graph'].number_of_nodes() for s in samples]):.1f}")
    print(f"  Avg edges: {np.mean([s['graph'].number_of_edges() for s in samples]):.1f}")

    # ── STEP 3: Feature extraction ───────────────────────────────────────────
    _header("STEP 3 – Computing 6 style metrics")
    feature_df = fe.build_feature_table(samples)
    print(f"  Feature table: {feature_df.shape}")
    print(feature_df[fe.METRIC_NAMES].describe().round(4))
    X_metrics_raw = feature_df[fe.METRIC_NAMES].values.astype(float)
    X_metrics_scaled = StandardScaler().fit_transform(X_metrics_raw)

    # ── STEP 4: Clustering experiments ───────────────────────────────────────
    _header("STEP 4 – Clustering experiments")

    cluster_info_records = []
    all_results          = {}
    gnn_histories        = {}
    labels_metrics_fixed   = None
    labels_metrics_dynamic = None
    best_k_metrics         = args.k
    primary_labels         = None

    run_fixed   = args.mode in ("fixed",   "both")
    run_dynamic = args.mode in ("dynamic", "both")

    # 4A: Fixed-K
    if run_fixed:
        print(f"\n[Fixed-K  k={args.k}] Metrics clustering …")
        _, labels_metrics_fixed, _, _ = cl.fit_kmeans(
            feature_df, k=args.k, random_state=args.seed
        )
        sil_m = cl.evaluate_clustering(X_metrics_scaled, labels_metrics_fixed)["silhouette_score"]
        print(f"  Metrics silhouette (k={args.k}): {sil_m:.4f}")
        cluster_info_records.append({
            "experiment": "fixed", "method": "Metrics",
            "k": args.k, "silhouette": round(sil_m, 4),
        })
        cl.visualise_clusters(
            X_metrics_scaled, labels_metrics_fixed, method="pca",
            save_path=os.path.join(args.out_dir, "fixed_metrics_pca.png"),
        )
        primary_labels = labels_metrics_fixed

    # 4B: Dynamic-K
    if run_dynamic:
        k_range = tuple(args.k_range)
        print(f"\n[Dynamic-K  range={k_range}] Sweeping metrics …")
        best_k_metrics, scores_metrics = cl.find_optimal_k(
            X_metrics_scaled, k_range=k_range, random_state=args.seed
        )
        print(f"  Best K (metrics): {best_k_metrics}  "
              f"| scores: { {k: round(v,4) for k,v in scores_metrics.items()} }")
        _, labels_metrics_dynamic, _, _ = cl.fit_kmeans(
            feature_df, k=best_k_metrics, random_state=args.seed
        )
        sil_dyn = scores_metrics[best_k_metrics]
        cluster_info_records.append({
            "experiment": "dynamic", "method": "Metrics",
            "k": best_k_metrics, "silhouette": round(sil_dyn, 4),
        })
        cl.visualise_clusters(
            X_metrics_scaled, labels_metrics_dynamic, method="pca",
            save_path=os.path.join(args.out_dir, "dynamic_metrics_pca.png"),
        )
        if primary_labels is None:
            primary_labels = labels_metrics_dynamic

    # Attach primary labels to samples
    for i, sample in enumerate(samples):
        sample["label"] = int(primary_labels[i])
    feature_df = cl.assign_labels(feature_df, primary_labels)

    # ── STEP 5: Traditional ML baselines ─────────────────────────────────────
    _header("STEP 5 – Traditional ML baselines")
    X, y = X_metrics_raw, primary_labels
    X_tv, X_test_ml, y_tv, y_test_ml = train_test_split(
        X, y, test_size=0.15, random_state=args.seed, stratify=y
    )
    X_train_ml, _, y_train_ml, _ = train_test_split(
        X_tv, y_tv, test_size=0.15 / 0.85, random_state=args.seed, stratify=y_tv
    )
    trained_models = bl.train_baselines(X_train_ml, y_train_ml)
    ml_results = bl.evaluate_baselines(trained_models, X_test_ml, y_test_ml)
    for name, res in ml_results.items():
        all_results[name] = {
            "accuracy":   res["accuracy"],
            "macro_f1":   res["macro_f1"],
            "y_true":     y_test_ml,
            "y_pred":     res["y_pred"],
            "input_type": "metrics",
        }
        print(f"  {name:30s} acc={res['accuracy']:.4f}  macro-F1={res['macro_f1']:.4f}")
        print(res["classification_report"])

    # ── STEPS 6-8: GNN pipeline ──────────────────────────────────────────────
    if not args.no_gnn:
        _header("STEP 6 – GNN training (GCN + GAT)")
        dataset = tg.prepare_pyg_dataset(samples)
        full_train_list, val_list, test_list = tg.split_dataset(
            dataset, val_ratio=0.15, test_ratio=0.15, seed=args.seed
        )
        trained_gnn_models = {}

        for model_type in args.models:
            model_name = model_type.upper()
            print(f"\n  Training {model_name} …")
            model, history, acc, macro_f1, y_true_gnn, y_pred_gnn = _train_one_gnn(
                model_type, full_train_list, val_list, test_list, args, device
            )
            gnn_histories[model_name] = history
            trained_gnn_models[model_name] = model
            all_results[model_name] = {
                "accuracy":   acc,
                "macro_f1":   macro_f1,
                "y_true":     y_true_gnn,
                "y_pred":     y_pred_gnn,
                "input_type": "graph",
            }
            print(f"  {model_name:30s} acc={acc:.4f}  macro-F1={macro_f1:.4f}")
            weights_path = os.path.join(args.out_dir, f"{model_type}_best.pt")
            torch.save(model.state_dict(), weights_path)
            print(f"  Weights saved → {weights_path}")

        # STEP 7: Extract embeddings
        _header("STEP 7 – Extracting GNN graph embeddings")
        gnn_embeddings = {}
        for model_name, model in trained_gnn_models.items():
            print(f"  Extracting {model_name} embeddings …")
            embs = tg.extract_graph_embeddings(
                model, dataset, device=device, batch_size=args.batch_size
            )
            gnn_embeddings[model_name] = embs
            print(f"  Shape: {embs.shape}")
            np.save(os.path.join(args.out_dir, f"embeddings_{model_name.lower()}.npy"), embs)

        # STEP 8: Cluster embeddings + compare
        _header("STEP 8 – Clustering GNN embeddings & comparison")
        k_range = tuple(args.k_range)

        for model_name, embs in gnn_embeddings.items():
            print(f"\n  [{model_name}]")

            labels_gnn_fixed = None
            labels_gnn_dyn   = None

            if run_fixed:
                labels_gnn_fixed, sil_gf = cl.cluster_embeddings(
                    embs, k=args.k, random_state=args.seed
                )
                print(f"    Fixed-K silhouette: {sil_gf:.4f}")
                cmp = ev.compute_clustering_comparison(
                    labels_metrics_fixed, labels_gnn_fixed,
                    name_a="Metrics", name_b=f"{model_name} emb",
                )
                cluster_info_records.append({
                    "experiment": "fixed", "method": f"{model_name} Embeddings",
                    "k": args.k, "silhouette": round(sil_gf, 4),
                    "ari": cmp["ari"], "nmi": cmp["nmi"],
                })
                print(f"    ARI={cmp['ari']:.4f}  NMI={cmp['nmi']:.4f}")
                ev.plot_cluster_mapping_matrix(
                    labels_metrics_fixed, labels_gnn_fixed,
                    name_a="Metrics", name_b=model_name,
                    save_path=os.path.join(args.out_dir,
                                           f"cluster_mapping_{model_name.lower()}_fixed.png"),
                )
                ev.print_subcluster_insights(labels_metrics_fixed, labels_gnn_fixed)
                ev.plot_embedding(
                    embs, labels_gnn_fixed, method="pca",
                    title=f"{model_name} embeddings – GNN labels (fixed K={args.k})",
                    save_path=os.path.join(args.out_dir,
                                           f"emb_{model_name.lower()}_gnn_fixed.png"),
                )
                ev.plot_embedding(
                    embs, labels_metrics_fixed, method="pca",
                    title=f"{model_name} embeddings – Metrics labels (fixed K={args.k})",
                    save_path=os.path.join(args.out_dir,
                                           f"emb_{model_name.lower()}_metrics_fixed.png"),
                )

            if run_dynamic:
                best_k_gnn, scores_gnn = cl.find_optimal_k(
                    embs, k_range=k_range, random_state=args.seed
                )
                labels_gnn_dyn, sil_gd = cl.cluster_embeddings(
                    embs, k=best_k_gnn, random_state=args.seed
                )
                print(f"    Dynamic best K: {best_k_gnn} | silhouette={sil_gd:.4f}")
                print(f"    Scores: { {k: round(v,4) for k,v in scores_gnn.items()} }")
                cmp_d = ev.compute_clustering_comparison(
                    labels_metrics_dynamic, labels_gnn_dyn,
                    name_a="Metrics (dyn)", name_b=f"{model_name} emb (dyn)",
                )
                cluster_info_records.append({
                    "experiment": "dynamic", "method": f"{model_name} Embeddings",
                    "k": best_k_gnn, "silhouette": round(sil_gd, 4),
                    "ari": cmp_d["ari"], "nmi": cmp_d["nmi"],
                })
                print(f"    ARI={cmp_d['ari']:.4f}  NMI={cmp_d['nmi']:.4f}")
                ev.plot_cluster_mapping_matrix(
                    labels_metrics_dynamic, labels_gnn_dyn,
                    name_a=f"Metrics (K={best_k_metrics})",
                    name_b=f"{model_name} (K={best_k_gnn})",
                    save_path=os.path.join(args.out_dir,
                                           f"cluster_mapping_{model_name.lower()}_dynamic.png"),
                )
                ev.print_subcluster_insights(labels_metrics_dynamic, labels_gnn_dyn)

            # Cluster profile in metric space
            lbl_active = labels_gnn_fixed if run_fixed else labels_gnn_dyn
            profile = ev.compute_cluster_feature_profile(
                feature_df, lbl_active, fe.METRIC_NAMES
            )
            print(f"\n  Cluster profile ({model_name}):\n{profile}\n")
            ev.plot_cluster_profiles(
                profile,
                title=f"{model_name} – Avg metric profile per GNN cluster",
                save_path=os.path.join(args.out_dir,
                                       f"cluster_profile_{model_name.lower()}.png"),
            )

    # ── STEP 9: Evaluation & thesis outputs ──────────────────────────────────
    _header("STEP 9 – Unified evaluation and thesis outputs")
    class_names = [f"Style {i}" for i in range(args.k)]
    ev.save_all(all_results, gnn_histories,
                save_dir=args.out_dir, class_names=class_names)
    ev.save_clustering_results(cluster_info_records, save_dir=args.out_dir)

    print(f"\nAll outputs saved to: {os.path.abspath(args.out_dir)}/")
    print("Pipeline complete.\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)

