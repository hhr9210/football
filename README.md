# Football Tactical Style Classification via Graph Neural Networks

Unsupervised analysis of football team passing networks using GAT-based Graph Autoencoder (GAT-GAE).  
The system clusters 16,195 team-match samples into tactical style groups and compares GNN embeddings against traditional handcrafted metrics.

---

## Environment Setup

```bash
conda activate soccer
```

Dependencies are listed in `requirements.txt`. Install with:

```bash
pip install -r requirements.txt
```

> **Note:** PyTorch Geometric requires matching CUDA/CPU versions.  
> See [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) if needed.

---

## Dataset

Automatically downloaded via `kagglehub` on first run:

```
secareanualin/football-events
Cached at: C:\Users\Lenovo\.cache\kagglehub\datasets\secareanualin\football-events\versions\1\
```

Requires a valid `kaggle.json` API token placed at `~/.kaggle/kaggle.json`.

---

## Project Structure

```
gnn_soccer_style/
│
├── README.md
├── requirements.txt
│
├── ── Core Pipeline ──────────────────────────────────────────
├── data_loader.py          # Download dataset, load events, build team-match samples
├── graph_builder.py        # Build directed weighted PyG graphs from pass events
├── feature_extraction.py   # Compute 6 handcrafted graph metrics per sample
├── gnn_model.py            # GAT-GAE and GCN model definitions
├── train_gnn.py            # GNN training utility functions
├── train_gae.py            # Main training script (GAT-GAE unsupervised)
│
├── ── Figure Generation ──────────────────────────────────────
└── figure_scripts/
    ├── make_new_heatmap.py         # Cluster profile heatmap (8 dist. + 6 metric indicators)
    ├── make_dist_table_ppt.py      # 8 distributional indicators table (PPT-ready)
    ├── make_dynamic_k_scan.py      # Silhouette vs K scan (4 methods)
    ├── make_mc2_network_ppt.py     # MC2 passing network pair comparison
    ├── make_mc2_table.py           # MC2 cross-partition summary table
    └── select_mc2_indicators.py    # MC2 indicator selection via ANOVA
```

---

## Running the Training

```bash
# Train the GAT-GAE model (unsupervised, K=4 clusters)
python train_gae.py
```

Key hyperparameters (set inside `train_gae.py`):

| Parameter | Value |
|---|---|
| Optimizer | Adam, lr=1e-3, weight_decay=1e-4 |
| Epochs | 200 (early stopping, patience=20) |
| LR Scheduler | ReduceLROnPlateau (factor=0.5, patience=10) |
| Grad Clip | max_norm=1.0 |
| Train / Val split | 85% / 15% |
| Random seed | 42 |

**Outputs** saved to `results/experiment_gae/`:
- `embeddings_gat_gae.npy` — 32-dim graph embeddings (16,195 × 32)
- `gat_best.pt` — best model checkpoint
- `gae_k4_dist_profile_zscore.csv` — distributional indicator z-scores per cluster
- `gae_k4_metric_profile_zscore.csv` — aggregate metric z-scores per cluster
- `features_raw.csv` — raw 6-metric features for all samples
- `X_metrics_scaled.npy` — standardized 6-metric feature matrix

---

## Generating Figures

All figure scripts can be run from any directory:

```bash
# Cluster profile heatmap → latex/section5_3_result_v2/gae_k4_heatmap.png
python figure_scripts/make_new_heatmap.py

# 8 distributional indicators table → results/experiment_gae/full_analysis/dist_indicators_table.png
python figure_scripts/make_dist_table_ppt.py

# Dynamic-K silhouette scan → results/experiment_gae/dynamic_k_scan.png
python figure_scripts/make_dynamic_k_scan.py

# MC2 passing network comparison → results/experiment_gae/full_analysis/mc2_network_*.png
python figure_scripts/make_mc2_network_ppt.py

# MC2 cross-partition table → results/experiment_gae/full_analysis/mc2_selected_table.png
python figure_scripts/make_mc2_table.py

# MC2 ANOVA indicator selection → results/experiment_gae/full_analysis/
python figure_scripts/select_mc2_indicators.py
```

---

## Model Architecture (GAT-GAE)

```
Node features (9-dim):
  in_degree, out_degree, weighted_in_degree, weighted_out_degree,
  clustering_coeff, betweenness, pagerank, closeness, in_out_ratio

Encoder:
  conv1: GATConv(9 → 16, heads=4, concat=True, edge_dim=1)  →  64-dim hidden
  conv2: GATConv(64 → 32, heads=1, concat=False, edge_dim=1) →  32-dim node embedding

Graph embedding:
  Mean pooling over node embeddings  →  32-dim graph vector

Decoder:
  Inner product:  Â_ij = σ(hᵢᵀ hⱼ)

Clustering:
  KMeans(K=4) on graph embeddings
```

---

## Results Summary (K=4 Clusters)

| Cluster | n | Tactical Style |
|---|---|---|
| C0 | 2,953 | Multi-Hub Positional Play |
| C1 | 5,339 | Sparse Flat Direct |
| C2 | 2,601 | Dense & Hub-Driven |
| C3 | 5,302 | Balanced Transitional |

**Key findings:**

| Finding | Evidence |
|---|---|
| GAT embeddings form more cohesive clusters | Silhouette: GAT **0.339** vs. Metrics **0.211** |
| The two representations capture different information | ARI = **0.236**, NMI = **0.267** (~25% overlap) |
| 8 distributional indicators reveal within-cluster heterogeneity | e.g. MC2 splits into 4 structurally distinct GAT sub-groups |

---

## ⚠ Known Data Issues

- `in_out_ratio` uses sentinel value `1e6` when `out_degree = 0`  
  → `degree_ratio_std` and `degree_ratio_skewness` are **invalid** — do not use them.
- The 8 valid distributional indicators are:  
  `betweenness_std`, `betweenness_max`, `betweenness_gini`, `clust_coeff_std`,  
  `pagerank_gini`, `pagerank_max`, `closeness_std`, `weighted_outdeg_std`
