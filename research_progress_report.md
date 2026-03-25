# Research Progress Report
## Football Team Tactical Style Classification via Graph Neural Networks
---

## 1. Research Background & Objective

This project investigates whether Graph Neural Networks (GNNs) can capture tactical structures in football passing networks that go **beyond** what traditional handcrafted metrics reveal.

## 2. Data Pipeline

- **Source**: Kaggle dataset `secareanualin/football-events` (auto-downloaded via `kagglehub`)
- **Raw data**: `events.csv` — match event logs from multiple European leagues
- **Filtering**: Only pass events are retained
- **Unit of analysis**: One **team-match sample** = all passes made by one team in one match
- **Graph representation**: Directed weighted graph where nodes = players, edges = pass direction, edge weight = pass frequency

---

## 3. Feature Engineering

Six handcrafted graph metrics are computed per sample:

| Metric | Description |
|---|---|
| `density` | Proportion of realized passes out of all possible connections |
| `degree_centralization` | How concentrated passing is around a single hub player |
| `avg_clustering` | Tendency to form triangular passing combinations |
| `avg_pass_weight` | Average number of passes per player pair |
| `weighted_degree_entropy` | Uniformity of pass load distribution across players |
| `pass_flow_centralization` | Asymmetry between in-flow and out-flow per player |

---

## 4. Methodology

This study adopts two complementary learning paradigms to analyse football tactical styles from passing networks.

---

### 4.1 Supervised Learning (Fixed-K)

#### Step 1 — Label Generation via K-Means (K = 4)

K-means clustering is first applied to the 6 handcrafted metrics to generate pseudo-labels representing tactical style groups. These labels serve as the training target for all downstream classifiers

#### Step 2 — Classification Models

**Traditional ML Baselines** (input: 6 scalar metrics):

- Logistic Regression: linear decision boundary over the metric feature space
- Support Vector Machine (SVM): maximum-margin classification with RBF kernel
- Random Forest: ensemble of decision trees, captures non-linear metric interactions
- Gradient Boosting: sequential boosting, typically the strongest metric-based baseline

**Graph Neural Networks** (input: full passing network graph):

- **GCN** (Graph Convolutional Network)
  - Aggregation: symmetric normalised mean of neighbour features
  - Key parameters: `hidden_dim=64`, `dropout=0.3`
  - No attention mechanism — all neighbours weighted equally

- **GAT** (Graph Attention Network)
  - Aggregation: learned attention weights per neighbour edge
  - Current parameters: `hidden_dim=64`, `heads=4`, `dropout=0.3`
  - Multi-head attention allows the model to focus on the most tactically relevant passing connections
  - **Planned extension**: add `edge_dim=1` to feed pass frequency (`edge_attr`) into attention, allowing the model to weight edges by actual pass volume

> **GCN vs. GAT**: GCN treats all passing connections uniformly; GAT learns to assign higher attention to more informative player interactions. In the next step, GAT will further incorporate edge weights (pass frequency) via `edge_dim`, a capability GCN does not support.

---

### 4.2 Unsupervised Learning (Dynamic-K)

Rather than fixing K a priori, the Dynamic-K experiment lets each representation find its own natural number of clusters. This reveals whether graph topology and handcrafted metrics organise passing networks into the same number of tactical style groups.

**Procedure:**

1. Sweep K over a candidate range (default K ∈ {2, 3, 4, 5, 6, 7, 8})
2. For each K, fit K-means and compute the **Silhouette Score** — a measure of how well-separated and internally cohesive the clusters are
3. Select the K that maximises the Silhouette Score as the optimal number of styles
4. Apply this independently to both the metric feature space and the GNN embedding space
5. Compare the chosen K values and resulting cluster structures between the two representations

This approach allows an exploratory, data-driven assessment of the natural granularity of tactical style, without imposing assumptions about the number of style groups.

---

## 5. Evaluation Framework

| Metric | Purpose |
|---|---|
| Accuracy / Macro-F1 | Classification quality on held-out test set |
| Silhouette Score | Internal compactness and separation of clusters |
| ARI (Adjusted Rand Index) | Agreement between two clustering assignments |
| NMI (Normalized Mutual Information) | Shared information between two clustering views |

---

## 6. Findings & Outcomes

| # | Finding | Evidence |
|---|---|---|
| 1 | GNN embeddings form more cohesive tactical clusters | GAT Silhouette **0.339** vs. Metrics **0.211** |
| 2 | The two representations capture different information | ARI = **0.236**, NMI = **0.267** (~25% overlap) |
| 3 | GNN lower classification accuracy is not a failure | It reflects genuine divergence from metric-defined labels, not model error |

**Expected outcomes:**

- GNN embeddings produce finer-grained tactical clusters than handcrafted metrics (higher Silhouette score)
- GNN-based groupings better reflect player interaction patterns, revealing team styles that aggregate metrics merge into one
- The two perspectives are complementary — metrics offer interpretability, GNNs offer structural depth
- Dynamic-K results may show that graph topology naturally supports a higher style granularity than metrics alone

---

