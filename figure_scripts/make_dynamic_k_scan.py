"""
make_dynamic_k_scan.py
-----------------------
Regenerate Dynamic-K Scan: Silhouette vs K, WITHOUT GCN-GAE.

Methods:
  Metrics      — KMeans on 6-dim traditional metrics space
  GAT-GAE      — KMeans on 32-dim unsupervised GAT-GAE embeddings
  GAT-sup(k=2) — KMeans on supervised GAT embeddings trained w/ k=2 labels
  GAT-sup(k=4) — KMeans on supervised GAT embeddings trained w/ k=4 labels

Outputs:
  results/experiment_gae/dynamic_k_scan.png
  latex/section5_3_result_v2/dynamic_k_scan.png
"""

import numpy as np
import matplotlib
import sys, os
# Run from project root so relative data paths resolve correctly
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import os

SEED    = 42
K_RANGE = range(2, 9)
SAMPLE  = 5000   # subsample for silhouette speed

# ── Load embeddings ───────────────────────────────────────────────────────────
X_met = np.load("results/experiment_gae/X_metrics_scaled.npy")          # (N, 6)
X_gat = np.load("results/experiment_gae/embeddings_gat_gae.npy")        # (N, 32)
X_s2  = np.load("results/supervised_clean/emb_GAT_k2.npy")              # (N, 64)
X_s4  = np.load("results/supervised_clean/emb_GAT_k4.npy")              # (N, 64)

# Standardize embedding spaces (metrics already scaled; embeddings need it)
X_gat_sc = StandardScaler().fit_transform(X_gat)
X_s2_sc  = StandardScaler().fit_transform(X_s2)
X_s4_sc  = StandardScaler().fit_transform(X_s4)

methods = {
    "Metrics":       X_met,
    "GAT-GAE":       X_gat_sc,
    "GAT-sup(k=2)":  X_s2_sc,
    "GAT-sup(k=4)":  X_s4_sc,
}

colors = {
    "Metrics":       "#4C72B0",   # blue
    "GAT-GAE":       "#2CA02C",   # green (dashed)
    "GAT-sup(k=2)":  "#D62728",   # red
    "GAT-sup(k=4)":  "#9467BD",   # purple
}
linestyles = {
    "Metrics":       "-",
    "GAT-GAE":       "--",
    "GAT-sup(k=2)":  "-",
    "GAT-sup(k=4)":  "-",
}

# ── K-scan ────────────────────────────────────────────────────────────────────
print("Running Dynamic-K scan …")
scan = {name: [] for name in methods}

for name, X in methods.items():
    print(f"  {name}")
    for k in K_RANGE:
        lbl = KMeans(n_clusters=k, random_state=SEED, n_init=20).fit_predict(X)
        ss  = min(SAMPLE, len(X))
        sil = silhouette_score(X, lbl, sample_size=ss, random_state=SEED)
        scan[name].append(round(float(sil), 4))
        print(f"    k={k}  Sil={sil:.4f}")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))

ks = list(K_RANGE)
for name, sils in scan.items():
    ax.plot(ks, sils,
            marker="o", label=name,
            color=colors[name],
            linestyle=linestyles[name],
            linewidth=1.8, markersize=5)

ax.set_xlabel("K (number of clusters)", fontsize=11)
ax.set_ylabel("Silhouette Score (own space)", fontsize=11)
ax.set_title(
    "Dynamic-K Scan: Silhouette vs K\n"
    "(each method evaluated in its own embedding space)",
    fontsize=11
)
ax.set_xticks(ks)
ax.legend(framealpha=0.9, fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()

# ── Save ─────────────────────────────────────────────────────────────────────
out_paths = [
    "results/experiment_gae/dynamic_k_scan.png",
    "latex/section5_3_result_v2/dynamic_k_scan.png",
]
for p in out_paths:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    plt.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved → {p}")

plt.close()
