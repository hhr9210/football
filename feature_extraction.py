"""
feature_extraction.py
---------------------
Computes 6 team-level style metrics from a passing network (nx.DiGraph).

Why these 6 metrics?
--------------------
Team tactical style can be characterised along several structural axes:

1. **Network density**        – How tightly interconnected are the players?
                                High density ↔ many distinct passing combinations
                                (possession / tiki-taka style).

2. **Degree centralization**  – Is passing dominated by a single playmaker
                                (high centralisation) or distributed evenly
                                (collective style)?

3. **Average clustering coefficient** – How often do a player's pass
                                partners also pass to each other?
                                High coefficient ↔ compact triangular play.

4. **Average pass weight**    – Mean number of passes per edge.  High
                                values indicate repeated preferred channels
                                (direct / combinational play).

5. **Weighted degree entropy** – Shannon entropy over the weighted degree
                                distribution.  High entropy ↔ balanced
                                participation; low entropy ↔ star topology.

6. **Pass flow centralisation** – Normalised maximum weighted out-degree.
                                Captures whether one player drives most of
                                the build-up play.

Public API
----------
  compute_metrics(G)            → dict of 6 float values
  build_feature_table(samples)  → pd.DataFrame  (one row per team-match)
"""

import math
import networkx as nx
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_metrics(G: nx.DiGraph) -> dict:
    """
    Compute 6 style metrics for a single team-match passing network.

    Parameters
    ----------
    G : nx.DiGraph
        Directed weighted passing network.
        Edge attribute 'weight' must be present (set by graph_builder).

    Returns
    -------
    dict with keys:
        density, degree_centralization, avg_clustering,
        avg_pass_weight, weighted_degree_entropy, pass_flow_centralization
    """
    n = G.number_of_nodes()
    e = G.number_of_edges()

    if n <= 1:
        # Degenerate graph – return zeros to avoid division errors
        return _zero_metrics()

    # 1. Network density ----------------------------------------------------
    # Fraction of possible directed edges that are actually present.
    density = nx.density(G)

    # 2. Degree centralization ----------------------------------------------
    # Based on out-degree variance normalised by the theoretical maximum.
    out_degrees = np.array([d for _, d in G.out_degree()])
    max_out = out_degrees.max() if len(out_degrees) > 0 else 0
    degree_centralization = (
        float(np.sum(max_out - out_degrees)) / ((n - 1) * (n - 2))
        if n > 2 else 0.0
    )

    # 3. Average clustering coefficient (undirected approximation) ----------
    G_und = G.to_undirected()
    avg_clustering = nx.average_clustering(G_und)

    # 4. Average pass weight ------------------------------------------------
    weights = np.array([d["weight"] for _, _, d in G.edges(data=True)],
                       dtype=float)
    avg_pass_weight = float(weights.mean()) if len(weights) > 0 else 0.0

    # 5. Weighted degree entropy --------------------------------------------
    # Shannon entropy H = -Σ p_i * log2(p_i)  where p_i is the normalised
    # total weighted degree (in + out) of node i.
    total_weighted_deg = np.array(
        [
            G.in_degree(n, weight="weight") + G.out_degree(n, weight="weight")
            for n in G.nodes()
        ],
        dtype=float,
    )
    w_sum = total_weighted_deg.sum()
    if w_sum > 0:
        probs = total_weighted_deg / w_sum
        # Avoid log(0)
        probs = probs[probs > 0]
        weighted_degree_entropy = float(-np.sum(probs * np.log2(probs)))
    else:
        weighted_degree_entropy = 0.0

    # 6. Pass flow centralisation -------------------------------------------
    # Largest weighted out-degree normalised by the total pass volume.
    w_out = np.array(
        [G.out_degree(nd, weight="weight") for nd in G.nodes()], dtype=float
    )
    pass_flow_centralization = float(w_out.max() / w_sum) if w_sum > 0 else 0.0

    return {
        "density": density,
        "degree_centralization": degree_centralization,
        "avg_clustering": avg_clustering,
        "avg_pass_weight": avg_pass_weight,
        "weighted_degree_entropy": weighted_degree_entropy,
        "pass_flow_centralization": pass_flow_centralization,
    }


def build_feature_table(samples: list) -> pd.DataFrame:
    """
    Compute style metrics for every team-match sample and return a DataFrame.

    Parameters
    ----------
    samples : list of dict
        Each dict must have keys 'match_id', 'team', and 'graph'
        (output of graph_builder.build_all_graphs).

    Returns
    -------
    pd.DataFrame
        Columns: match_id, team, + 6 metric columns.
        One row per team-match sample.
    """
    records = []
    for sample in samples:
        metrics = compute_metrics(sample["graph"])
        records.append(
            {
                "match_id": sample["match_id"],
                "team":     sample["team"],
                **metrics,
            }
        )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

METRIC_NAMES = [
    "density",
    "degree_centralization",
    "avg_clustering",
    "avg_pass_weight",
    "weighted_degree_entropy",
    "pass_flow_centralization",
]


def _zero_metrics() -> dict:
    return {k: 0.0 for k in METRIC_NAMES}
