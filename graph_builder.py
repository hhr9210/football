"""
graph_builder.py
----------------
Constructs team-level passing networks from raw pass event DataFrames.

Design rationale
----------------
Representing a team's passing behaviour as a directed weighted graph
captures the relational structure between players that flat feature
vectors cannot express.  Nodes are players; a directed edge (u → v)
carries weight equal to the number of times player u passed to player v
during the match.

Public API
----------
  build_networkx_graph(passes_df) → nx.DiGraph
      Returns a NetworkX directed weighted graph for one team-match sample.

  build_pyg_data(passes_df, label)  → torch_geometric.data.Data
      Returns a PyTorch Geometric Data object ready for GNN training.
      Node feature matrix X is built from per-player graph statistics.

  build_all_graphs(samples)         → list of dict
      Convenience wrapper that processes every team-match sample returned
      by data_loader.build_team_match_samples().
"""

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_networkx_graph(passes_df) -> nx.DiGraph:
    """
    Build a directed weighted NetworkX graph from a pass event DataFrame.

    Parameters
    ----------
    passes_df : pd.DataFrame
        Pass events for one (match, team) sample.
        Must contain columns: 'player' (passer) and 'player2' (recipient).

    Returns
    -------
    nx.DiGraph
        Nodes  → unique player identifiers (strings).
        Edges  → directed pass relationships.
        Edge attribute 'weight' → number of passes on that edge.
    """
    G = nx.DiGraph()

    for _, row in passes_df.iterrows():
        src = str(row["player"]).strip()
        dst = str(row["player2"]).strip()
        if G.has_edge(src, dst):
            G[src][dst]["weight"] += 1
        else:
            G.add_edge(src, dst, weight=1)

    return G


def build_pyg_data(passes_df, label: int = -1) -> Data:
    """
    Convert a pass event DataFrame into a PyTorch Geometric Data object.

    Node features (9 per node)
    --------------------------
    0  in-degree  (raw count of passes received)
    1  out-degree (raw count of passes made)
    2  weighted in-degree  (sum of incoming edge weights)
    3  weighted out-degree (sum of outgoing edge weights)
    4  local clustering coefficient (undirected approximation)
    5  betweenness centrality (normalised, weighted)
    6  PageRank score (weighted)
    7  closeness centrality
    8  in/out degree ratio  (weighted in-deg / (weighted out-deg + 1e-6))

    Parameters
    ----------
    passes_df : pd.DataFrame
        Pass events for one (match, team) sample.
    label : int
        Cluster / style label.  Use -1 when label is not yet available.

    Returns
    -------
    torch_geometric.data.Data
        .x          : FloatTensor [num_nodes, 9]
        .edge_index : LongTensor  [2, num_edges]
        .edge_attr  : FloatTensor [num_edges, 1]  (normalised pass count)
        .y          : LongTensor  [1]
    """
    G = build_networkx_graph(passes_df)

    if len(G.nodes) == 0:
        # Degenerate case: return an empty placeholder
        return Data(
            x=torch.zeros((1, 9), dtype=torch.float),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, 1), dtype=torch.float),
            y=torch.tensor([label], dtype=torch.long),
        )

    # ---- node index mapping ------------------------------------------------
    nodes = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}

    # ---- node features -----------------------------------------------------
    in_deg   = dict(G.in_degree())
    out_deg  = dict(G.out_degree())
    w_in_deg = dict(G.in_degree(weight="weight"))
    w_out_deg = dict(G.out_degree(weight="weight"))

    # Clustering coefficient on the undirected version
    G_undirected = G.to_undirected()
    clust = nx.clustering(G_undirected)

    # Structural centrality features (capture implicit player roles)
    betweenness = nx.betweenness_centrality(G, normalized=True, weight="weight")
    pagerank    = nx.pagerank(G, weight="weight")
    closeness   = nx.closeness_centrality(G)

    x = np.array(
        [
            [
                float(in_deg.get(n, 0)),
                float(out_deg.get(n, 0)),
                float(w_in_deg.get(n, 0)),
                float(w_out_deg.get(n, 0)),
                float(clust.get(n, 0.0)),
                float(betweenness.get(n, 0.0)),
                float(pagerank.get(n, 0.0)),
                float(closeness.get(n, 0.0)),
                float(w_in_deg.get(n, 0)) / (float(w_out_deg.get(n, 0)) + 1e-6),
            ]
            for n in nodes
        ],
        dtype=np.float32,
    )

    # ---- edge index + attributes -------------------------------------------
    edges      = list(G.edges(data="weight"))
    src_list   = [node_to_idx[e[0]] for e in edges]
    dst_list   = [node_to_idx[e[1]] for e in edges]
    weights    = np.array([float(e[2]) for e in edges], dtype=np.float32)

    # Normalise edge weights to [0, 1]
    max_w = weights.max() if weights.size > 0 else 1.0
    weights = weights / max_w

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr  = torch.tensor(weights, dtype=torch.float).unsqueeze(1)

    return Data(
        x=torch.tensor(x, dtype=torch.float),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([label], dtype=torch.long),
    )


def build_all_graphs(samples: list) -> list:
    """
    Process every team-match sample and attach its NetworkX graph.

    Parameters
    ----------
    samples : list of dict
        Output of data_loader.build_team_match_samples().

    Returns
    -------
    list of dict
        Each dict is the original sample dict enriched with:
          - "graph" : nx.DiGraph
    """
    for sample in samples:
        sample["graph"] = build_networkx_graph(sample["passes"])
    return samples
