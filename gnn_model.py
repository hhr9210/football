"""
gnn_model.py
------------
GNN architectures for graph-level classification of team tactical styles.

Why GNN for this task?
----------------------
A team's passing network is inherently a graph.  Traditional ML models
reduce that graph to a fixed-size feature vector, discarding the rich
relational information (who passes to whom, with what frequency, in what
topological configuration).  GNNs operate directly on the graph structur  e:
each message-passing layer aggregates information from a node's neighbours,
allowing the model to learn both local and global structural patterns that
are not captured by scalar summary statistics.

Two architectures are provided:

GCN (Graph Convolutional Network)
  - Each layer: h_v = σ(Σ_u (W h_u / sqrt(deg_u * deg_v)))
  - Simple, fast, strong baseline for graph classification.

GAT (Graph Attention Network)
  - Each layer learns attention weights α_{uv} for each neighbour u of v:
    h_v = σ(Σ_u α_{uv} W h_u)
  - More expressive than GCN: can focus on the most important pass
    connections (e.g., a playmaker's key partnerships) rather than
    treating all neighbours equally.

Both models use global mean pooling to produce a fixed-size graph embedding
from variable-sized node sets, followed by an MLP classifier head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv, GATConv, global_mean_pool


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

NUM_NODE_FEATURES = 9   # must match graph_builder.build_pyg_data output


# ---------------------------------------------------------------------------
# GCN model
# ---------------------------------------------------------------------------

class GCNClassifier(nn.Module):
    """
    Two-layer GCN with global mean pooling and an MLP head.

    Architecture
    ------------
    Input (5)  →  GCN(hidden)  →  GCN(hidden)  →  global_mean_pool
               →  Linear(hidden//2)  →  Linear(num_classes)
    """

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.conv1 = GCNConv(NUM_NODE_FEATURES, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

        self.dropout = dropout

    def encode(self, data) -> torch.Tensor:
        """
        Return the graph-level embedding vector BEFORE the classifier head.

        This is used for post-training clustering analysis:
        we extract the latent representation the GNN learned for each
        passing graph and cluster it independently to discover whether
        the GNN organises tactical styles differently from hand-crafted metrics.

        Returns
        -------
        torch.Tensor, shape (batch_size, hidden_dim)
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        return global_mean_pool(x, batch)   # no dropout during inference

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))

        # Graph-level pooling: aggregate all node embeddings per graph
        x = global_mean_pool(x, batch)

        return self.mlp(x)


# ---------------------------------------------------------------------------
# GAT model
# ---------------------------------------------------------------------------

class GATClassifier(nn.Module):
    """
    Two-layer GAT with multi-head attention, global mean pooling and an MLP head.

    Architecture
    ------------
    Input (5)  →  GAT(hidden, heads)  →  GAT(hidden, 1)  →  global_mean_pool
               →  Linear(hidden//2)  →  Linear(num_classes)

    The first layer uses multi-head attention (concatenation); the second
    layer uses a single head (averaging) to produce a fixed-width embedding.
    """

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 64,
        heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.conv1 = GATConv(
            NUM_NODE_FEATURES,
            hidden_dim,
            heads=heads,
            dropout=dropout,
            concat=True,       # output: hidden_dim * heads
            edge_dim=1,        # use pass frequency as edge feature in attention
        )
        self.conv2 = GATConv(
            hidden_dim * heads,
            hidden_dim,
            heads=1,
            dropout=dropout,
            concat=False,      # output: hidden_dim
            edge_dim=1,
        )

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

        self.dropout = dropout

    def encode(self, data) -> torch.Tensor:
        """
        Return the graph-level embedding BEFORE the classifier head.
        No dropout is applied so embeddings are deterministic at inference time.

        Returns
        -------
        torch.Tensor, shape (batch_size, hidden_dim)
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = _get_edge_attr(data)
        x = F.elu(self.conv1(x, edge_index, edge_attr=edge_attr))
        x = F.elu(self.conv2(x, edge_index, edge_attr=edge_attr))
        return global_mean_pool(x, batch)   # no dropout during inference

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = _get_edge_attr(data)

        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index, edge_attr=edge_attr))

        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv2(x, edge_index, edge_attr=edge_attr))

        x = global_mean_pool(x, batch)

        return self.mlp(x)


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_edge_attr(data) -> torch.Tensor | None:
    """
    Extract edge_attr from a PyG Data object and reshape to (E, 1).
    Returns None if edge_attr is absent, allowing graceful fallback.
    """
    ea = getattr(data, "edge_attr", None)
    if ea is None:
        return None
    if ea.dim() == 1:
        ea = ea.float().unsqueeze(1)   # (E,) → (E, 1)
    return ea.float()


def build_model(
    model_type: str,
    num_classes: int,
    hidden_dim: int = 64,
    dropout: float = 0.3,
    heads: int = 4,
) -> nn.Module:
    """
    Instantiate a GNN model by name.

    Parameters
    ----------
    model_type  : 'gcn' or 'gat'
    num_classes : number of tactical style categories (typically 4)
    hidden_dim  : width of hidden layers
    dropout     : dropout rate (applied during training)
    heads       : number of attention heads (GAT only)

    Returns
    -------
    torch.nn.Module
    """
    model_type = model_type.lower()
    if model_type == "gcn":
        return GCNClassifier(num_classes, hidden_dim, dropout)
    elif model_type == "gat":
        return GATClassifier(num_classes, hidden_dim, heads, dropout)
    else:
        raise ValueError(f"Unknown model_type '{model_type}'. Choose 'gcn' or 'gat'.")
