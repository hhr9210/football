"""
train_gnn.py
------------
Training pipeline for GNN-based graph classification of team tactical styles.

Responsibilities
----------------
1. Convert team-match samples (with cluster labels) into PyG Data objects.
2. Split data into train / validation / test sets.
3. Train GCN and GAT models with early stopping.
4. Return trained models and test-set predictions for evaluation.

Public API
----------
  prepare_pyg_dataset(samples, label_col)   → list of torch_geometric.data.Data
  split_dataset(dataset, val_ratio, test_ratio, seed)
      → (train_list, val_list, test_list)
  train_gnn(model, train_loader, val_loader, cfg)
      → (trained_model, history_dict)
  evaluate_gnn(model, loader, device)
      → (accuracy, macro_f1, y_true, y_pred)
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.metrics import f1_score

from graph_builder import build_pyg_data


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------

def prepare_pyg_dataset(samples: list) -> list:
    """
    Build a list of PyG Data objects from the enriched sample list.

    Parameters
    ----------
    samples : list of dict
        Each dict must contain keys: 'passes', 'label'
        (produced after graph_builder.build_all_graphs + clustering).

    Returns
    -------
    list of torch_geometric.data.Data
    """
    dataset = []
    for sample in samples:
        label = int(sample.get("label", -1))
        data = build_pyg_data(sample["passes"], label=label)
        dataset.append(data)
    return dataset


# ---------------------------------------------------------------------------
# Train / val / test split
# ---------------------------------------------------------------------------

def split_dataset(
    dataset: list,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple:
    """
    Randomly split a dataset list into train, validation, and test subsets.

    Parameters
    ----------
    dataset    : list of torch_geometric.data.Data
    val_ratio  : fraction of data for validation
    test_ratio : fraction of data for test
    seed       : random seed for reproducibility

    Returns
    -------
    (train_list, val_list, test_list)
    """
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(dataset))

    n_test = max(1, int(len(dataset) * test_ratio))
    n_val  = max(1, int(len(dataset) * val_ratio))

    test_idx  = indices[:n_test]
    val_idx   = indices[n_test:n_test + n_val]
    train_idx = indices[n_test + n_val:]

    train_list = [dataset[i] for i in train_idx]
    val_list   = [dataset[i] for i in val_idx]
    test_list  = [dataset[i] for i in test_idx]

    return train_list, val_list, test_list


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

DEFAULT_CFG = {
    "epochs":        200,
    "lr":            1e-3,
    "weight_decay":  1e-4,
    "batch_size":    32,
    "patience":      20,       # early stopping patience
    "device":        "cpu",
}


def train_gnn(
    model: torch.nn.Module,
    train_list: list,
    val_list: list,
    cfg: dict | None = None,
) -> tuple:
    """
    Train a GNN model with early stopping on validation loss.

    Parameters
    ----------
    model      : a GCNClassifier or GATClassifier from gnn_model.py
    train_list : list of Data objects (training set)
    val_list   : list of Data objects (validation set)
    cfg        : training hyper-parameters  (see DEFAULT_CFG)

    Returns
    -------
    model   : best model (restored from early-stopping checkpoint)
    history : dict with keys 'train_loss', 'val_loss', 'val_acc'
              (each is a list of per-epoch values)
    """
    if cfg is None:
        cfg = {}
    cfg = {**DEFAULT_CFG, **cfg}

    device = torch.device(cfg["device"])
    model = model.to(device)

    train_loader = DataLoader(train_list, batch_size=cfg["batch_size"], shuffle=True)
    val_loader   = DataLoader(val_list,   batch_size=cfg["batch_size"], shuffle=False)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(1, cfg["epochs"] + 1):
        # ---- training ------------------------------------------------------
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out  = model(batch)
            loss = F.cross_entropy(out, batch.y.view(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs

        avg_train_loss = total_loss / len(train_list)

        # ---- validation ----------------------------------------------------
        val_loss, val_acc, _, _ = evaluate_gnn(model, val_loader, device)
        scheduler.step(val_loss)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # ---- early stopping ------------------------------------------------
        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            best_state       = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= cfg["patience"]:
            print(f"  Early stopping at epoch {epoch}.")
            break

        if epoch % 20 == 0:
            print(
                f"  Epoch {epoch:4d} | "
                f"train_loss={avg_train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_acc={val_acc:.4f}"
            )

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate_gnn(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple:
    """
    Evaluate a GNN model on a DataLoader.

    Returns
    -------
    (loss, accuracy, y_true, y_pred)
    """
    model.eval()
    total_loss    = 0.0
    all_y_true    = []
    all_y_pred    = []
    total_graphs  = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out   = model(batch)
            y     = batch.y.view(-1)

            loss        = F.cross_entropy(out, y)
            preds       = out.argmax(dim=1)

            total_loss  += float(loss) * batch.num_graphs
            total_graphs += batch.num_graphs
            all_y_true.extend(y.cpu().numpy().tolist())
            all_y_pred.extend(preds.cpu().numpy().tolist())

    y_true  = np.array(all_y_true)
    y_pred  = np.array(all_y_pred)
    avg_loss = total_loss / max(total_graphs, 1)
    accuracy = float((y_true == y_pred).mean())

    return avg_loss, accuracy, y_true, y_pred


# ---------------------------------------------------------------------------
# NEW: Graph embedding extraction
# ---------------------------------------------------------------------------

def extract_graph_embeddings(
    model: torch.nn.Module,
    dataset: list,
    device: torch.device | str = "cpu",
    batch_size: int = 64,
) -> np.ndarray:
    """
    Extract graph-level embedding vectors from a trained GNN model.

    The model is used in eval mode with no gradients.  The ``encode()``
    method (defined on both GCNClassifier and GATClassifier) returns the
    pooled graph representation BEFORE the classification head, giving a
    compact latent vector per passing network.

    These embeddings can then be fed into K-means to discover whether
    the GNN organises tactical styles differently from hand-crafted
    network metrics — the core unsupervised comparison in the thesis.

    Parameters
    ----------
    model     : trained GCNClassifier or GATClassifier (must have encode())
    dataset   : list of torch_geometric.data.Data
    device    : torch.device or device string
    batch_size: mini-batch size during inference

    Returns
    -------
    np.ndarray, shape (n_graphs, hidden_dim)
        One row per graph, in the same order as *dataset*.
    """
    if not hasattr(model, "encode"):
        raise AttributeError(
            "Model does not have an encode() method.  "
            "Make sure you are using GCNClassifier or GATClassifier from gnn_model.py."
        )

    device = torch.device(device) if isinstance(device, str) else device
    model = model.to(device)
    model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_embeddings = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            emb = model.encode(batch)          # (batch_graphs, hidden_dim)
            all_embeddings.append(emb.cpu().numpy())

    return np.vstack(all_embeddings)           # (n_graphs, hidden_dim)
