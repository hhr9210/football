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
    "device":        "cuda" if __import__("torch").cuda.is_available() else "cpu",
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


# ---------------------------------------------------------------------------
# Unsupervised GAE training
# ---------------------------------------------------------------------------

def _get_edge_attr_from_data(data):
    """Extract edge_attr as (E, 1) float tensor, or None."""
    ea = getattr(data, "edge_attr", None)
    if ea is None:
        return None
    if ea.dim() == 1:
        ea = ea.float().unsqueeze(1)
    return ea.float()


def _per_graph_recon_loss(gae, z, batch_vec, edge_index):
    """
    Compute GAE reconstruction loss correctly for a PyG batch.

    Standard gae.recon_loss(z, edge_index) uses negative_sampling() on
    the full batch node set, so 99%+ of negatives are cross-graph pairs
    (trivially easy, irrelevant to within-graph structure).

    This helper uses PyG's batched_negative_sampling() which respects
    graph boundaries — negatives are only sampled within each graph.
    Fully vectorized, no Python loop over graphs.
    """
    from torch_geometric.utils import batched_negative_sampling

    neg_edge_index = batched_negative_sampling(
        edge_index,
        batch=batch_vec,
        num_neg_samples=edge_index.size(1),
    )

    pos_pred = gae.decoder(z, edge_index, sigmoid=True)
    neg_pred = gae.decoder(z, neg_edge_index, sigmoid=True)

    pos_loss = -torch.log(pos_pred + 1e-15).mean()
    neg_loss = -torch.log(1 - neg_pred + 1e-15).mean()

    return pos_loss + neg_loss


def train_gae(
    encoder: torch.nn.Module,
    dataset: list,
    cfg: dict | None = None,
) -> tuple:
    """
    Train a Graph AutoEncoder (completely unsupervised – zero labels used).

    Strategy: pre-load ALL graphs to GPU once, then do true per-sample SGD
    (one optimizer.step() per graph).  This matches the original v1 training
    behaviour (best Sil=0.33, CHI=11853) and avoids two failure modes:
      (a) gradient accumulation → mini-batch GD → converges to worse optima
      (b) DataLoader batch merging → cross-graph negative sampling artefacts

    Per-sample SGD on small graphs is fast on GPU once the data is in VRAM:
    ~16k small CUDA kernel launches per epoch, no CPU-GPU transfer overhead.

    Parameters
    ----------
    encoder : GCNUnsupervisedEncoder or GATUnsupervisedEncoder
    dataset : list of torch_geometric.data.Data  (labels are IGNORED)
    cfg     : training hyper-parameters (same keys as DEFAULT_CFG)

    Returns
    -------
    gae     : trained torch_geometric.nn.GAE
    history : {'train_loss': list[float], 'val_loss': list[float]}
    """
    from torch_geometric.nn import GAE

    if cfg is None:
        cfg = {}
    cfg = {**DEFAULT_CFG, **cfg}
    seed = cfg.get("seed", 42)

    device = torch.device(cfg["device"])
    gae = GAE(encoder).to(device)

    optimizer = torch.optim.Adam(
        gae.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )

    # Train / val split
    rng = np.random.default_rng(seed)
    indices   = rng.permutation(len(dataset))
    n_val     = max(1, int(len(dataset) * 0.15))
    val_idx   = indices[:n_val].tolist()
    train_idx = indices[n_val:].tolist()

    # Pre-load ALL graphs to GPU once (avoids repeated CPU→GPU transfer)
    train_gpu = [dataset[i].to(device) for i in train_idx]
    val_gpu   = [dataset[i].to(device) for i in val_idx]

    history          = {"train_loss": [], "val_loss": []}
    best_val_loss    = float("inf")
    patience_counter = 0
    best_state       = None

    for epoch in range(1, cfg["epochs"] + 1):
        # ---- train: true per-sample SGD (one step per graph) --------------
        gae.train()
        perm       = torch.randperm(len(train_gpu)).tolist()
        epoch_loss = torch.zeros(1, device=device)
        count      = 0

        for idx in perm:
            data = train_gpu[idx]
            if data.edge_index.shape[1] == 0:
                continue
            edge_attr = _get_edge_attr_from_data(data)
            optimizer.zero_grad()
            z    = gae.encode(data.x, data.edge_index, edge_attr=edge_attr)
            loss = gae.recon_loss(z, data.edge_index)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gae.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss = epoch_loss + loss.detach()
            count     += 1

        # Single CPU sync per epoch (reading epoch_loss scalar)
        avg_train = float(epoch_loss) / max(count, 1)

        # ---- val ----------------------------------------------------------
        gae.eval()
        val_epoch_loss = torch.zeros(1, device=device)
        v_count = 0
        with torch.no_grad():
            for data in val_gpu:
                if data.edge_index.shape[1] == 0:
                    continue
                edge_attr = _get_edge_attr_from_data(data)
                z = gae.encode(data.x, data.edge_index, edge_attr=edge_attr)
                val_epoch_loss = val_epoch_loss + gae.recon_loss(z, data.edge_index)
                v_count += 1
        avg_val = float(val_epoch_loss) / max(v_count, 1)

        scheduler.step(avg_val)
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)

        # ---- early stopping -----------------------------------------------
        if avg_val < best_val_loss:
            best_val_loss    = avg_val
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in gae.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= cfg["patience"]:
            print(f"  Early stopping at epoch {epoch}.")
            break

        print(
            f"  Epoch {epoch:4d} | "
            f"train_loss={avg_train:.4f} | val_loss={avg_val:.4f}"
        )

    if best_state is not None:
        gae.load_state_dict(best_state)

    return gae, history


def extract_gae_graph_embeddings(
    gae,
    dataset: list,
    device: str = "cpu",
    batch_size: int = 64,
) -> np.ndarray:
    """
    Extract graph-level embeddings from a trained GAE.

    Node embeddings from the encoder are aggregated with global_mean_pool
    to produce one fixed-size vector per passing network.

    Parameters
    ----------
    gae       : trained torch_geometric.nn.GAE
    dataset   : list of torch_geometric.data.Data
    device    : 'cpu' or 'cuda'
    batch_size: mini-batch size for inference

    Returns
    -------
    np.ndarray, shape (n_graphs, out_dim)
    """
    from torch_geometric.loader import DataLoader
    from torch_geometric.nn import global_mean_pool

    gae.eval()
    dev = torch.device(device)
    gae = gae.to(dev)

    loader   = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_embs = []

    with torch.no_grad():
        for batch in loader:
            batch     = batch.to(dev)
            edge_attr = _get_edge_attr_from_data(batch)
            z         = gae.encode(batch.x, batch.edge_index, edge_attr=edge_attr)
            graph_z   = global_mean_pool(z, batch.batch)
            all_embs.append(graph_z.cpu().numpy())

    return np.concatenate(all_embs, axis=0)
