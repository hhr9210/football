import argparse
import json
import math
import os
import random
from collections import Counter
from typing import Dict, List, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv, global_mean_pool

from data_loader import download_data, load_and_process_data


MATCH_OUTCOMES = ["HomeWin", "Draw", "AwayWin"]
TEAM_RESULTS = ["Win", "Draw", "Loss"]
OUTCOME_COLORS = {"HomeWin": "#4e79a7", "Draw": "#59a14f", "AwayWin": "#f28e2b"}
TEAM_RESULT_COLORS = {"Win": "#4e79a7", "Draw": "#59a14f", "Loss": "#e15759"}


def configure_plot_style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def sanitize_filename(text: str) -> str:
    safe = text.replace(" ", "_").replace("/", "-").replace("\\", "-").replace(":", "-")
    return "".join(ch for ch in safe if ch.isalnum() or ch in "_-.")


def zscore_series(values: pd.Series) -> pd.Series:
    std = float(values.std())
    if std < 1e-9:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - float(values.mean())) / std


def normalized_entropy(values: List[float]) -> float:
    arr = np.array([v for v in values if v > 0], dtype=np.float64)
    if len(arr) <= 1:
        return 0.0
    probs = arr / arr.sum()
    entropy = float(-(probs * np.log(probs + 1e-12)).sum())
    return entropy / math.log(len(arr))


def get_match_outcome(fthg: int, ftag: int) -> str:
    if fthg > ftag:
        return "HomeWin"
    if fthg < ftag:
        return "AwayWin"
    return "Draw"


def get_team_result(is_home: bool, fthg: int, ftag: int) -> str:
    if fthg == ftag:
        return "Draw"
    if is_home:
        return "Win" if fthg > ftag else "Loss"
    return "Win" if ftag > fthg else "Loss"


def load_raw_data(data_path: str, num_matches: int = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    events_path = os.path.join(data_path, "events.csv")
    ginf_path = os.path.join(data_path, "ginf.csv")

    events_df = pd.read_csv(events_path)
    ginf_df = pd.read_csv(ginf_path)

    for col in ["time", "event_type", "is_goal", "fast_break", "situation"]:
        if col in events_df.columns:
            events_df[col] = pd.to_numeric(events_df[col], errors="coerce").fillna(0.0)

    if num_matches:
        ginf_df = ginf_df.head(num_matches).copy()
        selected_ids = ginf_df["id_odsp"].tolist()
        events_df = events_df[events_df["id_odsp"].isin(selected_ids)].copy()

    return events_df, ginf_df


def build_interaction_graph(team_events: pd.DataFrame) -> nx.DiGraph:
    graph = nx.DiGraph()
    for event in team_events.itertuples(index=False):
        p1 = getattr(event, "player", None)
        p2 = getattr(event, "player2", None)
        if pd.isna(p1):
            continue
        graph.add_node(str(p1))
        if pd.notna(p2):
            graph.add_node(str(p2))
        if pd.isna(p2) or str(p1) == str(p2):
            continue
        u, v = str(p1), str(p2)
        weight = graph[u][v]["weight"] + 1.0 if graph.has_edge(u, v) else 1.0
        graph.add_edge(u, v, weight=weight)
    return graph


def split_graph_dataset(dataset: List, val_ratio: float = 0.2, seed: int = 42):
    if len(dataset) < 2:
        return dataset, []
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    split = int(len(indices) * (1.0 - val_ratio))
    train_idx, val_idx = indices[:split], indices[split:]
    return [dataset[i] for i in train_idx], [dataset[i] for i in val_idx]


class GCNModel(torch.nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.lin = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = global_mean_pool(x, batch)
        return self.lin(x)


class GATModel(torch.nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, heads: int = 4):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=0.2)
        self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=1, concat=False, dropout=0.2)
        self.lin = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, batch, return_attention: bool = False):
        x = F.elu(self.conv1(x, edge_index))
        if return_attention:
            x, (edge_index_out, attn_weights) = self.conv2(x, edge_index, return_attention_weights=True)
        else:
            x = self.conv2(x, edge_index)
            attn_weights = None
            edge_index_out = edge_index
        x = F.elu(x)
        x = global_mean_pool(x, batch)
        logits = self.lin(x)
        return logits, attn_weights, edge_index_out


def train_gnn(model, loader, optimizer, criterion, device):
    model.train()
    losses = []
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        if isinstance(model, GATModel):
            logits, *_ = model(batch.x, batch.edge_index, batch.batch)
        else:
            logits = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(logits, batch.y.view(-1))
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def evaluate_gnn(model, loader, device):
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            if isinstance(model, GATModel):
                logits, *_ = model(batch.x, batch.edge_index, batch.batch)
            else:
                logits = model(batch.x, batch.edge_index, batch.batch)
            preds = logits.argmax(dim=1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(batch.y.view(-1).cpu().numpy().tolist())
    return np.array(y_true), np.array(y_pred)


def plot_gnn_comparison(history: dict, save_path: str):
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    epochs = np.arange(1, len(history["gcn_loss"]) + 1)
    ax.plot(epochs, history["gcn_loss"], label="GCN Loss", marker="o")
    ax.plot(epochs, history["gat_loss"], label="GAT Loss", marker="o")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Loss")
    ax.set_title("GCN vs GAT Training Loss")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_gnn_confusion_matrix(cm, labels, save_path: str):
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
    ax.set_title("Graph-Level Match Outcome Confusion Matrix")
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_gat_edge_attention(data_list: List, model: GATModel, device, save_path: str, top_n: int = 3):
    selected = []
    for data in data_list:
        selected.append((data.y.item(), data))
        if len(selected) >= top_n * len(MATCH_OUTCOMES):
            break
    if not selected:
        return

    fig, axes = plt.subplots(len(MATCH_OUTCOMES), top_n, figsize=(4.2 * top_n, 3.8 * len(MATCH_OUTCOMES)))
    if len(MATCH_OUTCOMES) == 1:
        axes = [axes]

    for i, outcome_label in enumerate(MATCH_OUTCOMES):
        row_data = [d for y, d in selected if y == i][:top_n]
        for j in range(top_n):
            ax = axes[i][j] if len(MATCH_OUTCOMES) > 1 else axes[j]
            if j >= len(row_data):
                ax.axis("off")
                continue
            data = row_data[j]
            if not hasattr(data, "batch") or data.batch is None:
                batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
            else:
                batch = data.batch.to(device)
            data = data.to(device)
            model.eval()
            with torch.no_grad():
                _, attn_weights, edge_index = model(data.x, data.edge_index, batch, return_attention=True)
            attn = attn_weights.cpu().numpy().flatten()
            top_edges = np.argsort(attn)[-8:][::-1]
            graph = nx.DiGraph()
            for n in range(data.num_nodes):
                graph.add_node(str(n))
            for idx in top_edges:
                u = int(edge_index[0, idx].item())
                v = int(edge_index[1, idx].item())
                graph.add_edge(str(u), str(v), weight=float(attn[idx]))
            pos = nx.spring_layout(graph, seed=42)
            edge_widths = [2.0 * d[2]["weight"] for d in graph.edges(data=True)]
            nx.draw_networkx_nodes(graph, pos, ax=ax, node_size=90, node_color="#4e79a7")
            nx.draw_networkx_edges(graph, pos, ax=ax, width=edge_widths, edge_color="#ff7f0e", arrows=False)
            player_labels = {str(n): data.idx_to_player.get(n, str(n)) for n in graph.nodes() if hasattr(data, 'idx_to_player')}
            nx.draw_networkx_labels(graph, pos, labels=player_labels, font_size=6, ax=ax)
            ax.set_title(f"Outcome={outcome_label}\nTop attention edges")
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_gnn_analysis(data_path: str, output_dir: str, num_matches: int, seed: int, epochs: int, batch_size: int, lr: float):
    print("\nPreparing graph dataset for GCN/GAT analysis...")
    dataset = load_and_process_data(data_path, num_matches=num_matches)
    if not dataset:
        raise RuntimeError("未能构建图神经网络数据集，请检查数据路径和比赛数量。")

    train_set, val_set = split_graph_dataset(dataset, val_ratio=0.2, seed=seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, exclude_keys=["match_meta", "idx_to_player", "node_team"])
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, exclude_keys=["match_meta", "idx_to_player", "node_team"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_channels = dataset[0].x.shape[1]
    out_channels = 3

    gcn_model = GCNModel(in_channels, hidden_channels=64, out_channels=out_channels).to(device)
    gat_model = GATModel(in_channels, hidden_channels=32, out_channels=out_channels).to(device)
    gcn_optimizer = torch.optim.Adam(gcn_model.parameters(), lr=lr, weight_decay=1e-4)
    gat_optimizer = torch.optim.Adam(gat_model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = torch.nn.CrossEntropyLoss()

    history = {"gcn_loss": [], "gat_loss": []}
    for epoch in range(1, epochs + 1):
        gcn_train_loss = train_gnn(gcn_model, train_loader, gcn_optimizer, criterion, device)
        gat_train_loss = train_gnn(gat_model, train_loader, gat_optimizer, criterion, device)
        history["gcn_loss"].append(gcn_train_loss)
        history["gat_loss"].append(gat_train_loss)
        if epoch % max(1, epochs // 5) == 0 or epoch == epochs:
            print(f"Epoch {epoch}/{epochs} | GCN loss {gcn_train_loss:.4f} | GAT loss {gat_train_loss:.4f}")

    y_true_gcn, y_pred_gcn = evaluate_gnn(gcn_model, val_loader, device)
    y_true_gat, y_pred_gat = evaluate_gnn(gat_model, val_loader, device)
    gcn_acc = float(accuracy_score(y_true_gcn, y_pred_gcn))
    gat_acc = float(accuracy_score(y_true_gat, y_pred_gat))
    cm_gcn = confusion_matrix(y_true_gcn, y_pred_gcn, labels=[0, 2, 1])
    cm_gat = confusion_matrix(y_true_gat, y_pred_gat, labels=[0, 2, 1])

    print(f"GCN validation accuracy: {gcn_acc:.4f}")
    print(f"GAT validation accuracy: {gat_acc:.4f}")

    plot_gnn_comparison(history, os.path.join(output_dir, "gnn_training_loss.png"))
    plot_gnn_confusion_matrix(cm_gcn, ["HomeWin", "Draw", "AwayWin"], os.path.join(output_dir, "gcn_confusion_matrix.png"))
    plot_gnn_confusion_matrix(cm_gat, ["HomeWin", "Draw", "AwayWin"], os.path.join(output_dir, "gat_confusion_matrix.png"))
    plot_gat_edge_attention(val_set, gat_model, device, os.path.join(output_dir, "gat_edge_attention.png"))

    return {
        "gcn_accuracy": gcn_acc,
        "gat_accuracy": gat_acc,
        "train_size": len(train_set),
        "val_size": len(val_set),
    }
    graph = nx.DiGraph()
    for event in team_events.itertuples(index=False):
        p1 = getattr(event, "player", None)
        p2 = getattr(event, "player2", None)
        if pd.isna(p1):
            continue
        graph.add_node(str(p1))
        if pd.notna(p2):
            graph.add_node(str(p2))
        if pd.isna(p2) or str(p1) == str(p2):
            continue
        u, v = str(p1), str(p2)
        weight = graph[u][v]["weight"] + 1.0 if graph.has_edge(u, v) else 1.0
        graph.add_edge(u, v, weight=weight)
    return graph


def compute_team_metrics(team_events: pd.DataFrame) -> Tuple[dict, List[dict], nx.DiGraph, Counter]:
    graph = build_interaction_graph(team_events)
    involvement = Counter()
    initiated = Counter()
    received = Counter()
    shots = Counter()
    goals = Counter()
    assists = Counter()

    for event in team_events.itertuples(index=False):
        p1 = getattr(event, "player", None)
        p2 = getattr(event, "player2", None)
        event_type = int(getattr(event, "event_type", 0) or 0)
        is_goal = int(getattr(event, "is_goal", 0) or 0)

        if pd.notna(p1):
            p1 = str(p1)
            involvement[p1] += 1
            initiated[p1] += 1
            if event_type == 1:
                shots[p1] += 1
            if is_goal == 1:
                goals[p1] += 1
        if pd.notna(p2):
            p2 = str(p2)
            involvement[p2] += 1
            received[p2] += 1
            if event_type == 1 and is_goal == 1:
                assists[p2] += 1

    players = sorted(set(involvement) | set(graph.nodes()))
    num_players = len(players)
    edge_count = int(graph.number_of_edges())
    total_interactions = float(sum(data["weight"] for _, _, data in graph.edges(data=True)))
    density = safe_div(edge_count, num_players * max(num_players - 1, 1)) if num_players > 1 else 0.0
    weighted_density = safe_div(total_interactions, num_players * max(num_players - 1, 1)) if num_players > 1 else 0.0
    reciprocity = safe_div(sum(1 for u, v in graph.edges() if graph.has_edge(v, u)), max(edge_count, 1)) if edge_count else 0.0
    clustering = float(nx.average_clustering(graph.to_undirected(), weight="weight")) if num_players > 2 and edge_count > 0 else 0.0

    weighted_degree = dict(graph.degree(weight="weight"))
    top_degree_share = safe_div(max(weighted_degree.values()) if weighted_degree else 0.0, sum(weighted_degree.values()) if weighted_degree else 0.0)

    if edge_count > 0:
        pagerank = nx.pagerank(graph, weight="weight")
    else:
        pagerank = {player: safe_div(1.0, num_players) for player in players}
    pagerank_concentration = max(pagerank.values()) if pagerank else 0.0

    event_count = int(len(team_events))
    shot_count = int((team_events["event_type"] == 1).sum())
    goal_count = int((team_events["is_goal"] == 1).sum())
    set_piece_count = int(team_events["situation"].isin([2, 3, 4]).sum()) if "situation" in team_events.columns else 0
    fast_break_count = int((team_events["fast_break"] == 1).sum()) if "fast_break" in team_events.columns else 0
    first_half_count = int((team_events["time"] <= 45).sum())
    second_half_count = int((team_events["time"] > 45).sum())
    late_event_count = int((team_events["time"] >= 75).sum())

    shot_players = set(team_events.loc[team_events["event_type"] == 1, "player"].dropna().astype(str).tolist())
    goal_players = set(team_events.loc[team_events["is_goal"] == 1, "player"].dropna().astype(str).tolist())

    top_involvement_share = safe_div(max(involvement.values()) if involvement else 0.0, sum(involvement.values()) if involvement else 0.0)
    shot_concentration = safe_div(max(shots.values()) if shots else 0.0, sum(shots.values()) if shots else 0.0)
    goal_concentration = safe_div(max(goals.values()) if goals else 0.0, sum(goals.values()) if goals else 0.0)
    involvement_entropy = normalized_entropy(list(involvement.values()))
    interaction_entropy = normalized_entropy([data["weight"] for _, _, data in graph.edges(data=True)])

    metrics = {
        "num_players": num_players,
        "event_count": event_count,
        "shot_count": shot_count,
        "goal_count": goal_count,
        "set_piece_count": set_piece_count,
        "fast_break_count": fast_break_count,
        "first_half_count": first_half_count,
        "second_half_count": second_half_count,
        "late_event_count": late_event_count,
        "edge_count": edge_count,
        "total_interactions": total_interactions,
        "edge_density": density,
        "weighted_density": weighted_density,
        "reciprocity": reciprocity,
        "clustering": clustering,
        "pagerank_concentration": pagerank_concentration,
        "top_degree_share": top_degree_share,
        "top_involvement_share": top_involvement_share,
        "shot_concentration": shot_concentration,
        "goal_concentration": goal_concentration,
        "involvement_entropy": involvement_entropy,
        "interaction_entropy": interaction_entropy,
        "shot_rate": safe_div(shot_count, event_count),
        "goal_conversion": safe_div(goal_count, max(shot_count, 1)),
        "set_piece_rate": safe_div(set_piece_count, event_count),
        "fast_break_rate": safe_div(fast_break_count, event_count),
        "late_pressure": safe_div(late_event_count, event_count),
        "second_half_share": safe_div(second_half_count, event_count),
        "shot_player_diversity": safe_div(len(shot_players), max(shot_count, 1)),
        "goal_player_diversity": safe_div(len(goal_players), max(goal_count, 1)),
    }

    player_rows = []
    for player in players:
        player_rows.append(
            {
                "player": player,
                "involvement": involvement.get(player, 0),
                "initiated": initiated.get(player, 0),
                "received": received.get(player, 0),
                "shots": shots.get(player, 0),
                "goals": goals.get(player, 0),
                "assists": assists.get(player, 0),
                "pagerank": pagerank.get(player, 0.0),
                "involvement_share": safe_div(involvement.get(player, 0), max(sum(involvement.values()), 1)),
            }
        )

    return metrics, player_rows, graph, involvement


def build_analysis_tables(events_df: pd.DataFrame, ginf_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    event_groups = {match_id: df.copy() for match_id, df in events_df.groupby("id_odsp")}
    team_rows = []
    player_rows = []
    match_rows = []

    selected_matches = 0
    for match in ginf_df.itertuples(index=False):
        match_id = match.id_odsp
        if match_id not in event_groups:
            continue
        match_events = event_groups[match_id]
        home_team = str(match.ht)
        away_team = str(match.at)
        home_events = match_events[match_events["event_team"] == home_team].copy()
        away_events = match_events[match_events["event_team"] == away_team].copy()

        if len(home_events) < 12 or len(away_events) < 12:
            continue

        home_metrics, home_players, _, _ = compute_team_metrics(home_events)
        away_metrics, away_players, _, _ = compute_team_metrics(away_events)

        match_outcome = get_match_outcome(int(match.fthg), int(match.ftag))
        home_result = get_team_result(True, int(match.fthg), int(match.ftag))
        away_result = get_team_result(False, int(match.fthg), int(match.ftag))

        home_row = {
            "match_id": match_id,
            "team_name": home_team,
            "opponent_name": away_team,
            "is_home": 1,
            "team_result": home_result,
            "match_outcome": match_outcome,
            "league": str(match.league),
            "season": str(match.season),
            "date": str(match.date),
            **home_metrics,
        }
        away_row = {
            "match_id": match_id,
            "team_name": away_team,
            "opponent_name": home_team,
            "is_home": 0,
            "team_result": away_result,
            "match_outcome": match_outcome,
            "league": str(match.league),
            "season": str(match.season),
            "date": str(match.date),
            **away_metrics,
        }

        diff_metrics = [
            "event_count",
            "shot_count",
            "goal_count",
            "set_piece_count",
            "fast_break_count",
            "late_event_count",
            "edge_density",
            "weighted_density",
            "reciprocity",
            "clustering",
            "pagerank_concentration",
            "top_involvement_share",
            "interaction_entropy",
            "goal_conversion",
            "shot_rate",
        ]
        for metric in diff_metrics:
            home_row[f"{metric}_diff"] = float(home_row[metric] - away_row[metric])
            away_row[f"{metric}_diff"] = float(away_row[metric] - home_row[metric])

        team_rows.extend([home_row, away_row])

        for row in home_players:
            player_rows.append(
                {
                    "match_id": match_id,
                    "team_name": home_team,
                    "is_home": 1,
                    "team_result": home_result,
                    "league": str(match.league),
                    "season": str(match.season),
                    **row,
                }
            )
        for row in away_players:
            player_rows.append(
                {
                    "match_id": match_id,
                    "team_name": away_team,
                    "is_home": 0,
                    "team_result": away_result,
                    "league": str(match.league),
                    "season": str(match.season),
                    **row,
                }
            )

        match_rows.append(
            {
                "match_id": match_id,
                "home_team": home_team,
                "away_team": away_team,
                "league": str(match.league),
                "season": str(match.season),
                "match_outcome": match_outcome,
                "score": f"{int(match.fthg)}-{int(match.ftag)}",
                "events_diff": float(home_metrics["event_count"] - away_metrics["event_count"]),
                "shots_diff": float(home_metrics["shot_count"] - away_metrics["shot_count"]),
                "goals_diff": float(home_metrics["goal_count"] - away_metrics["goal_count"]),
                "fast_breaks_diff": float(home_metrics["fast_break_count"] - away_metrics["fast_break_count"]),
                "set_pieces_diff": float(home_metrics["set_piece_count"] - away_metrics["set_piece_count"]),
                "late_events_diff": float(home_metrics["late_event_count"] - away_metrics["late_event_count"]),
                "weighted_density_diff": float(home_metrics["weighted_density"] - away_metrics["weighted_density"]),
                "reciprocity_diff": float(home_metrics["reciprocity"] - away_metrics["reciprocity"]),
                "clustering_diff": float(home_metrics["clustering"] - away_metrics["clustering"]),
                "pagerank_concentration_diff": float(home_metrics["pagerank_concentration"] - away_metrics["pagerank_concentration"]),
                "top_involvement_share_diff": float(home_metrics["top_involvement_share"] - away_metrics["top_involvement_share"]),
                "interaction_entropy_diff": float(home_metrics["interaction_entropy"] - away_metrics["interaction_entropy"]),
                "home_edge_density": float(home_metrics["edge_density"]),
                "away_edge_density": float(away_metrics["edge_density"]),
                "home_weighted_density": float(home_metrics["weighted_density"]),
                "away_weighted_density": float(away_metrics["weighted_density"]),
            }
        )
        selected_matches += 1

    team_df = pd.DataFrame(team_rows)
    player_df = pd.DataFrame(player_rows)
    match_df = pd.DataFrame(match_rows)
    print(f"Constructed explanation tables from {selected_matches} matches.")
    return team_df, player_df, match_df


def summarize_player_impact(player_df: pd.DataFrame, min_appearances: int) -> pd.DataFrame:
    if player_df.empty:
        return pd.DataFrame()

    grouped = player_df.groupby("player").agg(
        appearances=("match_id", "nunique"),
        avg_involvement=("involvement", "mean"),
        avg_shots=("shots", "mean"),
        avg_goals=("goals", "mean"),
        avg_assists=("assists", "mean"),
        avg_pagerank=("pagerank", "mean"),
        avg_involvement_share=("involvement_share", "mean"),
        win_rate=("team_result", lambda s: float((s == "Win").mean())),
        draw_rate=("team_result", lambda s: float((s == "Draw").mean())),
        loss_rate=("team_result", lambda s: float((s == "Loss").mean())),
    )
    grouped = grouped.reset_index()
    grouped = grouped[grouped["appearances"] >= min_appearances].copy()
    if grouped.empty:
        return grouped

    grouped["impact_score"] = (
        zscore_series(grouped["avg_pagerank"])
        + zscore_series(grouped["avg_goals"])
        + zscore_series(grouped["avg_assists"])
        + zscore_series(grouped["avg_involvement_share"])
        + zscore_series(np.log1p(grouped["appearances"]))
    ) / 5.0
    grouped = grouped.sort_values(["impact_score", "win_rate"], ascending=False)
    return grouped


def summarize_key_factors(team_df: pd.DataFrame, match_df: pd.DataFrame, player_summary: pd.DataFrame) -> dict:
    win_df = team_df[team_df["team_result"] == "Win"]
    loss_df = team_df[team_df["team_result"] == "Loss"]
    draw_df = team_df[team_df["team_result"] == "Draw"]

    factor_metrics = [
        "shot_count_diff",
        "goal_count_diff",
        "fast_break_count_diff",
        "late_event_count_diff",
        "weighted_density_diff",
        "reciprocity_diff",
        "clustering_diff",
        "interaction_entropy_diff",
        "goal_conversion_diff",
    ]

    factor_map = {
        "shot_count_diff": "Shot Volume Advantage",
        "goal_count_diff": "Goal Event Advantage",
        "fast_break_count_diff": "Fast Break Advantage",
        "late_event_count_diff": "Late Match Pressure Advantage",
        "weighted_density_diff": "Interaction Density Advantage",
        "reciprocity_diff": "Reciprocity Advantage",
        "clustering_diff": "Clustering Advantage",
        "interaction_entropy_diff": "Interaction Entropy Advantage",
        "goal_conversion_diff": "Finishing Efficiency Advantage",
    }

    effect_rows = []
    for metric in factor_metrics:
        win_mean = float(win_df[metric].mean()) if not win_df.empty else 0.0
        draw_mean = float(draw_df[metric].mean()) if not draw_df.empty else 0.0
        loss_mean = float(loss_df[metric].mean()) if not loss_df.empty else 0.0
        pooled_std = float(team_df[metric].std()) if metric in team_df else 0.0
        score = safe_div(win_mean - loss_mean, pooled_std if pooled_std > 1e-9 else 1.0)
        effect_rows.append({"metric": factor_map[metric], "win_minus_loss_effect": score})

    top_factors = sorted(effect_rows, key=lambda x: abs(x["win_minus_loss_effect"]), reverse=True)[:5]

    home_share = team_df.groupby("is_home")["team_result"].value_counts(normalize=True).unstack(fill_value=0.0)
    home_win_rate = float(home_share.loc[1, "Win"]) if 1 in home_share.index and "Win" in home_share.columns else 0.0
    away_win_rate = float(home_share.loc[0, "Win"]) if 0 in home_share.index and "Win" in home_share.columns else 0.0

    representative_players = []
    if not player_summary.empty:
        for row in player_summary.head(8).itertuples(index=False):
            representative_players.append(
                {
                    "player": row.player,
                    "appearances": int(row.appearances),
                    "win_rate": float(row.win_rate),
                    "impact_score": float(row.impact_score),
                }
            )

    outcome_summary = {}
    for outcome in MATCH_OUTCOMES:
        df = match_df[match_df["match_outcome"] == outcome]
        outcome_summary[outcome] = {
            "count": int(len(df)),
            "mean_shots_diff": float(df["shots_diff"].mean()) if not df.empty else 0.0,
            "mean_weighted_density_diff": float(df["weighted_density_diff"].mean()) if not df.empty else 0.0,
            "mean_late_events_diff": float(df["late_events_diff"].mean()) if not df.empty else 0.0,
        }

    return {
        "num_matches": int(match_df["match_id"].nunique()),
        "num_team_observations": int(len(team_df)),
        "home_team_win_rate": home_win_rate,
        "away_team_win_rate": away_win_rate,
        "top_result_drivers": top_factors,
        "representative_players": representative_players,
        "outcome_summary": outcome_summary,
    }


def save_analysis_report(output_dir: str, summary: dict, team_df: pd.DataFrame, match_df: pd.DataFrame, player_summary: pd.DataFrame):
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "interpretability_summary.json")
    txt_path = os.path.join(output_dir, "interpretability_report.txt")
    team_csv = os.path.join(output_dir, "team_explanation_table.csv")
    match_csv = os.path.join(output_dir, "match_explanation_table.csv")
    player_csv = os.path.join(output_dir, "player_impact_table.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [
        "=== Interpretability Summary ===",
        f"num_matches: {summary['num_matches']}",
        f"num_team_observations: {summary['num_team_observations']}",
        f"home_team_win_rate: {summary['home_team_win_rate']:.4f}",
        f"away_team_win_rate: {summary['away_team_win_rate']:.4f}",
        "",
        "=== Top Result Drivers (Win vs Loss) ===",
    ]
    for row in summary["top_result_drivers"]:
        lines.append(f"{row['metric']}: effect={row['win_minus_loss_effect']:.4f}")

    lines.extend(["", "=== Representative Players ==="])
    for row in summary["representative_players"]:
        lines.append(
            f"{row['player']}: appearances={row['appearances']}, win_rate={row['win_rate']:.4f}, impact_score={row['impact_score']:.4f}"
        )

    if "gnn_summary" in summary:
        lines.extend(["", "=== GCN / GAT Validation Summary ==="])
        gnn_summary = summary["gnn_summary"]
        lines.append(f"train_size: {gnn_summary.get('train_size', 0)}")
        lines.append(f"val_size: {gnn_summary.get('val_size', 0)}")
        lines.append(f"gcn_accuracy: {gnn_summary.get('gcn_accuracy', 0.0):.4f}")
        lines.append(f"gat_accuracy: {gnn_summary.get('gat_accuracy', 0.0):.4f}")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    team_df.to_csv(team_csv, index=False, encoding="utf-8")
    match_df.to_csv(match_csv, index=False, encoding="utf-8")
    player_summary.to_csv(player_csv, index=False, encoding="utf-8")
    return json_path, txt_path, team_csv, match_csv, player_csv


def plot_home_away_explanation(team_df: pd.DataFrame, save_path: str):
    venue_labels = {1: "Home Teams", 0: "Away Teams"}
    share = team_df.groupby("is_home")["team_result"].value_counts(normalize=True).unstack(fill_value=0.0)
    metrics = ["shot_count_diff", "weighted_density_diff", "late_event_count_diff"]
    metric_labels = ["Shots Diff", "Interaction Density Diff", "Late Events Diff"]
    metric_means = team_df.groupby("is_home")[metrics].mean().reindex([1, 0]).fillna(0.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    bottom = np.zeros(2, dtype=np.float64)
    x = np.arange(2)
    for result in TEAM_RESULTS:
        values = np.array([share.loc[idx, result] if idx in share.index and result in share.columns else 0.0 for idx in [1, 0]])
        axes[0].bar(x, values, bottom=bottom, label=result, color=TEAM_RESULT_COLORS[result])
        bottom += values
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([venue_labels[1], venue_labels[0]])
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel("Share")
    axes[0].set_title("Outcome Share by Venue")
    axes[0].legend()

    width = 0.23
    for i, label in enumerate(metric_labels):
        axes[1].bar(x + (i - 1) * width, metric_means.iloc[:, i], width=width, label=label)
    axes[1].axhline(0.0, color="black", linewidth=1)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([venue_labels[1], venue_labels[0]])
    axes[1].set_ylabel("Team - Opponent")
    axes[1].set_title("Average Structural Advantage by Venue")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_event_profile_by_result(team_df: pd.DataFrame, save_path: str):
    metrics = ["shot_rate", "goal_conversion", "fast_break_rate", "set_piece_rate", "late_pressure", "second_half_share"]
    labels = ["Shot Rate", "Goal Conv.", "Fast Break", "Set Piece", "Late Pressure", "2H Share"]
    means = team_df.groupby("team_result")[metrics].mean().reindex(TEAM_RESULTS).fillna(0.0)
    x = np.arange(len(labels))
    width = 0.23

    fig, ax = plt.subplots(figsize=(11.8, 5.0))
    for idx, result in enumerate(TEAM_RESULTS):
        ax.bar(x + (idx - 1) * width, means.loc[result], width=width, label=result, color=TEAM_RESULT_COLORS[result])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, max(0.45, float(means.to_numpy().max()) * 1.2))
    ax.set_ylabel("Average Rate")
    ax.set_title("Event Profile by Team Result")
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_graph_profile_by_result(team_df: pd.DataFrame, save_path: str):
    metrics = ["edge_density", "weighted_density", "reciprocity", "clustering", "pagerank_concentration", "interaction_entropy"]
    labels = ["Density", "Weighted Density", "Reciprocity", "Clustering", "Top PageRank", "Interaction Entropy"]
    means = team_df.groupby("team_result")[metrics].mean().reindex(TEAM_RESULTS).fillna(0.0)
    x = np.arange(len(labels))
    width = 0.23

    fig, ax = plt.subplots(figsize=(12.5, 5.0))
    for idx, result in enumerate(TEAM_RESULTS):
        ax.bar(x + (idx - 1) * width, means.loc[result], width=width, label=result, color=TEAM_RESULT_COLORS[result])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("Average Value")
    ax.set_title("Interaction Graph Profile by Team Result")
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_match_outcome_drivers(match_df: pd.DataFrame, save_path: str):
    metrics = [
        "shots_diff",
        "goals_diff",
        "fast_breaks_diff",
        "late_events_diff",
        "weighted_density_diff",
        "reciprocity_diff",
        "clustering_diff",
        "interaction_entropy_diff",
    ]
    labels = [
        "Shots",
        "Goals",
        "Fast Breaks",
        "Late Events",
        "Weighted Density",
        "Reciprocity",
        "Clustering",
        "Interaction Entropy",
    ]
    plot_df = match_df[["match_outcome"] + metrics].copy()
    for metric in metrics:
        plot_df[metric] = zscore_series(plot_df[metric])
    means = plot_df.groupby("match_outcome")[metrics].mean().reindex(MATCH_OUTCOMES).fillna(0.0)
    x = np.arange(len(labels))
    width = 0.24

    fig, ax = plt.subplots(figsize=(13.0, 5.2))
    for idx, outcome in enumerate(MATCH_OUTCOMES):
        ax.bar(x + (idx - 1) * width, means.loc[outcome], width=width, label=outcome, color=OUTCOME_COLORS[outcome])
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Standardized Home - Away Difference")
    ax.set_title("Which Match-Level Factors Align with Home Win / Draw / Away Win")
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_factor_heatmap(team_df: pd.DataFrame, save_path: str):
    metrics = [
        ("shot_count_diff", "Shot Volume"),
        ("goal_count_diff", "Goal Events"),
        ("fast_break_count_diff", "Fast Breaks"),
        ("late_event_count_diff", "Late Pressure"),
        ("weighted_density_diff", "Weighted Density"),
        ("reciprocity_diff", "Reciprocity"),
        ("clustering_diff", "Clustering"),
        ("interaction_entropy_diff", "Interaction Entropy"),
        ("goal_conversion_diff", "Finishing Efficiency"),
    ]
    groups = {
        "Win - Loss": ("Win", "Loss"),
        "Win - Draw": ("Win", "Draw"),
        "Draw - Loss": ("Draw", "Loss"),
    }
    heatmap = np.zeros((len(metrics), len(groups)), dtype=np.float64)

    for i, (metric, _) in enumerate(metrics):
        series_std = float(team_df[metric].std())
        denom = series_std if series_std > 1e-9 else 1.0
        for j, (_, (left, right)) in enumerate(groups.items()):
            left_mean = float(team_df.loc[team_df["team_result"] == left, metric].mean())
            right_mean = float(team_df.loc[team_df["team_result"] == right, metric].mean())
            heatmap[i, j] = (left_mean - right_mean) / denom

    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    im = ax.imshow(heatmap, cmap="coolwarm", aspect="auto")
    fig.colorbar(im, ax=ax, label="Standardized Difference")
    ax.set_xticks(np.arange(len(groups)))
    ax.set_yticks(np.arange(len(metrics)))
    ax.set_xticklabels(list(groups.keys()))
    ax.set_yticklabels([label for _, label in metrics])
    ax.set_title("Effect Size Heatmap for Result Drivers")

    for i in range(heatmap.shape[0]):
        for j in range(heatmap.shape[1]):
            ax.text(j, i, f"{heatmap[i, j]:.2f}", ha="center", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_player_impact_scatter(player_summary: pd.DataFrame, save_path: str):
    if player_summary.empty:
        return
    top_for_labels = player_summary.head(min(10, len(player_summary)))
    fig, ax = plt.subplots(figsize=(9.0, 6.0))
    sizes = 30 + 14 * np.sqrt(player_summary["appearances"].to_numpy())
    scatter = ax.scatter(
        player_summary["avg_pagerank"],
        player_summary["win_rate"],
        s=sizes,
        c=player_summary["impact_score"],
        cmap="viridis",
        alpha=0.75,
        edgecolors="black",
        linewidths=0.4,
    )
    for row in top_for_labels.itertuples(index=False):
        ax.text(row.avg_pagerank, row.win_rate, row.player, fontsize=8, alpha=0.85)
    fig.colorbar(scatter, ax=ax, label="Impact Score")
    ax.set_xlabel("Average PageRank")
    ax.set_ylabel("Win Rate")
    ax.set_title("Player Influence, Centrality, and Winning Tendency")

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_top_players(player_summary: pd.DataFrame, save_path: str, top_n: int = 12):
    if player_summary.empty:
        return
    plot_df = player_summary.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    bars = ax.barh(plot_df["player"], plot_df["impact_score"], color="#4e79a7")
    ax.set_xlabel("Impact Score")
    ax.set_title("Top Players by Relational Impact Score")
    for bar, row in zip(bars, plot_df.itertuples(index=False)):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2, f"win={row.win_rate:.2f}", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_network_case_examples(events_df: pd.DataFrame, ginf_df: pd.DataFrame, save_path: str):
    counts = events_df.groupby("id_odsp").size().reset_index(name="event_count")
    merged = ginf_df.merge(counts, on="id_odsp", how="inner")
    if merged.empty:
        return
    merged["match_outcome"] = merged.apply(lambda row: get_match_outcome(int(row["fthg"]), int(row["ftag"])), axis=1)

    selected_rows = []
    for outcome in MATCH_OUTCOMES:
        subset = merged[merged["match_outcome"] == outcome].sort_values("event_count", ascending=False)
        if not subset.empty:
            selected_rows.append(subset.iloc[0])
    if not selected_rows:
        return

    fig, axes = plt.subplots(1, len(selected_rows), figsize=(6.2 * len(selected_rows), 5.5))
    if len(selected_rows) == 1:
        axes = [axes]

    for ax, row in zip(axes, selected_rows):
        match_events = events_df[events_df["id_odsp"] == row["id_odsp"]]
        graph = nx.DiGraph()
        node_sizes = Counter()

        for team_name, color in [(row["ht"], "#4e79a7"), (row["at"], "#f28e2b")]:
            team_events = match_events[match_events["event_team"] == team_name]
            team_graph = build_interaction_graph(team_events)
            for node in team_graph.nodes():
                graph.add_node(node, team=team_name, color=color)
            for u, v, data in team_graph.edges(data=True):
                graph.add_edge(u, v, weight=data["weight"], team=team_name, color=color)
            for event in team_events.itertuples(index=False):
                if pd.notna(event.player):
                    node_sizes[str(event.player)] += 1
                if pd.notna(event.player2):
                    node_sizes[str(event.player2)] += 1

        if graph.number_of_nodes() == 0:
            ax.axis("off")
            continue

        pos = nx.spring_layout(graph, weight="weight", seed=42)
        nx.draw_networkx_edges(
            graph,
            pos,
            ax=ax,
            edge_color=[data["color"] for _, _, data in graph.edges(data=True)],
            alpha=0.22,
            arrows=False,
            width=[0.3 + 0.35 * data["weight"] for _, _, data in graph.edges(data=True)],
        )
        nx.draw_networkx_nodes(
            graph,
            pos,
            ax=ax,
            node_color=[graph.nodes[node]["color"] for node in graph.nodes()],
            node_size=[60 + 25 * node_sizes.get(node, 1) for node in graph.nodes()],
            alpha=0.9,
        )
        label_nodes = sorted(node_sizes.items(), key=lambda x: x[1], reverse=True)[:6]
        labels = {node: node for node, _ in label_nodes if node in graph.nodes()}
        nx.draw_networkx_labels(graph, pos, labels=labels, font_size=7, ax=ax)
        ax.set_title(f"{row['ht']} {int(row['fthg'])}-{int(row['ftag'])} {row['at']}\n{row['match_outcome']}")
        ax.axis("off")

    fig.suptitle("Representative Interaction Networks by Match Outcome")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Explainable graph-based football match analysis")
    parser.add_argument("--num-matches", type=int, default=3000)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-player-appearances", type=int, default=10)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--run-gnn", action="store_true", help="Run GCN and GAT training and visualization")
    parser.add_argument("--gnn-epochs", type=int, default=12, help="Number of epochs for graph neural network training")
    parser.add_argument("--gnn-batch-size", type=int, default=32, help="Batch size for GNN training")
    parser.add_argument("--gnn-lr", type=float, default=0.002, help="Learning rate for GNN training")
    args = parser.parse_args()

    set_seed(args.seed)
    configure_plot_style()

    if args.data_path:
        data_path = args.data_path
    else:
        if args.no_download:
            raise ValueError("--no-download requires --data-path")
        data_path = download_data()

    print(f"Loading raw event data from: {data_path}")
    events_df, ginf_df = load_raw_data(data_path, num_matches=args.num_matches)
    print(f"Selected matches: {len(ginf_df)}")
    print(f"Selected events: {len(events_df)}")

    team_df, player_df, match_df = build_analysis_tables(events_df, ginf_df)
    if team_df.empty or match_df.empty:
        raise RuntimeError("No valid match/team analysis records were constructed.")

    player_summary = summarize_player_impact(player_df, min_appearances=args.min_player_appearances)
    summary = summarize_key_factors(team_df, match_df, player_summary)

    os.makedirs(args.output_dir, exist_ok=True)
    report_json, report_txt, team_csv, match_csv, player_csv = save_analysis_report(
        args.output_dir, summary, team_df, match_df, player_summary
    )

    print("\nGenerating explainable analysis figures...")
    plot_home_away_explanation(team_df, os.path.join(args.output_dir, "home_away_explanation.png"))
    plot_event_profile_by_result(team_df, os.path.join(args.output_dir, "event_profile_by_result.png"))
    plot_graph_profile_by_result(team_df, os.path.join(args.output_dir, "graph_profile_by_result.png"))
    plot_match_outcome_drivers(match_df, os.path.join(args.output_dir, "match_outcome_drivers.png"))
    plot_factor_heatmap(team_df, os.path.join(args.output_dir, "factor_effect_heatmap.png"))
    plot_player_impact_scatter(player_summary, os.path.join(args.output_dir, "player_impact_scatter.png"))
    plot_top_players(player_summary, os.path.join(args.output_dir, "top_player_impact.png"))
    plot_network_case_examples(events_df, ginf_df, os.path.join(args.output_dir, "network_case_examples.png"))

    if args.run_gnn:
        gnn_summary = run_gnn_analysis(
            data_path=data_path,
            output_dir=args.output_dir,
            num_matches=args.num_matches,
            seed=args.seed,
            epochs=args.gnn_epochs,
            batch_size=args.gnn_batch_size,
            lr=args.gnn_lr,
        )
        summary["gnn_summary"] = gnn_summary
        save_analysis_report(args.output_dir, summary, team_df, match_df, player_summary)
        print(f"- {os.path.join(args.output_dir, 'gnn_training_loss.png')}")
        print(f"- {os.path.join(args.output_dir, 'gcn_confusion_matrix.png')}")
        print(f"- {os.path.join(args.output_dir, 'gat_confusion_matrix.png')}")
        print(f"- {os.path.join(args.output_dir, 'gat_edge_attention.png')}")

    print("\nSaved explainability artifacts:")
    print(f"- {report_json}")
    print(f"- {report_txt}")
    print(f"- {team_csv}")
    print(f"- {match_csv}")
    print(f"- {player_csv}")
    print(f"- {os.path.join(args.output_dir, 'home_away_explanation.png')}")
    print(f"- {os.path.join(args.output_dir, 'event_profile_by_result.png')}")
    print(f"- {os.path.join(args.output_dir, 'graph_profile_by_result.png')}")
    print(f"- {os.path.join(args.output_dir, 'match_outcome_drivers.png')}")
    print(f"- {os.path.join(args.output_dir, 'factor_effect_heatmap.png')}")
    print(f"- {os.path.join(args.output_dir, 'player_impact_scatter.png')}")
    print(f"- {os.path.join(args.output_dir, 'top_player_impact.png')}")
    print(f"- {os.path.join(args.output_dir, 'network_case_examples.png')}")

    print("\nInterpretability-focused football analysis complete.")


if __name__ == "__main__":
    main()
