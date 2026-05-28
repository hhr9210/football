"""
GAT-Based Attack Pattern Analysis (Improved)
============================================
改进版：更合理的数据处理和可视化
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from collections import Counter, defaultdict
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, Arc
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings('ignore')

# ============ 配置 ============
DATA_PATH = r'd:\desktop\soccer\new - 副本\dataset'
OUTPUT_PATH = r'd:\desktop\soccer\new - 副本\outputs_attack_routes'

# ============ GAT 模型 ============
class SimpleGAT(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, heads=3):
        super(SimpleGAT, self).__init__()
        self.gat1 = GATConv(in_dim, hidden_dim, heads=heads, concat=True, dropout=0.2)
        self.gat2 = GATConv(hidden_dim * heads, out_dim, heads=1, concat=False, dropout=0.2)

    def forward(self, x, edge_index):
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.gat2(x, edge_index)
        return x


# ============ 数据加载 ============
def load_data():
    events_df = pd.read_csv(os.path.join(DATA_PATH, 'events.csv'))
    ginf_df = pd.read_csv(os.path.join(DATA_PATH, 'ginf.csv'))
    return events_df, ginf_df


def find_club_matches(ginf_df, club_name, events_df=None, limit_matches=None):
    """查找俱乐部比赛，可选限制数量"""
    matches = ginf_df[
        (ginf_df['ht'].str.lower().str.contains(club_name.lower())) |
        (ginf_df['at'].str.lower().str.contains(club_name.lower()))
    ]
    match_ids = matches['id_odsp'].values

    # 过滤掉没有event数据的比赛
    if events_df is not None:
        valid_ids = set(events_df['id_odsp'].unique())
        match_ids = [m for m in match_ids if m in valid_ids]

    if limit_matches and len(match_ids) > limit_matches:
        return match_ids[:limit_matches]
    return match_ids


# ============ 图构建 ============
def build_team_graph(events_df, match_ids, club_name, min_passes=2, top_n_players=5):
    """
    改进版图构建：
    - 只保留传球次数最多的核心球员
    - 只保留达到最小传球次数的边
    """
    club_events = events_df[
        (events_df['id_odsp'].isin(match_ids)) &
        (events_df['event_team'].str.lower().str.contains(club_name.lower()))
    ]

    # 统计传球对和每个球员的总传球数
    passing_pairs = defaultdict(int)
    player_passes = defaultdict(int)
    player_shots = defaultdict(int)
    player_locs = defaultdict(list)

    for _, event in club_events.iterrows():
        p1 = event.get('player')
        p2 = event.get('player2')
        loc = event.get('location')
        event_type = event.get('event_type')

        if pd.notna(p1) and pd.notna(p2) and p1 != p2:
            key = (p1.strip().lower(), p2.strip().lower())
            passing_pairs[key] += 1
            player_passes[p1] += 1

        if pd.notna(loc):
            if pd.notna(p1):
                player_locs[p1].append(int(loc))
            if pd.notna(p2):
                player_locs[p2].append(int(loc))

        if event_type == 1 and pd.notna(p1):  # Shot
            player_shots[p1] += 1

    # 找出传球最多的top_n球员
    top_players = sorted(player_passes.items(), key=lambda x: x[1], reverse=True)[:top_n_players]
    top_player_names = [p[0] for p in top_players]
    player_to_idx = {p: i for i, p in enumerate(top_player_names)}

    print(f"    Top {len(top_player_names)} players selected")

    # 构建边（只在top球员之间）- 放宽条件
    edges = []
    weights = []

    for (p1, p2), count in passing_pairs.items():
        if p1 in player_to_idx and p2 in player_to_idx:
            src, dst = player_to_idx[p1], player_to_idx[p2]
            edges.append([src, dst])
            edges.append([dst, src])
            weights.append(count)
            weights.append(count)

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_weights = torch.tensor(weights, dtype=torch.float)

    # 节点特征
    node_features = []
    for player in top_player_names:
        n_passes = player_passes.get(player, 0)
        n_shots = player_shots.get(player, 0)
        locs = player_locs.get(player, [])

        # 平均位置（简化）
        avg_loc = np.mean(locs) if locs else 50

        # 角色推断
        role_scores = [0, 0, 0, 0]  # GK, DEF, MID, FWD

        # 基于传球和射门比例推断
        if n_shots > 20:
            role_scores[3] = 1  # 前锋
        elif n_passes > 300:
            role_scores[1] = 0.3
            role_scores[2] = 0.7  # 中场
        elif n_passes > 150:
            role_scores[2] = 0.8  # 中场
        else:
            role_scores[1] = 0.6
            role_scores[2] = 0.4  # 后卫

        # 特征: [传球数/最大传球, 射门数/最大射门, 位置/100, 角色得分]
        max_passes = top_players[0][1] if top_players else 1
        features = [
            n_passes / max_passes,
            n_shots / max(n_shots for _, n_shots in top_players) if max(n_shots for _, n_shots in top_players) > 0 else 0,
            avg_loc / 100,
        ] + role_scores

        node_features.append(features)

    node_features = torch.tensor(node_features, dtype=torch.float)

    return top_player_names, edge_index, edge_weights, node_features, player_passes, player_shots


# ============ GAT 训练 ============
def train_gat(node_features, edge_index, edge_weights, hidden_dim=16, out_dim=8, epochs=80):
    """训练GAT并返回embeddings"""
    num_nodes = node_features.size(0)

    model = SimpleGAT(
        in_dim=node_features.size(1),
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        heads=3
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)

    # 归一化边权重
    if edge_weights.max() > 0:
        edge_weights_norm = edge_weights / edge_weights.max()
    else:
        edge_weights_norm = edge_weights

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()

        embeddings = model(node_features, edge_index)

        # 图自编码器损失
        adj = torch.zeros(num_nodes, num_nodes)
        adj[edge_index[0], edge_index[1]] = 1.0

        # 重建邻接
        recon = torch.sigmoid(torch.mm(embeddings, embeddings.t()))

        # 加权损失
        loss = F.binary_cross_entropy(recon, adj)
        loss += 0.01 * torch.mean(torch.norm(embeddings, dim=1))

        loss.backward()
        optimizer.step()

        if epoch % 40 == 0:
            print(f"      Loss: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        embeddings = model(node_features, edge_index).numpy()

    return embeddings


# ============ 进攻模式分析 ============
def analyze_formations(embeddings, player_names, edge_index, player_passes, player_shots, n_clusters=3):
    """分析进攻阵型和角色"""
    # 基于embeddings聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)

    # 计算每个球员的传球和射门比例
    player_stats = []
    for i, p in enumerate(player_names):
        passes = player_passes.get(p, 0)
        shots = player_shots.get(p, 0)
        total = passes + shots * 5  # 射门权重更高
        if total > 0:
            pass_ratio = passes / total
            shot_ratio = (shots * 5) / total
        else:
            pass_ratio, shot_ratio = 0.5, 0.5
        player_stats.append((p, passes, shots, pass_ratio, shot_ratio, i))

    # 分析每个聚类的特征
    cluster_info = []
    cluster_stats = []

    for i in range(n_clusters):
        mask = labels == i
        players = [player_names[j] for j in range(len(player_names)) if labels[j] == i]
        stats_in_cluster = [s for s in player_stats if labels[s[5]] == i]

        # 计算该聚类的平均传球和射门
        avg_passes = np.mean([s[1] for s in stats_in_cluster]) if stats_in_cluster else 0
        avg_shots = np.mean([s[2] for s in stats_in_cluster]) if stats_in_cluster else 0
        avg_pass_ratio = np.mean([s[3] for s in stats_in_cluster]) if stats_in_cluster else 0.5

        cluster_stats.append((avg_pass_ratio, avg_passes, avg_shots))

        # 聚类命名：按传球比例排序
        cluster_info.append({
            'id': i,
            'players': players,
            'avg_passes': avg_passes,
            'avg_shots': avg_shots,
            'avg_pass_ratio': avg_pass_ratio
        })

    # 按传球比例排序，给出合理的角色名
    cluster_info = sorted(cluster_info, key=lambda x: x['avg_pass_ratio'], reverse=True)

    role_names = ['Playmaker', 'Attacker', 'Connector']
    if n_clusters == 4:
        role_names = ['Playmaker', 'Attacker', 'Connector', 'Support']

    for i, info in enumerate(cluster_info):
        info['id'] = i
        info['role'] = role_names[i] if i < len(role_names) else 'Support'

    # 重建 labels 到新ID的映射
    new_labels = np.zeros_like(labels)
    for info in cluster_info:
        for j, name in enumerate(player_names):
            if name in info['players']:
                new_labels[j] = info['id']

    return new_labels, cluster_info


# ============ 可视化 ============
def draw_pitch_simple(ax, color='#1a3a1a'):
    """绘制简洁球场"""
    ax.set_facecolor(color)
    ax.plot([0, 100], [0, 0], 'w-', lw=2)
    ax.plot([0, 100], [64, 64], 'w-', lw=2)
    ax.plot([0, 0], [0, 64], 'w-', lw=2)
    ax.plot([100, 100], [0, 64], 'w-', lw=2)
    ax.plot([50, 50], [0, 64], 'w--', lw=1.5, alpha=0.4)
    ax.add_patch(Circle((50, 32), 9.15, fill=False, edgecolor='white', lw=1.5, alpha=0.5))
    ax.add_patch(patches.Rectangle((0, 20), 16.5, 24, fill=False, edgecolor='white', lw=1.5))
    ax.add_patch(patches.Rectangle((83.5, 20), 16.5, 24, fill=False, edgecolor='white', lw=1.5))
    ax.set_xlim(-5, 105)
    ax.set_ylim(-3, 67)
    ax.set_aspect('equal')
    ax.axis('off')


def visualize_team_gat(team_name, player_names, embeddings, labels, cluster_info,
                       edge_index, edge_weights, player_passes, player_shots, save_path):
    """可视化GAT分析结果"""
    fig = plt.figure(figsize=(22, 16), facecolor='#0a0a15')

    # 颜色映射
    role_colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    role_names = [c['role'] for c in cluster_info]

    # ========== 1. 传球网络图 (上半大图) ==========
    ax1 = fig.add_subplot(2, 2, 1)
    draw_pitch_simple(ax1, '#0f1923')

    # 计算节点位置（基于embeddings的t-SNE降维 + 投影到球场）
    if len(embeddings) > 2:
        pca = PCA(n_components=2)
        pos_2d = pca.fit_transform(embeddings)
    else:
        pos_2d = embeddings[:, :2]

    # 归一化到球场坐标
    x_coords = 20 + (pos_2d[:, 0] - pos_2d[:, 0].min()) / (pos_2d[:, 0].max() - pos_2d[:, 0].min() + 0.01) * 60
    y_coords = 15 + (pos_2d[:, 1] - pos_2d[:, 1].min()) / (pos_2d[:, 1].max() - pos_2d[:, 1].min() + 0.01) * 34

    # 绘制边
    edge_idx = edge_index.numpy()
    edge_w = edge_weights.numpy()
    max_w = max(edge_w) if max(edge_w) > 0 else 1

    for i in range(0, len(edge_idx[0]), 2):
        src, dst = edge_idx[0, i], edge_idx[1, i]
        w = edge_w[i]
        if w < max_w * 0.2:
            continue
        alpha = w / max_w * 0.6
        lw = 1 + (w / max_w) * 4
        ax1.plot([x_coords[src], x_coords[dst]], [y_coords[src], y_coords[dst]],
                'cyan', alpha=alpha, lw=lw, zorder=1)

    # 绘制节点
    for i, name in enumerate(player_names):
        color = role_colors[labels[i] % len(role_colors)]
        size = 300 + player_passes.get(name, 0) * 0.5

        ax1.scatter([x_coords[i]], [y_coords[i]], c=color, s=size,
                   edgecolors='white', linewidths=2, zorder=5)

        # 球员名（首字母+姓）
        parts = name.split()
        if len(parts) >= 2:
            short_name = parts[0][0] + '. ' + parts[-1][:8]
        else:
            short_name = name[:10]

        ax1.text(x_coords[i], y_coords[i] - 6, short_name,
                fontsize=9, color='white', ha='center', va='top', fontweight='bold')

    # 图例
    legend_elements = [Line2D([0], [0], marker='o', color='w',
                             markerfacecolor=role_colors[i], markersize=15,
                             label=f"{cluster_info[i]['role']} ({len(cluster_info[i]['players'])} players)")
                      for i in range(len(cluster_info))]
    ax1.legend(handles=legend_elements, loc='upper left', fontsize=10,
              facecolor='#1a1a2e', edgecolor='white', labelcolor='white')

    ax1.set_title(f'{team_name} - Passing Network (GAT Learned)\nNode size = Pass frequency, Line thickness = Connection strength',
                  fontsize=14, fontweight='bold', color='gold', pad=15)

    # ========== 2. Embedding 空间分布 (右上) ==========
    ax2 = fig.add_subplot(2, 2, 2)

    for i in range(len(embeddings)):
        color = role_colors[labels[i] % len(role_colors)]
        ax2.scatter(embeddings[i, 0], embeddings[i, 1], c=color, s=250,
                   edgecolors='white', linewidths=2, alpha=0.9)

        # 标注球员
        parts = player_names[i].split()
        short_name = parts[-1][:6] if len(parts) >= 2 else player_names[i][:6]
        ax2.annotate(short_name, (embeddings[i, 0], embeddings[i, 1]),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, color='white', alpha=0.8)

    # 绘制聚类中心
    for i, info in enumerate(cluster_info):
        center = np.mean([embeddings[j] for j in range(len(labels)) if labels[j] == i], axis=0)
        ax2.scatter([center[0]], [center[1]], s=600, marker='*',
                   c=role_colors[i], edgecolors='white', linewidths=2, zorder=10)
        ax2.annotate(info['role'], (center[0], center[1]),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=12, color=role_colors[i], fontweight='bold')

    ax2.set_facecolor('#0a0a15')
    ax2.set_xlabel('GAT Dimension 1', fontsize=11, color='white')
    ax2.set_ylabel('GAT Dimension 2', fontsize=11, color='white')
    ax2.set_title(f'{team_name} - GAT Embedding Space\n(Players clustered by attack role)',
                  fontsize=14, fontweight='bold', color='cyan', pad=15)
    ax2.tick_params(colors='white')
    ax2.spines['bottom'].set_color('white')
    ax2.spines['left'].set_color('white')
    ax2.grid(True, alpha=0.2, color='white')

    # ========== 3. 角色分布统计 (左下) ==========
    ax3 = fig.add_subplot(2, 2, 3)

    role_counts = [len(info['players']) for info in cluster_info]
    role_pcts = [c / sum(role_counts) * 100 for c in role_counts]

    bars = ax3.bar(role_names, role_pcts, color=role_colors[:len(role_counts)],
                   edgecolor='white', linewidth=2)

    for bar, pct, count in zip(bars, role_pcts, role_counts):
        ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{pct:.1f}%\n({count})', ha='center', va='bottom',
                fontsize=12, fontweight='bold', color='white')

    ax3.set_ylabel('Percentage (%)', fontsize=12, color='white')
    ax3.set_title(f'{team_name} - Attack Role Distribution\n(GAT Clustering Result)',
                  fontsize=14, fontweight='bold', color='lime', pad=15)
    ax3.set_facecolor('#0a0a15')
    ax3.tick_params(colors='white')
    ax3.tick_params(axis='x', labelsize=11)
    ax3.spines['bottom'].set_color('white')
    ax3.spines['left'].set_color('white')
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.set_ylim(0, max(role_pcts) * 1.4 if role_pcts else 50)

    # ========== 4. 核心球员统计 (右下) ==========
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.set_facecolor('#0a0a15')

    # 统计传球最多的球员
    top_player_stats = sorted(
        [(p, player_passes.get(p, 0), player_shots.get(p, 0)) for p in player_names],
        key=lambda x: x[1], reverse=True
    )[:10]

    y_pos = np.arange(len(top_player_stats))
    names = [p.split()[-1][:12] for p, _, _ in top_player_stats]
    passes = [p for _, p, _ in top_player_stats]
    shots = [s for _, _, s in top_player_stats]

    # 传球条
    bars1 = ax4.barh(y_pos - 0.2, passes, height=0.4, color='#3498db',
                    edgecolor='white', linewidth=1.5, label='Passes')
    # 射门条
    bars2 = ax4.barh(y_pos + 0.2, [s * 10 for s in shots], height=0.4, color='#e74c3c',
                    edgecolor='white', linewidth=1.5, label='Shots (x10)')

    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(names, fontsize=10, color='white')
    ax4.set_xlabel('Count', fontsize=12, color='white')
    ax4.set_title(f'{team_name} - Top Players (by Passes & Shots)\n(GAT Analyzed Core Players)',
                  fontsize=14, fontweight='bold', color='orange', pad=15)
    ax4.legend(loc='lower right', fontsize=10, facecolor='#1a1a2e',
              edgecolor='white', labelcolor='white')
    ax4.tick_params(colors='white')
    ax4.spines['bottom'].set_color('white')
    ax4.spines['left'].set_color('white')
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.invert_yaxis()

    # 总标题
    fig.suptitle(f'{team_name} - GAT Attack Pattern Analysis\nGraph Attention Network: Learning Pass Relationships',
                 fontsize=20, fontweight='bold', color='gold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()
    print(f'  Saved: {save_path}')


def visualize_comparison(all_results, save_path):
    """三队对比"""
    n_teams = len(all_results)
    fig = plt.figure(figsize=(24, 8 * n_teams), facecolor='#0a0a15')

    role_colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

    for idx, result in enumerate(all_results):
        ax = fig.add_subplot(n_teams, 1, idx + 1)

        embeddings = result['embeddings']
        labels = result['labels']
        player_names = result['player_names']

        for i in range(len(embeddings)):
            color = role_colors[labels[i] % len(role_colors)]
            ax.scatter(embeddings[i, 0], embeddings[i, 1], c=color, s=200,
                      edgecolors='white', linewidths=1.5, alpha=0.9)

            short_name = player_names[i].split()[-1][:8]
            ax.annotate(short_name, (embeddings[i, 0], embeddings[i, 1]),
                       xytext=(4, 4), textcoords='offset points',
                       fontsize=8, color='white', alpha=0.8)

        ax.set_title(f"{result['club_name']} - GAT Embedding Space", fontsize=16,
                    fontweight='bold', color='gold', pad=15)
        ax.set_facecolor('#0a0a15')
        ax.set_xlabel('Dimension 1', fontsize=12, color='white')
        ax.set_ylabel('Dimension 2', fontsize=12, color='white')
        ax.tick_params(colors='white')
        ax.grid(True, alpha=0.2, color='white')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()
    print(f'  Saved comparison: {save_path}')


# ============ 主程序 ============
def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("=" * 60)
    print("GAT Attack Pattern Analysis (Improved)")
    print("=" * 60)

    events_df, ginf_df = load_data()

    clubs = ['Barcelona', 'Real Madrid', 'Chelsea']
    all_results = []

    for club in clubs:
        print(f"\n{'='*50}")
        print(f"Processing: {club}")
        print('='*50)

        # ============ 可调参数 ============
        MAX_MATCHES = 50  # 最多使用的比赛数量
        CORE_PLAYERS = 5  # 核心球员数量（进攻路线参与者）

        match_ids = find_club_matches(ginf_df, club, events_df=events_df, limit_matches=MAX_MATCHES)
        print(f"  Matches: {len(match_ids)} (max: {MAX_MATCHES})")

        # 构建图
        print("  Building graph...")
        player_names, edge_index, edge_weights, node_features, player_passes, player_shots = \
            build_team_graph(events_df, match_ids, club, min_passes=2, top_n_players=CORE_PLAYERS)

        if len(player_names) == 0:
            print(f"  Warning: No data for {club}, skipping...")
            continue

        num_edges = len(edge_index[0]) // 2 if edge_index.size(0) > 0 else 0
        print(f"  Core players: {len(player_names)}, Pass connections: {num_edges}")

        # 训练GAT
        print("  Training GAT...")
        embeddings = train_gat(node_features, edge_index, edge_weights,
                             hidden_dim=16, out_dim=8, epochs=80)

        # 分析
        print("  Analyzing patterns...")
        labels, cluster_info = analyze_formations(
            embeddings, player_names, edge_index, player_passes, player_shots, n_clusters=3
        )

        result = {
            'club_name': club,
            'player_names': player_names,
            'embeddings': embeddings,
            'labels': labels,
            'cluster_info': cluster_info,
            'edge_index': edge_index,
            'edge_weights': edge_weights,
            'player_passes': player_passes,
            'player_shots': player_shots
        }
        all_results.append(result)

        for info in cluster_info:
            top3 = ', '.join(info['players'][:3])
            print(f"    {info['role']}: {len(info['players'])} players - {top3}")

        # 可视化
        save_path = os.path.join(OUTPUT_PATH, f'{club.replace(" ", "_")}_GAT_v2.png')
        visualize_team_gat(club, player_names, embeddings, labels, cluster_info,
                          edge_index, edge_weights, player_passes, player_shots, save_path)

    # 对比图
    print("\n" + "="*50)
    print("Generating comparison...")
    compare_path = os.path.join(OUTPUT_PATH, 'teams_GAT_comparison_v2.png')
    visualize_comparison(all_results, compare_path)

    print("\n" + "="*60)
    print("Done!")
    print("="*60)


if __name__ == '__main__':
    main()
