"""
GAT-Based Attack Pattern Analysis
==================================
利用图注意力网络(GAT)深度学习传球网络结构，发现进攻模式

核心思路：
1. 构建球员传球图（节点=球员，边=传球，边权重=传球频率）
2. 使用GAT学习节点表示，捕捉传球关系的重要性
3. 基于GAT embedding进行进攻模式聚类
4. 分析不同球队的进攻风格差异
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, GCNConv
from torch_geometric.utils import to_dense_adj
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, Arc
from matplotlib.lines import Line2D
from collections import Counter, defaultdict
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

# ============ 配置 ============
DATA_PATH = r'd:\desktop\soccer\new - 副本\dataset'
OUTPUT_PATH = r'd:\desktop\soccer\new - 副本\outputs_attack_routes'

# ============ GAT 模型定义 ============
class GATAttackNet(torch.nn.Module):
    """
    用于学习进攻模式的GAT模型
    - 多头注意力机制捕获不同类型的传球关系
    - 输出节点embedding用于进攻模式分析
    """
    def __init__(self, in_channels, hidden_channels, out_channels, heads=4):
        super(GATAttackNet, self).__init__()
        # 第一层GAT：多头注意力
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=0.3)
        # 第二层GAT：聚合信息
        self.gat2 = GATConv(hidden_channels * heads, out_channels, heads=1, concat=False, dropout=0.3)
        # 注意力权重（用于可视化）
        self.attentions = []

    def forward(self, x, edge_index):
        # 第一层 + ELU激活 + Dropout
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.3, training=self.training)

        # 第二层
        x = self.gat2(x, edge_index)

        return x

    def get_attention_weights(self, x, edge_index):
        """获取注意力权重用于可视化"""
        x = self.gat1(x, edge_index)
        return self.gat1.att


class DeepGATEncoder(torch.nn.Module):
    """
    深度GAT编码器 - 用于学习更丰富的进攻模式表示
    """
    def __init__(self, num_features, hidden_dim=64, embed_dim=32, num_layers=3):
        super(DeepGATEncoder, self).__init__()

        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()

        # 输入层
        self.convs.append(GATConv(num_features, hidden_dim, heads=4, concat=True))
        self.bns.append(torch.nn.BatchNorm1d(hidden_dim * 4))

        # 隐藏层
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_dim * 4, hidden_dim, heads=4, concat=True))
            self.bns.append(torch.nn.BatchNorm1d(hidden_dim * 4))

        # 输出层
        self.convs.append(GATConv(hidden_dim * 4, embed_dim, heads=1, concat=False))
        self.bns.append(torch.nn.BatchNorm1d(embed_dim))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.elu(x)
            x = F.dropout(x, p=0.2, training=self.training)

        x = self.convs[-1](x, edge_index)
        return x


# ============ 数据加载 ============
def load_data():
    """加载比赛数据"""
    events_df = pd.read_csv(os.path.join(DATA_PATH, 'events.csv'))
    ginf_df = pd.read_csv(os.path.join(DATA_PATH, 'ginf.csv'))
    return events_df, ginf_df


def find_club_matches(ginf_df, club_name):
    """查找俱乐部所有比赛"""
    matches = ginf_df[
        (ginf_df['ht'].str.lower().str.contains(club_name.lower())) |
        (ginf_df['at'].str.lower().str.contains(club_name.lower()))
    ]
    return matches['id_odsp'].values


# ============ 图构建 ============
def build_passing_graph(events_df, match_ids, club_name, min_passes=2):
    """
    为球队构建传球图

    返回:
    - player_names: 球员名列表
    - edge_index: 边的索引 [2, num_edges]
    - edge_weights: 边权重（传球次数）
    - node_features: 节点特征 [num_players, num_features]
    """
    club_events = events_df[
        (events_df['id_odsp'].isin(match_ids)) &
        (events_df['event_team'].str.lower().str.contains(club_name.lower()))
    ]

    # 统计传球关系
    passing_pairs = defaultdict(int)
    player_passes = defaultdict(int)
    player_loc = {}  # 球员主要活动位置

    for _, event in club_events.iterrows():
        p1 = event.get('player')
        p2 = event.get('player2')
        loc = event.get('location')

        if pd.notna(p1) and pd.notna(p2) and p1 != p2:
            key = (p1.strip().lower(), p2.strip().lower())
            passing_pairs[key] += 1
            player_passes[p1] += 1

            # 记录位置
            if pd.notna(loc):
                loc_int = int(loc)
                if p1 not in player_loc:
                    player_loc[p1] = []
                player_loc[p1].append(loc_int)

    # 过滤低频传球
    passing_pairs = {k: v for k, v in passing_pairs.items() if v >= min_passes}

    # 构建节点列表（参与传球的所有球员）
    all_players = set()
    for (p1, p2) in passing_pairs.keys():
        all_players.add(p1)
        all_players.add(p2)
    player_names = sorted(list(all_players))
    player_to_idx = {p: i for i, p in enumerate(player_names)}

    # 构建边索引和权重
    edges = []
    weights = []

    for (p1, p2), count in passing_pairs.items():
        if p1 in player_to_idx and p2 in player_to_idx:
            src = player_to_idx[p1]
            dst = player_to_idx[p2]
            edges.append([src, dst])
            edges.append([dst, src])  # 双向边
            weights.append(count)
            weights.append(count)

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_weights = torch.tensor(weights, dtype=torch.float)

    # 构建节点特征
    num_players = len(player_names)
    node_features = []

    for player in player_names:
        # 特征1: 传球总数（归一化）
        pass_count = player_passes.get(player, 0)

        # 特征2: 主要活动区域
        locs = player_loc.get(player, [])
        if locs:
            avg_loc = np.mean(locs)
        else:
            avg_loc = 50  # 默认中场

        # 特征3: 位置估算（基于名字关键词）
        pos_feature = [0, 0, 0, 0]  # [goalkeeper, defender, midfielder, forward]
        name_lower = player.lower()

        # 简化：基于传球次数估算位置角色
        # 传球多可能是中场/后卫，传球少但终结可能是前锋
        if pass_count > 200:
            pos_feature[2] = 1  # 中场
        elif pass_count > 100:
            if avg_loc > 60:
                pos_feature[3] = 1  # 前锋
            else:
                pos_feature[1] = 1  # 后卫
        else:
            if avg_loc > 65:
                pos_feature[3] = 1  # 前锋
            elif avg_loc < 40:
                pos_feature[1] = 1  # 后卫
            else:
                pos_feature[2] = 1  # 中场

        # 特征向量: [传球次数/100, 位置/100, 角色_onehot*]
        features = [
            min(pass_count / 300, 1.0),
            avg_loc / 100,
        ] + pos_feature

        node_features.append(features)

    node_features = torch.tensor(node_features, dtype=torch.float)

    return player_names, edge_index, edge_weights, node_features


# ============ GAT 训练 ============
def train_gat_for_team(player_names, edge_index, edge_weights, node_features,
                       hidden_dim=32, embed_dim=16, epochs=100):
    """
    为球队训练GAT模型，学习传球网络中的进攻模式

    返回:
    - embeddings: 每个球员的GAT embedding
    - attention_weights: 注意力权重（传球重要性）
    """
    num_nodes = len(player_names)

    # 创建图数据
    data = Data(x=node_features, edge_index=edge_index)
    data.edge_weight = edge_weights

    # 初始化模型
    model = DeepGATEncoder(
        num_features=node_features.size(1),
        hidden_dim=hidden_dim,
        embed_dim=embed_dim,
        num_layers=3
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)

    # 训练模式
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()

        # 前向传播
        embeddings = model(data.x, data.edge_index)

        # 图自编码器重建损失：鼓励相似节点有相似的embedding
        # 使用边权重作为重建目标
        adj = to_dense_adj(data.edge_index, edge_attr=data.edge_weight)[0]

        # 简化损失：重建邻接关系
        reconstructed = torch.sigmoid(torch.mm(embeddings, embeddings.t()))
        loss = F.mse_loss(reconstructed, (adj > 0).float())

        # 添加正则化
        loss += 0.01 * torch.mean(torch.norm(embeddings, dim=1))

        loss.backward()
        optimizer.step()

        if epoch % 30 == 0:
            print(f"    Epoch {epoch}, Loss: {loss.item():.4f}")

    # 获取最终embedding
    model.eval()
    with torch.no_grad():
        embeddings = model(data.x, data.edge_index).numpy()

    return embeddings, model


def analyze_attack_patterns_with_gat(embeddings, player_names, edge_index, edge_weights):
    """
    基于GAT embedding分析进攻模式

    使用聚类发现不同的进攻角色
    """
    from sklearn.cluster import AgglomerativeClustering

    # 对球员进行聚类，发现进攻角色
    n_clusters = min(4, len(player_names))

    if n_clusters < 2:
        return {
            'patterns': ['single_cluster'],
            'cluster_centers': embeddings,
            'player_clusters': [0] * len(player_names)
        }

    # 层次聚类
    clustering = AgglomerativeClustering(n_clusters=n_clusters)
    cluster_labels = clustering.fit_predict(embeddings)

    # 分析每个聚类的特征
    cluster_centers = []
    for i in range(n_clusters):
        mask = cluster_labels == i
        center = embeddings[mask].mean(axis=0)
        cluster_centers.append(center)

        cluster_players = [player_names[j] for j in range(len(player_names)) if cluster_labels[j] == i]

    return {
        'n_clusters': n_clusters,
        'cluster_labels': cluster_labels,
        'cluster_centers': np.array(cluster_centers),
        'player_names': player_names,
        'embeddings': embeddings
    }


def extract_attention_patterns(model, data):
    """提取注意力权重，分析哪些传球路线更重要"""
    model.eval()
    with torch.no_grad():
        # 获取第一层GAT的注意力
        x = model.convs[0](data.x, data.edge_index)

        # 计算边的重要性（基于注意力）
        edge_importance = torch.norm(x[data.edge_index[0]] * x[data.edge_index[1]], dim=1)

        return edge_importance.numpy()


# ============ 可视化 ============
def draw_pitch(ax, pitch_color='#1a3a1a', line_color='white'):
    """绘制球场"""
    ax.set_facecolor(pitch_color)

    # 边界
    ax.plot([0, 100], [0, 0], color=line_color, linewidth=2)
    ax.plot([0, 100], [64, 64], color=line_color, linewidth=2)
    ax.plot([0, 0], [0, 64], color=line_color, linewidth=2)
    ax.plot([100, 100], [0, 64], color=line_color, linewidth=2)

    # 中线
    ax.plot([50, 50], [0, 64], color=line_color, linewidth=1.5, linestyle='--', alpha=0.5)

    # 中圈
    ax.add_patch(Circle((50, 32), 9.15, fill=False, edgecolor=line_color, linewidth=1.5, alpha=0.5))

    # 禁区
    ax.add_patch(patches.Rectangle((0, 20), 16.5, 24, fill=False, edgecolor=line_color, linewidth=1.5))
    ax.add_patch(patches.Rectangle((83.5, 20), 16.5, 24, fill=False, edgecolor=line_color, linewidth=1.5))

    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 68)
    ax.set_aspect('equal')
    ax.axis('off')
    return ax


def visualize_gat_attack_patterns(team_name, pattern_analysis, player_names, edge_index,
                                  edge_weights, embeddings, save_path):
    """
    可视化GAT学习到的进攻模式
    """
    fig = plt.figure(figsize=(24, 18), facecolor='#0a0a15')

    # 估算球员位置（基于embedding和名字）
    player_positions = {}
    for i, name in enumerate(player_names):
        emb = embeddings[i]
        # 使用embedding的维度做简单位置估算
        x_pos = 20 + emb[0] * 50 if len(emb) > 0 else 50
        y_pos = 32 + emb[1] * 15 if len(emb) > 1 else 32
        player_positions[name] = (x_pos, y_pos)

    # ========== 1. GAT Embedding 可视化 (左上) ==========
    ax1 = fig.add_subplot(2, 3, 1)

    # 使用PCA降维到2D
    if len(embeddings) > 2:
        pca = PCA(n_components=2)
        emb_2d = pca.fit_transform(embeddings)
    else:
        emb_2d = embeddings[:, :2] if embeddings.shape[1] >= 2 else np.zeros((len(embeddings), 2))

    # 聚类颜色
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    cluster_labels = pattern_analysis.get('cluster_labels', [0] * len(player_names))

    for i in range(len(emb_2d)):
        color = colors[cluster_labels[i] % len(colors)]
        ax1.scatter(emb_2d[i, 0], emb_2d[i, 1], c=color, s=200, alpha=0.8, edgecolors='white')

    ax1.set_title(f'{team_name} - GAT Embedding Space\n(Player Attack Patterns)', fontsize=14, fontweight='bold', color='gold', pad=15)
    ax1.set_facecolor('#0a0a15')
    ax1.tick_params(colors='white')
    ax1.set_xlabel('Dimension 1', fontsize=10, color='white')
    ax1.set_ylabel('Dimension 2', fontsize=10, color='white')

    # ========== 2. 传球网络图 (右上) ==========
    ax2 = fig.add_subplot(2, 3, 2)
    draw_pitch(ax2, pitch_color='#0f1923')

    # 绘制边（传球路线）
    edge_index_np = edge_index.numpy()
    edge_weights_np = edge_weights.numpy()

    # 归一化权重
    max_weight = max(edge_weights_np) if max(edge_weights_np) > 0 else 1

    # 只绘制权重较高的边
    for i in range(0, len(edge_index_np[0]), 2):  # 跳过反向边
        src, dst = edge_index_np[0, i], edge_index_np[1, i]
        weight = edge_weights_np[i]

        if weight < max_weight * 0.3:  # 只绘制重要的传球
            continue

        x1, y1 = player_positions.get(player_names[src], (50, 32))
        x2, y2 = player_positions.get(player_names[dst], (50, 32))

        alpha = weight / max_weight
        lw = 1 + alpha * 4

        ax2.plot([x1, x2], [y1, y2], color='#3498db', alpha=alpha * 0.7, linewidth=lw)

    # 绘制节点
    for i, name in enumerate(player_names):
        x, y = player_positions.get(name, (50, 32))
        color = colors[cluster_labels[i] % len(colors)]

        ax2.scatter([x], [y], c=color, s=300, edgecolors='white', linewidths=2, zorder=5)

        # 球员名（缩短）
        short_name = name.split()[-1][:8] if ' ' in name else name[:8]
        ax2.text(x, y - 5, short_name, fontsize=7, color='white', ha='center', va='top')

    ax2.set_title(f'{team_name} - Passing Network\n(Thick lines = Frequent passes)', fontsize=14, fontweight='bold', color='cyan', pad=15)

    # ========== 3. 进攻模式分布 (中上) ==========
    ax3 = fig.add_subplot(2, 3, 3)

    # 统计各聚类的球员数量
    cluster_counts = Counter(cluster_labels)
    n_clusters = pattern_analysis.get('n_clusters', 1)

    pattern_names = ['Playmaker', 'Support', 'Finisher', 'Defender'][:n_clusters]
    counts = [cluster_counts.get(i, 0) for i in range(n_clusters)]
    percentages = [c / sum(counts) * 100 for c in counts]

    bars = ax3.bar(pattern_names, percentages, color=colors[:n_clusters], edgecolor='white', linewidth=2)

    for bar, pct, count in zip(bars, percentages, counts):
        ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{pct:.1f}%\n({count})', ha='center', va='bottom',
                fontsize=11, fontweight='bold', color='white')

    ax3.set_ylabel('Percentage (%)', fontsize=12, color='white')
    ax3.set_title(f'{team_name} - Attack Role Distribution\n(GAT Clustered)', fontsize=14, fontweight='bold', color='lime', pad=15)
    ax3.set_facecolor('#0a0a15')
    ax3.tick_params(colors='white')
    ax3.spines['bottom'].set_color('white')
    ax3.spines['left'].set_color('white')
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.set_ylim(0, max(percentages) * 1.4 if percentages else 50)

    # ========== 4. Embedding 热力图 (左下) ==========
    ax4 = fig.add_subplot(2, 3, 4)

    # 球员角色热力
    role_matrix = np.zeros((len(player_names), 4))

    for i, name in enumerate(player_names):
        emb = embeddings[i]
        # 基于embedding计算角色得分
        if len(emb) >= 4:
            role_matrix[i] = emb[:4]
        else:
            role_matrix[i, cluster_labels[i] % 4] = 1

    im = ax4.imshow(role_matrix, aspect='auto', cmap='YlOrRd', interpolation='nearest')

    ax4.set_yticks(range(len(player_names)))
    ax4.set_yticklabels([n.split()[-1][:10] for n in player_names], fontsize=8, color='white')
    ax4.set_xticks(range(4))
    ax4.set_xticklabels(['Playmaker', 'Support', 'Finisher', 'Defender'], fontsize=10, color='white', rotation=45, ha='right')
    ax4.set_title(f'{team_name} - Player Role Heatmap\n(Based on GAT Embedding)', fontsize=14, fontweight='bold', color='orange', pad=15)
    ax4.set_facecolor('#0a0a15')

    plt.colorbar(im, ax=ax4, label='Role Score')

    # ========== 5. 传球重要性分布 (中下) ==========
    ax5 = fig.add_subplot(2, 3, 5)

    # 统计边权重分布
    edge_weights_list = edge_weights_np.tolist()
    top_passes = sorted(set(edge_weights_list), reverse=True)[:10]

    pass_labels = [f'Pass #{i+1}' for i in range(len(top_passes))]
    ax5.barh(pass_labels, top_passes, color='#3498db', edgecolor='white', linewidth=2)

    ax5.set_xlabel('Pass Count', fontsize=12, color='white')
    ax5.set_title(f'{team_name} - Top Passing Connections\n(GAT Learned Importance)', fontsize=14, fontweight='bold', color='cyan', pad=15)
    ax5.set_facecolor('#0a0a15')
    ax5.tick_params(colors='white')
    ax5.spines['bottom'].set_color('white')
    ax5.spines['left'].set_color('white')
    ax5.spines['top'].set_visible(False)
    ax5.spines['right'].set_visible(False)
    ax5.invert_yaxis()

    # ========== 6. 进攻模式雷达图 (右下) ==========
    ax6 = fig.add_subplot(2, 3, 6, projection='polar')

    # 计算各模式得分
    categories = ['Playmaking', 'Supporting', 'Finishing', 'Defensive\nTransition']
    cluster_scores = []

    for i in range(4):
        mask = cluster_labels == i
        if mask.sum() > 0:
            cluster_scores.append(mask.sum() / len(cluster_labels))
        else:
            cluster_scores.append(0)

    # 闭合雷达图
    cluster_scores += cluster_scores[:1]
    angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    ax6.plot(angles, cluster_scores, 'o-', linewidth=2, color='#00ff88')
    ax6.fill(angles, cluster_scores, alpha=0.3, color='#00ff88')
    ax6.set_xticks(angles[:-1])
    ax6.set_xticklabels(categories, fontsize=10, color='white')
    ax6.set_ylim(0, 1)
    ax6.set_facecolor('#0a0a15')
    ax6.tick_params(colors='white')
    ax6.grid(color='white', alpha=0.3)

    ax6.set_title(f'{team_name} - Attack Pattern Profile\n(GAT Analysis)', fontsize=14, fontweight='bold', color='gold', pad=25)

    # 总标题
    fig.suptitle(f'{team_name} - GAT Attack Pattern Analysis\nGraph Attention Network Deep Learning', fontsize=20, fontweight='bold', color='gold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()
    print(f'Saved: {save_path}')


def visualize_team_comparison(all_patterns, save_path):
    """多队对比可视化"""
    n_teams = len(all_patterns)
    fig = plt.figure(figsize=(24, 8 * n_teams), facecolor='#0a0a15')

    for idx, patterns in enumerate(all_patterns):
        team_name = patterns['club_name']
        embeddings = patterns['embeddings']
        cluster_labels = patterns['cluster_labels']

        # ========== 嵌入空间可视化 ==========
        ax = fig.add_subplot(n_teams, 1, idx + 1)

        # PCA降维
        if len(embeddings) > 2:
            pca = PCA(n_components=2)
            emb_2d = pca.fit_transform(embeddings)
        else:
            emb_2d = embeddings

        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

        for i in range(len(emb_2d)):
            color = colors[cluster_labels[i] % len(colors)]
            ax.scatter(emb_2d[i, 0], emb_2d[i, 1], c=color, s=200, alpha=0.8,
                       edgecolors='white', linewidths=2)

            # 添加球员名
            name = patterns['player_names'][i].split()[-1][:6]
            ax.annotate(name, (emb_2d[i, 0], emb_2d[i, 1]),
                       xytext=(5, 5), textcoords='offset points',
                       fontsize=8, color='white', alpha=0.8)

        ax.set_title(f'{team_name} - GAT Embedding Space', fontsize=16, fontweight='bold',
                    color='gold', pad=15)
        ax.set_facecolor('#0a0a15')
        ax.tick_params(colors='white')
        ax.set_xlabel('Dimension 1', fontsize=12, color='white')
        ax.set_ylabel('Dimension 2', fontsize=12, color='white')

        # 添加聚类中心标注
        for i, center in enumerate(patterns['cluster_centers']):
            if len(center) >= 2:
                role_names = ['Playmaker', 'Support', 'Finisher', 'Defender']
                ax.scatter([center[0]], [center[1]], s=500, marker='*',
                           color=colors[i], edgecolors='white', linewidths=2, zorder=10)
                ax.annotate(role_names[i % 4], (center[0], center[1]),
                           xytext=(10, 10), textcoords='offset points',
                           fontsize=10, color=colors[i], fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()
    print(f'Saved comparison: {save_path}')


# ============ 主程序 ============
def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("=" * 60)
    print("GAT-Based Attack Pattern Analysis")
    print("=" * 60)

    print("\nLoading data...")
    events_df, ginf_df = load_data()

    clubs = ['Barcelona', 'Real Madrid', 'Chelsea']

    all_patterns = []

    for club in clubs:
        print(f"\n{'='*60}")
        print(f"Processing: {club}")
        print('='*60)

        # 查找比赛
        match_ids = find_club_matches(ginf_df, club)
        print(f"  Found {len(match_ids)} matches")

        # 构建传球图
        print("  Building passing graph...")
        player_names, edge_index, edge_weights, node_features = build_passing_graph(
            events_df, match_ids, club, min_passes=2
        )
        print(f"  Players: {len(player_names)}, Edges: {len(edge_index[0])//2}")

        # 训练GAT
        print("  Training GAT model...")
        embeddings, model = train_gat_for_team(
            player_names, edge_index, edge_weights, node_features,
            hidden_dim=32, embed_dim=16, epochs=100
        )

        # 分析进攻模式
        print("  Analyzing attack patterns...")
        pattern_analysis = analyze_attack_patterns_with_gat(
            embeddings, player_names, edge_index, edge_weights
        )

        pattern_analysis['club_name'] = club
        pattern_analysis['player_names'] = player_names
        pattern_analysis['edge_index'] = edge_index
        pattern_analysis['edge_weights'] = edge_weights

        all_patterns.append(pattern_analysis)

        print(f"  Found {pattern_analysis['n_clusters']} attack roles")

        # 生成可视化
        save_path = os.path.join(OUTPUT_PATH, f'{club.replace(" ", "_")}_GAT_pattern.png')
        visualize_gat_attack_patterns(
            club, pattern_analysis, player_names, edge_index,
            edge_weights, embeddings, save_path
        )

    # 生成对比图
    print("\n" + "="*60)
    print("Generating comparison visualization...")
    comparison_path = os.path.join(OUTPUT_PATH, 'teams_GAT_comparison.png')
    visualize_team_comparison(all_patterns, comparison_path)

    print("\n" + "="*60)
    print("Done! Check outputs_attack_routes folder")
    print("="*60)


if __name__ == '__main__':
    main()
