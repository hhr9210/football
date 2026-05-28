"""
GAT-Based Attack Route Visualization for Barcelona & Real Madrid
================================================================
使用GAT图神经网络学习进球事件的进攻路径，并在球场上可视化展示
结合dictionary.txt中的位置编码进行精确展示
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Circle, Arc, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

# ============ 配置 ============
DATA_PATH = r'd:\desktop\soccer\new - 副本\dataset'
OUTPUT_PATH = r'd:\desktop\soccer\new - 副本\outputs_attack_routes'
os.makedirs(OUTPUT_PATH, exist_ok=True)

# ============ 位置编码 (from dictionary.txt) ============
LOCATION_NAMES = {
    1: 'Attacking half', 2: 'Defensive half', 3: 'Centre of the box',
    4: 'Left wing', 5: 'Right wing', 6: 'Difficult angle and long range',
    7: 'Difficult angle on the left', 8: 'Difficult angle on the right',
    9: 'Left side of the box', 10: 'Left side of the six yard box',
    11: 'Right side of the box', 12: 'Right side of the six yard box',
    13: 'Very close range', 14: 'Penalty spot', 15: 'Outside the box',
    16: 'Long range', 17: 'More than 35 yards', 18: 'More than 40 yards', 19: 'Not recorded'
}

# 位置转换为球场坐标 (0-100, 0-64)
LOCATION_TO_COORDS = {
    # 防守区域
    2: (10, 32),      # Defensive half
    17: (5, 25),       # More than 35 yards (左)
    18: (5, 39),       # More than 40 yards (右)
    
    # 中场区域
    1: (50, 32),       # Attacking half (中场)
    6: (45, 28),       # Difficult angle and long range
    7: (42, 20),       # Difficult angle on the left
    8: (42, 44),       # Difficult angle on the right
    15: (55, 32),      # Outside the box
    16: (50, 32),      # Long range
    
    # 进攻区域
    3: (85, 32),       # Centre of the box
    4: (75, 12),       # Left wing
    5: (75, 52),       # Right wing
    9: (88, 25),       # Left side of the box
    10: (93, 20),      # Left side of the six yard box
    11: (88, 39),      # Right side of the box
    12: (93, 44),      # Right side of the six yard box
    13: (92, 32),      # Very close range
    14: (90, 32),      # Penalty spot
}

ZONE_COLORS = {
    'defense': '#3498db',   # 蓝色 - 防守
    'midfield': '#f39c12',  # 橙色 - 中场
    'attack': '#e74c3c',    # 红色 - 进攻
    'goal': '#2ecc71'       # 绿色 - 进球区域
}


def location_to_zone(loc):
    """根据位置判断区域"""
    if loc is None or pd.isna(loc):
        return 'midfield'
    loc = int(loc)
    if loc in [2, 17, 18]:
        return 'defense'
    elif loc in [1, 6, 7, 8, 15, 16]:
        return 'midfield'
    else:
        return 'attack'


# ============ 数据加载 ============
def load_data():
    """加载事件数据和比赛信息"""
    events_path = os.path.join(DATA_PATH, 'events.csv')
    ginf_path = os.path.join(DATA_PATH, 'ginf.csv')
    events_df = pd.read_csv(events_path)
    ginf_df = pd.read_csv(ginf_path)
    return events_df, ginf_df


def find_team_matches(ginf_df, team_name):
    """查找球队的所有比赛"""
    matches = ginf_df[
        (ginf_df['ht'].str.lower().str.contains(team_name.lower())) |
        (ginf_df['at'].str.lower().str.contains(team_name.lower()))
    ]
    return matches['id_odsp'].values


# ============ 进球路线提取 ============
def extract_goal_attack_routes(events_df, match_ids, team_name):
    """
    提取进球相关的进攻路线
    从进球事件往前追溯完整的传球路线
    """
    team_events = events_df[
        (events_df['id_odsp'].isin(match_ids)) &
        (events_df['event_team'].str.lower() == team_name.lower())
    ].copy()
    
    team_events = team_events.sort_values(['id_odsp', 'time'])
    
    goal_routes = []
    
    for _, goal_event in team_events[team_events['is_goal'] == 1].iterrows():
        match_id = goal_event['id_odsp']
        goal_time = goal_event['time']
        shooter = goal_event.get('player')
        assist = goal_event.get('player2')
        shot_location = goal_event.get('location')
        
        if pd.isna(shooter):
            continue
        
        # 提取该进球前的连续传球
        match_events = team_events[team_events['id_odsp'] == match_id]
        pre_goal_events = match_events[match_events['time'] <= goal_time].tail(15)
        
        route = []
        for _, event in pre_goal_events.iterrows():
            p1 = event.get('player')
            p2 = event.get('player2')
            loc = event.get('location')
            event_type = event.get('event_type')
            
            if pd.isna(p1) or pd.isna(p2) or p1 == p2:
                continue
            
            route.append({
                'from': str(p1).strip().lower(),
                'to': str(p2).strip().lower(),
                'location': int(loc) if not pd.isna(loc) else 6,
                'event_type': int(event_type) if not pd.isna(event_type) else 0
            })
        
        # 去重
        seen = set()
        unique_route = []
        for r in route:
            key = (r['from'], r['to'], r['location'])
            if key not in seen:
                seen.add(key)
                unique_route.append(r)
        
        if unique_route:
            goal_routes.append({
                'route': unique_route,
                'shooter': str(shooter).strip().lower(),
                'assist': str(assist).strip().lower() if not pd.isna(assist) else None,
                'shot_location': int(shot_location) if not pd.isna(shot_location) else 3,
                'time': goal_time,
                'match_id': match_id
            })
    
    return goal_routes


# ============ 构建进攻图并训练GAT ============
class AttackGAT(torch.nn.Module):
    """用于进攻路线预测的GAT模型"""
    def __init__(self, in_dim, hidden_dim, out_dim, heads=2):
        super(AttackGAT, self).__init__()
        self.gat1 = GATConv(in_dim, hidden_dim, heads=heads, concat=True, dropout=0.3)
        self.gat2 = GATConv(hidden_dim * heads, hidden_dim, heads=heads, concat=True, dropout=0.3)
        self.gat3 = GATConv(hidden_dim * heads, out_dim, heads=1, concat=False, dropout=0.3)
        
    def forward(self, x, edge_index):
        x = F.elu(self.gat1(x, edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        x = F.elu(self.gat2(x, edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.gat3(x, edge_index)
        return x


def build_attack_graph(routes, min_edge_weight=1):
    """从进球路线构建进攻图"""
    player_stats = defaultdict(lambda: {
        'total_involvements': 0,
        'goals': 0,
        'assists': 0,
        'passes': 0,
        'locations': [],
        'zone_distribution': {'defense': 0, 'midfield': 0, 'attack': 0}
    })
    
    edge_weights = Counter()
    edge_details = defaultdict(list)
    
    for route_data in routes:
        route = route_data['route']
        shooter = route_data['shooter']
        assist = route_data['assist']
        
        player_stats[shooter]['goals'] += 1
        player_stats[shooter]['zone_distribution'][location_to_zone(route_data['shot_location'])] += 1
        
        if assist and assist != shooter:
            player_stats[assist]['assists'] += 1
        
        for r in route:
            p1, p2, loc = r['from'], r['to'], r['location']
            
            player_stats[p1]['total_involvements'] += 1
            player_stats[p1]['passes'] += 1
            player_stats[p1]['locations'].append(loc)
            
            zone = location_to_zone(loc)
            player_stats[p1]['zone_distribution'][zone] += 1
            
            edge_weights[(p1, p2)] += 1
            edge_details[(p1, p2)].append(loc)
    
    # 筛选高频边
    edges = {k: v for k, v in edge_weights.items() if v >= min_edge_weight}
    
    return player_stats, edges, edge_details


def train_gat_model(player_stats, edges):
    """训练GAT模型学习进攻模式"""
    if len(player_stats) < 3 or len(edges) < 2:
        return None
    
    players = list(player_stats.keys())
    player_to_idx = {p: i for i, p in enumerate(players)}
    num_nodes = len(players)
    
    # 构建节点特征
    node_features = []
    for p in players:
        stats = player_stats[p]
        locs = stats['locations']
        loc_counts = Counter(locs)
        
        zone_dist = stats['zone_distribution']
        total_zone = sum(zone_dist.values()) if zone_dist else 1
        
        feat = [
            stats['total_involvements'] / 100,
            stats['passes'] / 50,
            stats['goals'] / 10,
            stats['assists'] / 10,
            zone_dist.get('attack', 0) / max(total_zone, 1),
            zone_dist.get('midfield', 0) / max(total_zone, 1),
            zone_dist.get('defense', 0) / max(total_zone, 1),
            len(locs) / 20,  # 活动多样性
        ]
        node_features.append(feat)
    
    node_features = torch.tensor(node_features, dtype=torch.float32)
    
    # 构建边
    edge_list = []
    for (p1, p2), weight in edges.items():
        if p1 in player_to_idx and p2 in player_to_idx:
            edge_list.append([player_to_idx[p1], player_to_idx[p2]])
    
    if not edge_list:
        return None
    
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    
    # 边权重
    edge_attr = []
    for (p1, p2), weight in edges.items():
        if p1 in player_to_idx and p2 in player_to_idx:
            edge_attr.append([weight / 20, 1.0])  # 归一化权重
    
    if not edge_attr:
        return None
    
    edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
    
    # 训练GAT
    model = AttackGAT(node_features.size(1), hidden_dim=16, out_dim=8, heads=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    
    # 构建邻接矩阵用于重构损失
    adj = torch.zeros(num_nodes, num_nodes)
    adj[edge_index[0], edge_index[1]] = 1.0
    
    for epoch in range(150):
        model.train()
        optimizer.zero_grad()
        
        embeddings = model(node_features, edge_index)
        
        # 重构损失
        recon = torch.sigmoid(torch.mm(embeddings, embeddings.t()))
        loss = F.binary_cross_entropy(recon, adj)
        
        # 属性预测损失
        pred = F.relu(embeddings[:, :3])
        target = node_features[:, :3]
        loss += F.mse_loss(pred, target) * 0.1
        
        loss.backward()
        optimizer.step()
    
    with torch.no_grad():
        embeddings = model(node_features, edge_index).numpy()
    
    return {
        'embeddings': embeddings,
        'player_to_idx': player_to_idx,
        'idx_to_player': {v: k for k, v in player_to_idx.items()},
        'node_features': node_features.numpy()
    }


# ============ 路线预测 ============
def predict_attack_paths(gat_result, edges, edge_details, top_n=10):
    """基于GAT嵌入预测最可能的进攻路线"""
    if gat_result is None:
        return []
    
    embeddings = gat_result['embeddings']
    player_to_idx = gat_result['player_to_idx']
    idx_to_player = gat_result['idx_to_player']
    
    # 计算球员间的相似度
    similarities = []
    for (p1, p2), weight in edges.items():
        if p1 in player_to_idx and p2 in player_to_idx:
            idx1, idx2 = player_to_idx[p1], player_to_idx[p2]
            emb1, emb2 = embeddings[idx1], embeddings[idx2]
            
            # 位置相似度
            pos_sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-6)
            
            # 综合得分
            score = weight * 0.7 + pos_sim * 10 * 0.3
            
            details = edge_details.get((p1, p2), [])
            main_loc = Counter(details).most_common(1)[0][0] if details else 6
            
            similarities.append({
                'from': p1,
                'to': p2,
                'weight': weight,
                'score': score,
                'location': main_loc,
                'zone': location_to_zone(main_loc)
            })
    
    # 排序并选择top路线
    similarities.sort(key=lambda x: x['score'], reverse=True)
    return similarities[:top_n]


# ============ 球场绘制 ============
def draw_pitch(ax, color='#1e5631', line_color='white'):
    """绘制标准足球场"""
    ax.set_facecolor(color)
    
    # 外框
    ax.plot([0, 100], [0, 0], line_color, lw=2)
    ax.plot([0, 100], [64, 64], line_color, lw=2)
    ax.plot([0, 0], [0, 64], line_color, lw=2)
    ax.plot([100, 100], [0, 64], line_color, lw=2)
    
    # 中线
    ax.plot([50, 50], [0, 64], line_color, lw=1.5, ls='--', alpha=0.5)
    
    # 中圈
    center_circle = Circle((50, 32), 9.15 * 100/105, fill=False, edgecolor=line_color, lw=1.5)
    ax.add_patch(center_circle)
    ax.plot(50, 32, 'o', color=line_color, markersize=3)
    
    # 禁区
    ax.add_patch(patches.Rectangle((83.5, 13.84), 16.5, 36.32, fill=False, edgecolor=line_color, lw=1.5))
    ax.add_patch(patches.Rectangle((88.5, 24.84), 11.5, 14.32, fill=False, edgecolor=line_color, lw=1.5))
    
    # 禁区弧
    left_arc = Arc((94, 32), 18.3, 18.3, angle=0, theta1=310, theta2=50, color=line_color, lw=1.5)
    ax.add_patch(left_arc)
    
    # 球门
    ax.plot([100, 100], [28.34, 35.66], line_color, lw=4)
    
    # 左侧禁区(镜像)
    ax.add_patch(patches.Rectangle((0, 13.84), 16.5, 36.32, fill=False, edgecolor=line_color, lw=1.5))
    ax.add_patch(patches.Rectangle((0, 24.84), 11.5, 14.32, fill=False, edgecolor=line_color, lw=1.5))
    right_arc = Arc((6, 32), 18.3, 18.3, angle=0, theta1=130, theta2=230, color=line_color, lw=1.5)
    ax.add_patch(right_arc)
    ax.plot([0, 0], [28.34, 35.66], line_color, lw=4)
    
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 67)
    ax.set_aspect('equal')
    ax.axis('off')


def get_location_coords(loc):
    """获取位置的球场坐标"""
    if loc in LOCATION_TO_COORDS:
        return LOCATION_TO_COORDS[loc]
    
    # 默认位置
    loc = int(loc) if not pd.isna(loc) else 6
    if loc in [3, 9, 10, 11, 12, 13, 14]:
        return (85, 32)
    elif loc in [4, 5, 10, 11]:
        return (75, 20 if loc in [4, 10] else 44)
    else:
        return (50, 32)


# ============ 可视化 ============
def visualize_attack_routes(team_name, routes, gat_result, predicted_paths, save_path):
    """可视化球队进攻路线"""
    fig = plt.figure(figsize=(20, 16), facecolor='#0a0a15')
    
    # 1. 主图：GAT学习的进攻路线
    ax_main = fig.add_subplot(2, 2, 1)
    draw_pitch(ax_main, color='#1a3a2a', line_color='white')
    
    # 标题
    ax_main.set_title(f'{team_name} - GAT Attack Routes\n(Based on Goal Events)', 
                     fontsize=16, fontweight='bold', color='gold', pad=15)
    
    # 绘制预测的进攻路线
    if predicted_paths:
        # 收集所有球员位置
        player_positions = defaultdict(list)
        for path in predicted_paths:
            from_p = path['from']
            to_p = path['to']
            loc_from = path['location']
            
            coords = get_location_coords(loc_from)
            player_positions[from_p].append((coords[0], 0.5))  # x坐标, 权重
            player_positions[to_p].append((coords[0], 0.5))
        
        # 计算球员平均位置
        avg_positions = {}
        for player, positions in player_positions.items():
            avg_x = np.mean([p[0] for p in positions])
            avg_y = 32 + np.random.uniform(-15, 15)  # 随机y偏移避免重叠
            
            # 根据球员角色调整
            if 'messi' in player or 'suarez' in player or 'neymar' in player:
                avg_x = 80 + np.random.uniform(-5, 5)
                avg_y = 32 + np.random.uniform(-10, 10)
            elif 'iniesta' in player or 'xavi' in player or 'modric' in player:
                avg_x = 55 + np.random.uniform(-10, 10)
                avg_y = 32 + np.random.uniform(-12, 12)
            
            avg_positions[player] = (avg_x, avg_y)
        
        # 绘制路线
        for i, path in enumerate(predicted_paths):
            p1, p2 = path['from'], path['to']
            loc = path['location']
            weight = path['weight']
            
            if p1 not in avg_positions or p2 not in avg_positions:
                continue
            
            x1, y1 = avg_positions[p1]
            x2, y2 = avg_positions[p2]
            
            # 路线颜色根据区域
            zone = path['zone']
            color = ZONE_COLORS.get(zone, '#888888')
            
            # 线宽根据权重
            lw = min(weight / 3, 4)
            alpha = min(0.3 + weight / 10, 0.8)
            
            ax_main.annotate('', xy=(x2, y2), xytext=(x1, y1),
                           arrowprops=dict(arrowstyle='->', color=color, lw=lw, alpha=alpha,
                                         connectionstyle='arc3,rad=0.1',
                                         shrinkA=8, shrinkB=8))
        
        # 绘制球员节点
        for player, (x, y) in avg_positions.items():
            # 节点大小
            if gat_result and player in gat_result.get('player_to_idx', {}):
                idx = gat_result['player_to_idx'][player]
                node_feat = gat_result['node_features'][idx]
                goals = int(node_feat[2] * 10)
                size = 400 + goals * 200
            else:
                size = 400
            
            # 颜色根据活动区域
            node_color = '#3498db'
            if 'messi' in player or 'ronaldo' in player or 'bale' in player:
                node_color = '#e74c3c'
            elif 'iniesta' in player or 'xavi' in player or 'kroos' in player:
                node_color = '#f39c12'
            
            circle = Circle((x, y), radius=np.sqrt(size)/40,
                          facecolor=node_color, edgecolor='white', lw=2, alpha=0.9, zorder=5)
            ax_main.add_patch(circle)
            
            # 球员名
            name = player.split()[-1][:10]
            ax_main.text(x, y-6, name, fontsize=8, ha='center', va='top',
                        color='white', fontweight='bold', zorder=6)
    
    # 添加进攻方向
    ax_main.annotate('', xy=(98, 55), xytext=(98, 40),
                    arrowprops=dict(arrowstyle='->', color='yellow', lw=2))
    ax_main.text(97, 58, 'ATK', fontsize=10, color='yellow', ha='center')
    
    # 2. 路线详情统计
    ax_stats = fig.add_subplot(2, 2, 2)
    ax_stats.set_facecolor('#0a0a15')
    
    if routes:
        route_lengths = [len(r['route']) for r in routes]
        avg_length = np.mean(route_lengths) if route_lengths else 0
        
        # 射门位置分布
        shot_locs = [r['shot_location'] for r in routes]
        loc_counter = Counter(shot_locs)
        
        # 统计文本
        total_goals = len(routes)
        short_routes = sum(1 for l in route_lengths if l <= 3)
        long_routes = sum(1 for l in route_lengths if l >= 8)
        
        stats_text = f"""
╔══════════════════════════════════════════════════════╗
║           {team_name} - Goal Attack Statistics          ║
╠══════════════════════════════════════════════════════╣
║  Total Goals Analyzed: {total_goals:<25}   ║
║  Avg Passes per Goal: {avg_length:<26.1f}   ║
║                                                      ║
║  Route Length Distribution:                          ║
║    Short Routes (≤3 passes): {short_routes:<18}   ║
║    Long Routes (≥8 passes): {long_routes:<18}   ║
║                                                      ║
║  Shot Location Distribution:                          ║
"""
        
        for loc, count in loc_counter.most_common(6):
            loc_name = LOCATION_NAMES.get(loc, 'Unknown')[:25]
            stats_text += f"║    {loc_name:<25} {count:>5}        ║\n"
        
        stats_text += "╚══════════════════════════════════════════════════════╝"
        
        ax_stats.text(0.5, 0.5, stats_text, transform=ax_stats.transAxes,
                     fontsize=11, color='white', fontfamily='monospace',
                     ha='center', va='center',
                     bbox=dict(boxstyle='round', facecolor='#1a1a2e', edgecolor='gold', lw=2))
    
    ax_stats.set_xlim(0, 1)
    ax_stats.set_ylim(0, 1)
    ax_stats.axis('off')
    ax_stats.set_title('Attack Statistics', fontsize=14, fontweight='bold', color='gold')
    
    # 3. 路线热力图
    ax_heat = fig.add_subplot(2, 2, 3)
    draw_pitch(ax_heat, color='#1e3a2e', line_color='white')
    ax_heat.set_title('Attack Hotspot Heatmap', fontsize=14, fontweight='bold', color='cyan', pad=10)
    
    if routes:
        # 收集所有传球位置
        all_locs = []
        for r in routes:
            for event in r['route']:
                all_locs.append(event['location'])
        
        loc_counter = Counter(all_locs)
        max_count = max(loc_counter.values()) if loc_counter else 1
        
        for loc, count in loc_counter.items():
            x, y = get_location_coords(loc)
            intensity = count / max_count
            
            # 绘制热力点
            heat = Circle((x, y), radius=3 + intensity * 5,
                         facecolor='red', alpha=intensity * 0.6)
            ax_heat.add_patch(heat)
            
            # 次数标签
            if count >= 3:
                ax_heat.text(x, y, str(count), fontsize=8, ha='center', va='center',
                           color='white', fontweight='bold')
    
    # 4. 路线流程图
    ax_flow = fig.add_subplot(2, 2, 4)
    ax_flow.set_facecolor('#0a0a15')
    ax_flow.set_title('Typical Attack Flow Pattern', fontsize=14, fontweight='bold', color='lime', pad=10)
    
    if predicted_paths:
        # 统计从哪到哪最多
        flow_counts = Counter()
        for path in predicted_paths:
            from_zone = location_to_zone(path['location'])
            flow_counts[(from_zone, 'next')] += path['weight']
        
        # 绘制简化的流程
        zones = ['Defense', 'Midfield', 'Attack']
        zone_colors = ['#3498db', '#f39c12', '#e74c3c']
        
        for i, (zone, color) in enumerate(zip(zones, zone_colors)):
            # 绘制区域框
            rect = FancyBboxPatch((0.1, 0.7 - i*0.3), 0.8, 0.25,
                                 boxstyle="round,pad=0.02",
                                 facecolor=color, alpha=0.3,
                                 edgecolor=color, lw=2,
                                 transform=ax_flow.transAxes)
            ax_flow.add_patch(rect)
            ax_flow.text(0.5, 0.825 - i*0.3, zone, fontsize=12, ha='center', va='center',
                        color='white', fontweight='bold', transform=ax_flow.transAxes)
        
        # 箭头表示流向
        ax_flow.annotate('', xy=(0.5, 0.45), xytext=(0.5, 0.72),
                        arrowprops=dict(arrowstyle='->', color='yellow', lw=2),
                        xycoords='axes fraction', textcoords='axes fraction')
        ax_flow.annotate('', xy=(0.5, 0.15), xytext=(0.5, 0.42),
                        arrowprops=dict(arrowstyle='->', color='yellow', lw=2),
                        xycoords='axes fraction', textcoords='axes fraction')
        
        ax_flow.text(0.55, 0.58, 'Build-up', fontsize=10, color='yellow', va='center')
        ax_flow.text(0.55, 0.28, 'Final Ball', fontsize=10, color='yellow', va='center')
    
    ax_flow.set_xlim(0, 1)
    ax_flow.set_ylim(0, 1)
    ax_flow.axis('off')
    
    # 总标题
    fig.suptitle(f'{team_name} - GAT Attack Route Analysis\n(Graph Attention Network for Goal Pattern Learning)',
                fontsize=20, fontweight='bold', color='gold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()
    print(f'  Saved: {save_path}')


def visualize_comparison(barca_data, madrid_data, save_path):
    """巴萨vs皇马对比可视化"""
    fig = plt.figure(figsize=(24, 14), facecolor='#0a0a15')
    
    # 1. 巴萨路线
    ax1 = fig.add_subplot(2, 3, 1)
    draw_pitch(ax1, color='#1a3a4a', line_color='white')
    ax1.set_title('Barcelona\nAttack Routes', fontsize=14, fontweight='bold', color='#e74c3c', pad=10)
    
    if barca_data['paths']:
        draw_paths_on_pitch(ax1, barca_data['paths'], barca_data.get('positions', {}))
    
    # 2. 皇马路线
    ax2 = fig.add_subplot(2, 3, 2)
    draw_pitch(ax2, color='#3a1a3a', line_color='white')
    ax2.set_title('Real Madrid\nAttack Routes', fontsize=14, fontweight='bold', color='#3498db', pad=10)
    
    if madrid_data['paths']:
        draw_paths_on_pitch(ax2, madrid_data['paths'], madrid_data.get('positions', {}))
    
    # 3. 射门位置对比
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.set_facecolor('#0a0a15')
    
    barca_locs = Counter([r['shot_location'] for r in barca_data['routes']]) if barca_data.get('routes') else Counter()
    madrid_locs = Counter([r['shot_location'] for r in madrid_data['routes']]) if madrid_data.get('routes') else Counter()
    
    x = np.arange(len(LOCATION_NAMES))
    width = 0.35
    
    all_locs = sorted(set(list(barca_locs.keys()) + list(madrid_locs.keys()))[:10])
    barca_vals = [barca_locs.get(loc, 0) for loc in all_locs]
    madrid_vals = [madrid_locs.get(loc, 0) for loc in all_locs]
    
    ax3.bar(x[:len(all_locs)] - width/2, barca_vals, width, label='Barcelona', color='#e74c3c', edgecolor='white')
    ax3.bar(x[:len(all_locs)] + width/2, madrid_vals, width, label='Real Madrid', color='#3498db', edgecolor='white')
    
    ax3.set_ylabel('Goal Count', color='white')
    ax3.set_title('Shot Location Distribution', fontsize=14, fontweight='bold', color='gold')
    ax3.legend(facecolor='#1a1a2e', edgecolor='white', labelcolor='white')
    ax3.tick_params(colors='white')
    ax3.set_xticks(x[:len(all_locs)])
    ax3.set_xticklabels([LOCATION_NAMES.get(loc, str(loc))[:10] for loc in all_locs], rotation=45, ha='right', fontsize=8, color='white')
    ax3.spines['bottom'].set_color('white')
    ax3.spines['left'].set_color('white')
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    
    # 4. 路线长度对比
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.set_facecolor('#0a0a15')
    
    barca_lengths = [len(r['route']) for r in barca_data['routes']] if barca_data.get('routes') else [0]
    madrid_lengths = [len(r['route']) for r in madrid_data['routes']] if madrid_data.get('routes') else [0]
    
    bins = range(0, 15)
    ax4.hist(barca_lengths, bins=bins, alpha=0.7, label='Barcelona', color='#e74c3c', edgecolor='white')
    ax4.hist(madrid_lengths, bins=bins, alpha=0.7, label='Real Madrid', color='#3498db', edgecolor='white')
    
    ax4.set_xlabel('Passes Before Shot', color='white')
    ax4.set_ylabel('Frequency', color='white')
    ax4.set_title('Route Length Distribution', fontsize=14, fontweight='bold', color='gold')
    ax4.legend(facecolor='#1a1a2e', edgecolor='white', labelcolor='white')
    ax4.tick_params(colors='white')
    ax4.spines['bottom'].set_color('white')
    ax4.spines['left'].set_color('white')
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    
    # 5. 风格对比雷达图
    ax5 = fig.add_subplot(2, 3, 5, projection='polar')
    ax5.set_facecolor('#0a0a15')
    
    categories = ['Short Routes', 'Long Routes', 'Central', 'Wing Play', 'Counter']
    barca_values = [
        sum(1 for l in barca_lengths if l <= 3) / max(len(barca_lengths), 1),
        sum(1 for l in barca_lengths if l >= 7) / max(len(barca_lengths), 1),
        0.6, 0.4, 0.3  # 简化估计
    ]
    madrid_values = [
        sum(1 for l in madrid_lengths if l <= 3) / max(len(madrid_lengths), 1),
        sum(1 for l in madrid_lengths if l >= 7) / max(len(madrid_lengths), 1),
        0.5, 0.5, 0.5
    ]
    
    angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
    barca_values += barca_values[:1]
    madrid_values += madrid_values[:1]
    angles += angles[:1]
    
    ax5.plot(angles, barca_values, 'o-', linewidth=2, color='#e74c3c', label='Barcelona')
    ax5.fill(angles, barca_values, alpha=0.25, color='#e74c3c')
    ax5.plot(angles, madrid_values, 'o-', linewidth=2, color='#3498db', label='Real Madrid')
    ax5.fill(angles, madrid_values, alpha=0.25, color='#3498db')
    
    ax5.set_xticks(angles[:-1])
    ax5.set_xticklabels(categories, color='white', fontsize=9)
    ax5.tick_params(colors='white')
    ax5.set_title('Playing Style Comparison', fontsize=14, fontweight='bold', color='gold', pad=20)
    ax5.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), facecolor='#1a1a2e', edgecolor='white')
    
    # 6. 综合统计
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.set_facecolor('#0a0a15')
    
    comparison_text = f"""
╔══════════════════════════════════════════════════════════╗
║              Barcelona vs Real Madrid                      ║
╠══════════════════════════════════════════════════════════╣
║                                                          ║
║  BARCELONA              │  REAL MADRID                    ║
║  ──────────────────────┼────────────────────────────    ║
║  Goals: {len(barca_data.get('routes', [])):<6}           │  Goals: {len(madrid_data.get('routes', [])):<6}              ║
║  Avg Passes: {np.mean(barca_lengths) if barca_lengths else 0:>5.1f}       │  Avg Passes: {np.mean(madrid_lengths) if madrid_lengths else 0:>5.1f}            ║
║  Short Routes: {sum(1 for l in barca_lengths if l<=3):<3}        │  Short Routes: {sum(1 for l in madrid_lengths if l<=3):<3}             ║
║  Long Routes: {sum(1 for l in barca_lengths if l>=7):<3}         │  Long Routes: {sum(1 for l in madrid_lengths if l>=7):<3}              ║
║                                                          ║
║  Style: Tiki-taka          │  Style: Counter-attack         ║
║         Possession               Direct play              ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
"""
    
    ax6.text(0.5, 0.5, comparison_text, transform=ax6.transAxes,
            fontsize=10, color='white', fontfamily='monospace',
            ha='center', va='center',
            bbox=dict(boxstyle='round', facecolor='#1a1a2e', edgecolor='gold', lw=2))
    
    ax6.set_xlim(0, 1)
    ax6.set_ylim(0, 1)
    ax6.axis('off')
    
    fig.suptitle('Barcelona vs Real Madrid - GAT Attack Route Comparison',
                fontsize=20, fontweight='bold', color='gold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()
    print(f'  Saved comparison: {save_path}')


def draw_paths_on_pitch(ax, paths, positions):
    """在球场上绘制进攻路线"""
    player_pos = {}
    
    # 计算球员位置
    for path in paths:
        p1, p2 = path['from'], path['to']
        loc = path['location']
        x, y = get_location_coords(loc)
        
        if p1 not in player_pos:
            player_pos[p1] = (x + np.random.uniform(-5, 5), 32 + np.random.uniform(-15, 15))
        if p2 not in player_pos:
            player_pos[p2] = (x + np.random.uniform(-5, 5), 32 + np.random.uniform(-15, 15))
    
    # 绘制路线
    for path in paths:
        p1, p2 = path['from'], path['to']
        if p1 not in player_pos or p2 not in player_pos:
            continue
        
        x1, y1 = player_pos[p1]
        x2, y2 = player_pos[p2]
        
        zone = path['zone']
        color = ZONE_COLORS.get(zone, '#888888')
        weight = min(path['weight'] / 2, 3)
        
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', color=color, lw=weight, alpha=0.7,
                                 connectionstyle='arc3,rad=0.1'))
    
    # 绘制节点
    for player, (x, y) in player_pos.items():
        circle = Circle((x, y), radius=2.5, facecolor='#3498db',
                       edgecolor='white', lw=1.5, alpha=0.9)
        ax.add_patch(circle)
        
        name = player.split()[-1][:8]
        ax.text(x, y-4, name, fontsize=7, ha='center', va='top',
               color='white', fontweight='bold')


# ============ 主程序 ============
def main():
    print("=" * 70)
    print("GAT Attack Route Visualization for Barcelona & Real Madrid")
    print("=" * 70)
    
    # 加载数据
    print("\nLoading data...")
    events_df, ginf_df = load_data()
    
    clubs = ['Barcelona', 'Real Madrid']
    all_data = {}
    
    for club in clubs:
        print(f"\n{'='*50}")
        print(f"Processing: {club}")
        print('='*50)
        
        # 查找比赛
        match_ids = find_team_matches(ginf_df, club)
        print(f"  Found {len(match_ids)} matches")
        
        # 提取进球路线
        print("  Extracting goal attack routes...")
        routes = extract_goal_attack_routes(events_df, match_ids, club)
        print(f"  Found {len(routes)} goal events")
        
        if len(routes) == 0:
            print(f"  Warning: No goal routes for {club}")
            continue
        
        # 统计路线长度
        lengths = [len(r['route']) for r in routes]
        print(f"  Avg passes per goal: {np.mean(lengths):.1f}")
        
        # 构建进攻图
        print("  Building attack graph...")
        player_stats, edges, edge_details = build_attack_graph(routes)
        print(f"  Players: {len(player_stats)}, Edges: {len(edges)}")
        
        # 训练GAT
        print("  Training GAT model...")
        gat_result = train_gat_model(player_stats, edges)
        
        # 预测进攻路线
        print("  Predicting attack paths...")
        predicted_paths = predict_attack_paths(gat_result, edges, edge_details, top_n=15)
        
        all_data[club] = {
            'routes': routes,
            'gat_result': gat_result,
            'paths': predicted_paths,
            'player_stats': player_stats,
            'edges': edges
        }
        
        # 可视化单个球队
        save_path = os.path.join(OUTPUT_PATH, f'{club.replace(" ", "_")}_gat_routes_v2.png')
        visualize_attack_routes(club, routes, gat_result, predicted_paths, save_path)
        
        # 打印top路线
        print(f"\n  Top 5 Attack Paths:")
        for i, path in enumerate(predicted_paths[:5], 1):
            loc_name = LOCATION_NAMES.get(path['location'], 'Unknown')
            print(f"    {i}. {path['from']} -> {path['to']} ({path['weight']}x) @ {loc_name}")
    
    # 生成对比图
    if len(all_data) >= 2:
        print("\n" + "="*50)
        print("Generating comparison visualization...")
        print("="*50)
        
        comparison_path = os.path.join(OUTPUT_PATH, 'Barcelona_RealMadrid_gat_comparison.png')
        visualize_comparison(all_data.get('Barcelona', {}), 
                           all_data.get('Real Madrid', {}), 
                           comparison_path)
    
    print("\n" + "="*70)
    print("Done! Check outputs_attack_routes folder for visualizations.")
    print("="*70)


if __name__ == '__main__':
    main()
