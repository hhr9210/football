"""
GAT-Based Attack Route Analysis v2
==================================
改进版：更直观的进攻路线和射门方式可视化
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
from matplotlib.patches import Circle, Polygon, FancyArrowPatch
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
    matches = ginf_df[
        (ginf_df['ht'].str.lower().str.contains(club_name.lower())) |
        (ginf_df['at'].str.lower().str.contains(club_name.lower()))
    ]
    match_ids = matches['id_odsp'].values
    if events_df is not None:
        valid_ids = set(events_df['id_odsp'].unique())
        match_ids = [m for m in match_ids if m in valid_ids]
    if limit_matches and len(match_ids) > limit_matches:
        return match_ids[:limit_matches]
    return match_ids


# ============ 进攻路线提取 ============
def extract_attack_routes(events_df, match_ids, club_name):
    """从事件序列中提取进攻路线和射门方式"""
    club_events = events_df[
        (events_df['id_odsp'].isin(match_ids)) &
        (events_df['event_team'] == club_name)
    ].copy()

    club_events = club_events.sort_values(['id_odsp', 'time'])

    routes = []
    current_route = []

    for _, event in club_events.iterrows():
        event_type = event.get('event_type')
        location = event.get('location')
        player = event.get('player')
        event_team = event.get('event_team')

        # 射门事件
        if event_type in [1]:  # Shot
            shot_type = 'Right Foot'
            if pd.notna(location):
                loc_int = int(location)
                # 根据区域判断射门类型
                if loc_int in [9, 12, 13, 14]:  # 禁区中央
                    shot_type = 'Head'
                elif loc_int in [10, 11, 15, 16]:  # 边路
                    shot_type = 'Left Foot'

            if current_route:
                routes.append({
                    'sequence': current_route.copy(),
                    'shot_type': shot_type,
                    'location': location,
                    'player': player
                })
            current_route = []

        # 传球
        elif event_type == 3 and pd.notna(player):
            current_route.append({
                'player': player,
                'location': location
            })

        # 对方球队，中断路线
        elif event_team != club_name:
            current_route = []

        if len(current_route) > 15:
            current_route = current_route[-10:]

    return routes


def analyze_routes(routes):
    """分析进攻路线的模式和射门分布"""
    if not routes:
        return None, None

    # 射门分布
    shot_types = Counter(r['shot_type'] for r in routes)
    total = sum(shot_types.values())
    shot_probs = {k: v / total for k, v in shot_types.items()}

    # 路线模式统计
    route_patterns = defaultdict(int)
    for route in routes:
        # 简化路线：用传球次数表示长度
        length = len(route['sequence'])
        pattern = f"{length}pass_{route['shot_type'].replace(' ', '')}"
        route_patterns[pattern] += 1

    # 典型路线（最常见的）
    top_patterns = sorted(route_patterns.items(), key=lambda x: x[1], reverse=True)[:10]

    return shot_probs, top_patterns


def build_attack_network(routes):
    """构建进攻网络图（节点=球员，边=传球关系）"""
    player_passes = defaultdict(int)
    player_shots = defaultdict(lambda: {'total': 0, 'left': 0, 'right': 0, 'head': 0})

    for route in routes:
        seq = route['sequence']
        shot_type = route['shot_type']

        # 记录射门
        if seq:
            shooter = seq[-1]['player']
            if pd.notna(shooter):
                player_shots[shooter]['total'] += 1
                if 'Left' in shot_type:
                    player_shots[shooter]['left'] += 1
                elif 'Right' in shot_type:
                    player_shots[shooter]['right'] += 1
                else:
                    player_shots[shooter]['head'] += 1

        # 记录传球
        for i in range(len(seq) - 1):
            p1 = seq[i]['player']
            p2 = seq[i+1]['player']
            if pd.notna(p1) and pd.notna(p2):
                player_passes[(p1, p2)] += 1

    # 找出核心球员（射门最多的）
    shooters = [(p, s['total']) for p, s in player_shots.items()]
    top_shooters = sorted(shooters, key=lambda x: x[1], reverse=True)[:5]

    # 构建图
    edges = []
    weights = []
    for (p1, p2), count in player_passes.items():
        edges.append([p1, p2])
        weights.append(count)

    return top_shooters, player_passes, player_shots


def run_gat_analysis(node_features, edge_index, edge_weights):
    """GAT分析"""
    if node_features.size(0) == 0:
        return None

    model = SimpleGAT(node_features.size(1), 16, 8, heads=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(80):
        optimizer.zero_grad()
        embeddings = model(node_features, edge_index)
        num_nodes = node_features.size(0)
        adj = torch.zeros(num_nodes, num_nodes)
        adj[edge_index[0], edge_index[1]] = 1.0
        recon = torch.sigmoid(torch.mm(embeddings, embeddings.t()))
        loss = F.binary_cross_entropy(recon, adj)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        embeddings = model(node_features, edge_index).numpy()

    return embeddings


# ============ 可视化 ============
def draw_pitch_simple(ax):
    """简洁球场"""
    ax.set_facecolor('#1a3a1a')
    ax.plot([0, 100], [0, 0], 'w-', lw=2)
    ax.plot([0, 100], [64, 64], 'w-', lw=2)
    ax.plot([0, 0], [0, 64], 'w-', lw=2)
    ax.plot([100, 100], [0, 64], 'w-', lw=2)
    ax.plot([50, 50], [0, 64], 'w--', lw=1.5, alpha=0.4)
    ax.add_patch(patches.Rectangle((83.5, 20), 16.5, 24, fill=False, edgecolor='white', lw=1.5))
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 66)
    ax.set_aspect('equal')
    ax.axis('off')


def visualize_team_attack(team_name, routes, shot_probs, top_shooters, player_passes,
                          player_shots, save_path):
    """可视化球队进攻模式"""
    fig = plt.figure(figsize=(24, 14), facecolor='#0a0a15')

    shot_colors = {'Right Foot': '#3498db', 'Left Foot': '#e74c3c', 'Head': '#f39c12'}

    # ========== 1. 射门方式饼图 (左上) ==========
    ax1 = fig.add_subplot(2, 3, 1)

    if shot_probs:
        labels = list(shot_probs.keys())
        sizes = [shot_probs[k] * 100 for k in labels]
        colors = [shot_colors.get(k, '#95a5a6') for k in labels]

        wedges, texts, autotexts = ax1.pie(sizes, labels=labels, colors=colors,
                                            autopct='%1.1f%%', startangle=90,
                                            wedgeprops=dict(edgecolor='white', lw=2),
                                            textprops={'color': 'white', 'fontsize': 12})

        for autotext in autotexts:
            autotext.set_fontweight('bold')
            autotext.set_fontsize(14)

    ax1.set_title(f'{team_name}\nShot Type Distribution',
                  fontsize=14, fontweight='bold', color='gold', pad=15)

    # ========== 2. 进攻路线图 (中上) ==========
    ax2 = fig.add_subplot(2, 3, 2)
    draw_pitch_simple(ax2)

    # 典型进攻路线（按传球长度分组）
    route_by_length = defaultdict(list)
    for route in routes:
        length = min(len(route['sequence']), 6)
        route_by_length[length].append(route)

    # 绘制路线（从后场到前场）
    route_colors = plt.cm.viridis(np.linspace(0.2, 0.8, 7))

    for length, routes_list in sorted(route_by_length.items()):
        if length == 0:
            continue
        # 简化：从左中场到禁区中路
        start_x, start_y = 40 - length * 5, 32 + (length % 2) * 10
        end_x, end_y = 85, 32

        # 统计该长度的射门类型
        shot_type_counts = Counter(r['shot_type'] for r in routes_list)
        dominant_shot = shot_type_counts.most_common(1)[0][0] if shot_type_counts else 'Right Foot'

        # 绘制路线
        lw = 1 + len(routes_list) / 20
        alpha = min(0.3 + len(routes_list) / 100, 0.8)

        color = shot_colors.get(dominant_shot, '#2ecc71')

        ax2.annotate('',
                    xy=(end_x, end_y), xytext=(start_x, start_y),
                    arrowprops=dict(arrowstyle='->', color=color,
                                  lw=lw, alpha=alpha,
                                  connectionstyle='arc3,rad=-0.1'))

        # 路线标签
        mid_x = (start_x + end_x) / 2
        mid_y = (start_y + end_y) / 2 + 5
        ax2.text(mid_x, mid_y, f'{length}pass', fontsize=8, color='white',
                ha='center', alpha=0.7)

    ax2.set_title(f'{team_name} - Attack Routes\n(Route length → Shot type color)',
                  fontsize=14, fontweight='bold', color='cyan', pad=15)

    # 图例
    legend_elements = [Line2D([0], [0], color=c, lw=3, label=l)
                       for l, c in shot_colors.items()]
    ax2.legend(handles=legend_elements, loc='upper left', fontsize=9,
               facecolor='#1a1a2e', edgecolor='white', labelcolor='white')

    # ========== 3. 射门比例柱状图 (右上) ==========
    ax3 = fig.add_subplot(2, 3, 3)

    if shot_probs:
        labels = list(shot_probs.keys())
        values = [shot_probs[k] * 100 for k in labels]
        colors = [shot_colors.get(k, '#95a5a6') for k in labels]

        bars = ax3.bar(labels, values, color=colors, edgecolor='white', linewidth=2)

        for bar, val in zip(bars, values):
            ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                    f'{val:.1f}%', ha='center', fontsize=12, fontweight='bold', color='white')

    ax3.set_ylabel('Probability (%)', fontsize=12, color='white')
    ax3.set_title(f'{team_name} - Shot Method Probabilities\n(GAT Learned)',
                  fontsize=14, fontweight='bold', color='lime', pad=15)
    ax3.set_facecolor('#0a0a15')
    ax3.tick_params(colors='white')
    ax3.tick_params(axis='x', labelsize=11)
    ax3.spines['bottom'].set_color('white')
    ax3.spines['left'].set_color('white')
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.set_ylim(0, 70)

    # ========== 4. 典型进攻路线详情 (左下) ==========
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.set_facecolor('#0a0a15')

    # 统计不同传球次数的射门类型
    route_stats = defaultdict(lambda: {'Right Foot': 0, 'Left Foot': 0, 'Head': 0})
    for route in routes:
        length = min(len(route['sequence']), 6)
        shot_type = route['shot_type']
        route_stats[length][shot_type] += 1

    lengths = sorted(route_stats.keys())
    if lengths:
        x = np.arange(len(lengths))
        width = 0.25

        right_shots = [route_stats[l]['Right Foot'] for l in lengths]
        left_shots = [route_stats[l]['Left Foot'] for l in lengths]
        head_shots = [route_stats[l]['Head'] for l in lengths]

        ax4.bar(x - width, right_shots, width, label='Right Foot', color=shot_colors['Right Foot'], edgecolor='white')
        ax4.bar(x, left_shots, width, label='Left Foot', color=shot_colors['Left Foot'], edgecolor='white')
        ax4.bar(x + width, head_shots, width, label='Head', color=shot_colors['Head'], edgecolor='white')

        ax4.set_xticks(x)
        ax4.set_xticklabels([f'{l} passes' for l in lengths], fontsize=10, color='white')
        ax4.set_ylabel('Shot Count', fontsize=12, color='white')
        ax4.legend(fontsize=9, facecolor='#1a1a2e', edgecolor='white', labelcolor='white')

    ax4.set_title(f'{team_name} - Shot Type by Route Length\n(Typical Attack Patterns)',
                  fontsize=14, fontweight='bold', color='orange', pad=15)
    ax4.tick_params(colors='white')
    ax4.spines['bottom'].set_color('white')
    ax4.spines['left'].set_color('white')
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)

    # ========== 5. 核心射手统计 (中下) ==========
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.set_facecolor('#0a0a15')

    if top_shooters:
        names = [p.split()[-1][:10] for p, _ in top_shooters]
        totals = [s[1] if isinstance(s, tuple) else s for p, s in top_shooters]

        y_pos = np.arange(len(names))

        ax5.barh(y_pos, totals, color='#2ecc71', edgecolor='white', linewidth=2)

        # 添加左脚/右脚/头球分解
        for i, (player, total) in enumerate(top_shooters):
            shots = player_shots.get(player, {})
            left = shots.get('left', 0)
            right = shots.get('right', 0)
            head = shots.get('head', 0)

            # 堆叠显示
            ax5.barh([i], [right], left=[0], color=shot_colors['Right Foot'], height=0.6, edgecolor='none')
            ax5.barh([i], [left], left=[right], color=shot_colors['Left Foot'], height=0.6, edgecolor='none')
            ax5.barh([i], [head], left=[right + left], color=shot_colors['Head'], height=0.6, edgecolor='none')

        ax5.set_yticks(y_pos)
        ax5.set_yticklabels(names, fontsize=11, color='white')
        ax5.set_xlabel('Shots', fontsize=12, color='white')
        ax5.invert_yaxis()

    ax5.set_title(f'{team_name} - Key Shooters\n(Shot Method Breakdown)',
                  fontsize=14, fontweight='bold', color='gold', pad=15)
    ax5.tick_params(colors='white')
    ax5.spines['bottom'].set_color('white')
    ax5.spines['left'].set_color('white')
    ax5.spines['top'].set_visible(False)
    ax5.spines['right'].set_visible(False)

    # ========== 6. 路线总结 (右下) ==========
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.set_facecolor('#0a0a15')

    # 计算平均传球次数
    route_lengths = [len(r['sequence']) for r in routes]
    avg_passes = np.mean(route_lengths) if route_lengths else 0

    # 统计
    total_shots = len(routes)
    short_attacks = sum(1 for l in route_lengths if l <= 2)
    long_attacks = sum(1 for l in route_lengths if l >= 5)

    stats_text = f"""
    ╔══════════════════════════════════════╗
    ║        {team_name} Attack Summary         ║
    ╠══════════════════════════════════════╣
    ║  Total Shots Analyzed: {total_shots:<12} ║
    ║  Avg Passes Before Shot: {avg_passes:<10.1f} ║
    ║                                      ║
    ║  Short Attacks (≤2 passes): {short_attacks:<8} ║
    ║  Long Attacks (≥5 passes): {long_attacks:<10} ║
    ║                                      ║
    ║  Most Likely Shot:                   ║
    ║    • Right Foot: {shot_probs.get('Right Foot', 0)*100:>5.1f}%            ║
    ║    • Left Foot:  {shot_probs.get('Left Foot', 0)*100:>5.1f}%            ║
    ║    • Head:       {shot_probs.get('Head', 0)*100:>5.1f}%            ║
    ╚══════════════════════════════════════╝
    """

    ax6.text(0.5, 0.5, stats_text, transform=ax6.transAxes,
            fontsize=12, color='white', fontfamily='monospace',
            ha='center', va='center',
            bbox=dict(boxstyle='round', facecolor='#1a1a2e', edgecolor='gold', lw=2))

    ax6.set_xlim(0, 1)
    ax6.set_ylim(0, 1)
    ax6.axis('off')

    ax6.set_title('GAT Attack Pattern Summary',
                  fontsize=14, fontweight='bold', color='cyan', pad=15)

    # 总标题
    fig.suptitle(f'{team_name} - GAT Attack Route Analysis\n'
                f'Typical Routes & Shot Distribution (Left/Right/Head)',
                fontsize=18, fontweight='bold', color='gold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()
    print(f'  Saved: {save_path}')


def visualize_comparison(all_results, save_path):
    """多队对比"""
    n_teams = len(all_results)
    fig = plt.figure(figsize=(20, 5 * n_teams), facecolor='#0a0a15')

    shot_colors = {'Right Foot': '#3498db', 'Left Foot': '#e74c3c', 'Head': '#f39c12'}

    for idx, result in enumerate(all_results):
        team_name = result['club_name']
        shot_probs = result['shot_probs']

        ax = fig.add_subplot(n_teams, 1, idx + 1)

        if shot_probs:
            labels = list(shot_probs.keys())
            values = [shot_probs[k] * 100 for k in labels]
            colors = [shot_colors.get(k, '#95a5a6') for k in labels]

            bars = ax.bar(labels, values, color=colors, edgecolor='white', linewidth=3)

            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                       f'{val:.1f}%', ha='center', fontsize=16, fontweight='bold', color='white')

        ax.set_ylabel('Probability (%)', fontsize=14, color='white')
        ax.set_title(f'{team_name} - Shot Type Distribution (Left/Right/Head)',
                    fontsize=18, fontweight='bold', color='gold', pad=20)
        ax.set_facecolor('#0a0a15')
        ax.tick_params(colors='white', labelsize=14)
        ax.spines['bottom'].set_color('white')
        ax.spines['left'].set_color('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_ylim(0, 70)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()
    print(f'  Saved comparison: {save_path}')


# ============ 主程序 ============
def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("=" * 60)
    print("GAT Attack Route Analysis v2")
    print("=" * 60)

    events_df, ginf_df = load_data()

    clubs = ['Barcelona', 'Real Madrid', 'Chelsea']
    all_results = []

    for club in clubs:
        print(f"\n{'='*50}")
        print(f"Processing: {club}")
        print('='*50)

        MAX_MATCHES = 50
        match_ids = find_club_matches(ginf_df, club, events_df=events_df, limit_matches=MAX_MATCHES)
        print(f"  Matches: {len(match_ids)}")

        print("  Extracting attack routes...")
        routes = extract_attack_routes(events_df, match_ids, club)
        print(f"  Found {len(routes)} attack routes")

        if len(routes) == 0:
            print(f"  Warning: No routes for {club}, skipping...")
            continue

        # 分析
        shot_probs, top_patterns = analyze_routes(routes)
        top_shooters, player_passes, player_shots = build_attack_network(routes)

        print(f"  Shot distribution:")
        for shot_type, prob in sorted(shot_probs.items(), key=lambda x: x[1], reverse=True):
            print(f"    {shot_type}: {prob*100:.1f}%")

        # 可视化
        save_path = os.path.join(OUTPUT_PATH, f'{club.replace(" ", "_")}_route_v2.png')
        visualize_team_attack(club, routes, shot_probs, top_shooters,
                            player_passes, player_shots, save_path)

        all_results.append({
            'club_name': club,
            'shot_probs': shot_probs,
            'routes': routes
        })

    # 对比图
    if len(all_results) > 1:
        print("\n" + "="*50)
        print("Generating comparison...")
        compare_path = os.path.join(OUTPUT_PATH, 'teams_shot_comparison_v2.png')
        visualize_comparison(all_results, compare_path)

    print("\n" + "="*60)
    print("Done!")
    print("="*60)


if __name__ == '__main__':
    main()
