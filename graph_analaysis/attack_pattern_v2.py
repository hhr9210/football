"""
进攻路线可视化 - 大改版
白色背景 + 节点连线 + 完整传球标注 + 射门统计
"""

import os
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Circle, Arc
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings('ignore')

# ============ 配置 ============
DATA_PATH = r'd:\desktop\soccer\new - 副本\dataset'
OUTPUT_PATH = r'd:\desktop\soccer\new - 副本\outputs_attack_routes'

# 射门颜色
SHOT_COLORS = {
    'Right Foot': '#E74C3C',
    'Left Foot': '#F39C12',
    'Head': '#3498DB'
}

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


# ============ 位置转换 ============
def location_to_coords(location):
    """将location ID转换为球场坐标"""
    location_mapping = {
        1: (15, 34), 2: (10, 34), 4: (12, 12), 5: (12, 56),
        6: (42, 34), 7: (40, 22), 8: (40, 46), 15: (52, 34),
        16: (48, 52), 17: (48, 16),
        3: (68, 34), 9: (88, 34), 10: (80, 18), 11: (80, 50),
        12: (90, 34), 13: (75, 26), 14: (75, 42), 18: (100, 34),
    }
    if pd.isna(location):
        return (50, 34)
    try:
        return location_mapping.get(int(location), (50, 34))
    except:
        return (50, 34)


# ============ 数据提取 ============
def extract_all_data(events_df, match_ids, club_name):
    """提取所有数据 - 修复版"""
    # 获取俱乐部事件
    club_events = events_df[
        (events_df['id_odsp'].isin(match_ids)) &
        (events_df['event_team'].str.lower().str.contains(club_name.lower()))
    ].copy()

    club_events = club_events.sort_values(['id_odsp', 'time'])

    print(f"    Club events: {len(club_events)}")

    # 1. 提取路线数据
    routes = []
    current_route = []

    for _, event in club_events.iterrows():
        event_type = event.get('event_type')
        location = event.get('location')
        player = event.get('player')
        event_team = event.get('event_team')
        bodypart = event.get('bodypart')

        if event_type == 1:  # Shot
            shot_type = 'Right Foot'
            if pd.notna(bodypart):
                bp = int(bodypart)
                if bp == 1:
                    shot_type = 'Right Foot'
                elif bp == 2:
                    shot_type = 'Left Foot'
                elif bp == 3:
                    shot_type = 'Head'

            if current_route:
                routes.append({
                    'sequence': current_route.copy(),
                    'shot_type': shot_type,
                    'location': location
                })
            current_route = []

        elif event_type == 3 and pd.notna(player):  # Pass
            current_route.append({'player': player, 'location': location})

        elif event_team != club_name:
            current_route = []

        if len(current_route) > 15:
            current_route = current_route[-10:]

    print(f"    Routes: {len(routes)}")

    # 2. 提取所有球员和位置
    all_players = set()
    player_locations = defaultdict(list)

    for _, event in club_events.iterrows():
        player = event.get('player')
        location = event.get('location')

        if pd.notna(player):
            all_players.add(player)
            if pd.notna(location):
                x, y = location_to_coords(location)
                player_locations[player].append((x, y))

    # 计算每个球员的平均位置
    positions = {}
    for player, locs in player_locations.items():
        if locs:
            avg_x = np.mean([l[0] for l in locs])
            avg_y = np.mean([l[1] for l in locs])
            positions[player] = (avg_x, avg_y)

    print(f"    Players with positions: {len(positions)}")

    # 3. 提取边（传球连接）
    edges = defaultdict(lambda: {'count': 0, 'shot_types': {'Right Foot': 0, 'Left Foot': 0, 'Head': 0}})

    for route in routes:
        seq = route['sequence']
        shot_type = route['shot_type']
        for i in range(len(seq) - 1):
            p1 = seq[i]['player']
            p2 = seq[i + 1]['player']
            if pd.notna(p1) and pd.notna(p2) and p1 != p2:
                edges[(p1, p2)]['count'] += 1
                edges[(p1, p2)]['shot_types'][shot_type] += 1

    print(f"    Pass connections: {len(edges)}")

    # 4. 球员射门统计
    player_shots = defaultdict(lambda: {'Right Foot': 0, 'Left Foot': 0, 'Head': 0})

    for route in routes:
        if route['sequence']:
            shooter = route['sequence'][-1]['player']
            if pd.notna(shooter):
                player_shots[shooter][route['shot_type']] += 1

    return routes, positions, edges, player_shots


# ============ 可视化 ============
def draw_pitch_white(ax):
    """绘制白底球场"""
    ax.set_facecolor('white')

    # 边界
    ax.plot([0, 105], [0, 0], color='#333333', lw=2)
    ax.plot([0, 105], [68, 68], color='#333333', lw=2)
    ax.plot([0, 0], [0, 68], color='#333333', lw=2)
    ax.plot([105, 105], [0, 68], color='#333333', lw=2)

    # 中线
    ax.plot([52.5, 52.5], [0, 68], color='#333333', lw=1.5)

    # 中圈
    center_circle = Circle((52.5, 34), 9.15, fill=False, edgecolor='#333333', lw=1.5)
    ax.add_patch(center_circle)

    # 禁区
    ax.add_patch(patches.Rectangle((0, 13.84), 16.5, 40.32, fill=False, edgecolor='#333333', lw=1.5))
    ax.add_patch(patches.Rectangle((88.5, 13.84), 16.5, 40.32, fill=False, edgecolor='#333333', lw=1.5))

    # 小禁区
    ax.add_patch(patches.Rectangle((0, 24.84), 5.5, 18.32, fill=False, edgecolor='#333333', lw=1.5))
    ax.add_patch(patches.Rectangle((99.5, 24.84), 5.5, 18.32, fill=False, edgecolor='#333333', lw=1.5))

    # 禁区弧
    ax.add_patch(Arc((11, 34), 18.3, 18.3, angle=0, theta1=310, theta2=50, color='#333333', lw=1.5))
    ax.add_patch(Arc((94, 34), 18.3, 18.3, angle=0, theta1=130, theta2=230, color='#333333', lw=1.5))

    # 球门
    ax.plot([0, 0], [30.34, 37.66], color='#333333', lw=4)
    ax.plot([105, 105], [30.34, 37.66], color='#333333', lw=4)

    ax.set_xlim(-3, 108)
    ax.set_ylim(-3, 71)
    ax.set_aspect('equal')
    ax.axis('off')

    return ax


def get_dominant_shot_type(shot_dict):
    """获取主要射门类型"""
    max_count = 0
    dominant = 'Right Foot'
    for stype, count in shot_dict.items():
        if count > max_count:
            max_count = count
            dominant = stype
    return dominant


def visualize_team(team_name, routes, positions, edges, player_shots, save_path):
    """可视化球队"""

    fig = plt.figure(figsize=(18, 14), facecolor='white')
    ax = fig.add_subplot(111)

    # 1. 绘制白底球场
    draw_pitch_white(ax)

    # 2. 绘制边（传球连接）- 在节点下方绘制
    for (p1, p2), data in edges.items():
        if p1 in positions and p2 in positions:
            x1, y1 = positions[p1]
            x2, y2 = positions[p2]

            # 线宽根据传球次数
            weight = min(data['count'] / 10, 1) * 4 + 1.5
            alpha = min(0.4 + data['count'] / 30, 0.85)

            ax.plot([x1, x2], [y1, y2], '#3498DB', lw=weight, alpha=alpha, zorder=2)

            # 在连线中点标注传球次数
            mid_x = (x1 + x2) / 2
            mid_y = (y1 + y2) / 2
            ax.text(mid_x, mid_y, f"{data['count']}", fontsize=6, color='white',
                   ha='center', va='center', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='#333333', alpha=0.8),
                   zorder=3)

    # 3. 绘制节点（球员）
    for player, (x, y) in positions.items():
        shots = player_shots.get(player, {'Right Foot': 0, 'Left Foot': 0, 'Head': 0})
        total_shots = sum(shots.values())

        if total_shots > 0:
            dominant = get_dominant_shot_type(shots)
            color = SHOT_COLORS[dominant]
            size = 600 + total_shots * 50
        else:
            color = '#27AE60'  # 绿色表示只有传球
            size = 400

        # 绘制节点
        circle = Circle((x, y), radius=np.sqrt(size)/35,
                       facecolor=color, edgecolor='white', lw=3, zorder=5)
        ax.add_patch(circle)

        # 球员名字
        name = player.split()[-1][:10] if player else ''
        ax.text(x, y - 5, name, fontsize=9, color='#333333',
               ha='center', va='top', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9),
               zorder=6)

        # 射门统计
        if total_shots > 0:
            r = shots['Right Foot']
            l = shots['Left Foot']
            h = shots['Head']
            shot_label = f"R:{r} L:{l} H:{h}"
            ax.text(x, y + 5, shot_label, fontsize=8, color='#333333',
                   ha='center', va='bottom', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=color, lw=2),
                   zorder=6)

    # 4. 标题
    total_r = sum(s['Right Foot'] for s in player_shots.values())
    total_l = sum(s['Left Foot'] for s in player_shots.values())
    total_h = sum(s['Head'] for s in player_shots.values())

    ax.set_title(f'{team_name} - Attack Network Analysis\n'
                f'Total Shots: {total_r + total_l + total_h} | '
                f'Right Foot: {total_r} | Left Foot: {total_l} | Head: {total_h}',
                fontsize=16, fontweight='bold', color='#333333', pad=20)

    # 5. 进攻方向
    ax.annotate('', xy=(102, 65), xytext=(90, 65),
               arrowprops=dict(arrowstyle='->', color='#333333', lw=2))
    ax.text(96, 68, 'Attack Direction', fontsize=11, color='#333333',
           ha='center', fontweight='bold')

    # 6. 图例
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#E74C3C',
               markersize=18, label='Right Foot Shooter', markeredgecolor='white', markeredgewidth=2),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#F39C12',
               markersize=18, label='Left Foot Shooter', markeredgecolor='white', markeredgewidth=2),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#3498DB',
               markersize=18, label='Head Shooter', markeredgecolor='white', markeredgewidth=2),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#27AE60',
               markersize=15, label='Passer Only', markeredgecolor='white', markeredgewidth=2),
        Line2D([0], [0], color='#3498DB', lw=4, label='Pass Connection'),
    ]

    ax.legend(handles=legend_elements, loc='upper left', fontsize=10,
             framealpha=0.95, edgecolor='#333333', fancybox=True,
             labelspacing=1.2)

    # 7. 统计信息框
    stats_text = (f"Players: {len(positions)}\n"
                 f"Pass Connections: {len(edges)}\n"
                 f"Total Routes: {len(routes)}")

    ax.text(0.98, 0.02, stats_text, transform=ax.transAxes,
           fontsize=10, color='#333333', ha='right', va='bottom',
           bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#333333', lw=2))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()

    print(f'  Saved: {save_path}')


def generate_comparison(all_results, save_path):
    """生成对比图"""
    fig, axes = plt.subplots(1, 3, figsize=(24, 9), facecolor='white')

    for idx, (team_name, result) in enumerate(all_results.items()):
        ax = axes[idx]

        draw_pitch_white(ax)

        positions = result['positions']
        edges = result['edges']
        player_shots = result['player_shots']

        # 绘制边
        for (p1, p2), data in edges.items():
            if p1 in positions and p2 in positions:
                x1, y1 = positions[p1]
                x2, y2 = positions[p2]

                weight = min(data['count'] / 10, 1) * 3 + 1
                ax.plot([x1, x2], [y1, y2], '#3498DB', lw=weight, alpha=0.6, zorder=2)

        # 绘制节点
        for player, (x, y) in positions.items():
            shots = player_shots.get(player, {'Right Foot': 0, 'Left Foot': 0, 'Head': 0})
            total = sum(shots.values())

            if total > 0:
                dominant = get_dominant_shot_type(shots)
                color = SHOT_COLORS[dominant]
                size = 500 + total * 40
            else:
                color = '#27AE60'
                size = 350

            circle = Circle((x, y), radius=np.sqrt(size)/35,
                           facecolor=color, edgecolor='white', lw=2, zorder=4)
            ax.add_patch(circle)

            name = player.split()[-1][:8] if player else ''
            ax.text(x, y - 4, name, fontsize=8, color='#333333',
                   ha='center', va='top', fontweight='bold', zorder=5)

        total_r = sum(s['Right Foot'] for s in player_shots.values())
        total_l = sum(s['Left Foot'] for s in player_shots.values())
        total_h = sum(s['Head'] for s in player_shots.values())

        ax.set_title(f'{team_name}\nR:{total_r} L:{total_l} H:{total_h}',
                    fontsize=13, fontweight='bold', color='#333333', pad=15)

        ax.annotate('', xy=(102, 65), xytext=(92, 65),
                   arrowprops=dict(arrowstyle='->', color='#333333', lw=1.5))
        ax.text(97, 68, 'ATK', fontsize=10, color='#333333',
               ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f'  Saved comparison: {save_path}')


# ============ 主程序 ============
def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("=" * 60)
    print("Attack Network Visualization - MAJOR UPDATE")
    print("White Background + Nodes + Connections + Stats")
    print("=" * 60)

    events_df, ginf_df = load_data()

    clubs = ['Chelsea', 'Real Madrid', 'Barcelona']
    all_results = {}

    for club in clubs:
        print(f"\n{'='*50}")
        print(f"Processing: {club}")
        print('='*50)

        match_ids = find_club_matches(ginf_df, club, events_df=events_df, limit_matches=80)
        print(f"  Matches found: {len(match_ids)}")

        if len(match_ids) == 0:
            print(f"  No matches found for {club}")
            continue

        routes, positions, edges, player_shots = extract_all_data(events_df, match_ids, club)

        if len(routes) == 0:
            print(f"  No routes found for {club}")
            continue

        total_r = sum(s['Right Foot'] for s in player_shots.values())
        total_l = sum(s['Left Foot'] for s in player_shots.values())
        total_h = sum(s['Head'] for s in player_shots.values())

        print(f"  Summary: Players={len(positions)}, Connections={len(edges)}, Shots=R:{total_r} L:{total_l} H:{total_h}")

        save_path = os.path.join(OUTPUT_PATH, f'{club.replace(" ", "_")}_attack_clean.png')
        visualize_team(club, routes, positions, edges, player_shots, save_path)

        all_results[club] = {
            'routes': routes,
            'positions': positions,
            'edges': edges,
            'player_shots': player_shots
        }

    if len(all_results) >= 2:
        print("\n" + "="*50)
        print("Generating comparison...")
        compare_path = os.path.join(OUTPUT_PATH, 'teams_attack_comparison_clean.png')
        generate_comparison(all_results, compare_path)

    print("\n" + "="*60)
    print("Done!")
    print("="*60)


if __name__ == '__main__':
    main()
