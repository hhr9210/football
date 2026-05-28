"""
进攻路线可视化 - Barcelona_attack_clean 风格
白色背景 + 节点 + 连线 + 传球标注 + 射门统计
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
    return location_mapping.get(int(location), (50, 34))


# ============ 数据提取 ============
def extract_all_data(events_df, match_ids, club_name):
    """提取所有数据"""
    club_events = events_df[
        (events_df['id_odsp'].isin(match_ids)) &
        (events_df['event_team'].str.lower().str.contains(club_name.lower()))
    ].copy()

    club_events = club_events.sort_values(['id_odsp', 'time'])

    routes = []
    current_route = []

    for _, event in club_events.iterrows():
        event_type = event.get('event_type')
        location = event.get('location')
        player = event.get('player')
        event_team = event.get('event_team')
        bodypart = event.get('bodypart')

        if event_type == 1:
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

        elif event_type == 3 and pd.notna(player):
            current_route.append({'player': player, 'location': location})

        elif event_team != club_name:
            current_route = []

        if len(current_route) > 15:
            current_route = current_route[-10:]

    # 节点位置
    player_positions = defaultdict(list)
    for route in routes:
        for event in route['sequence']:
            player = event['player']
            loc = event['location']
            if pd.notna(loc):
                x, y = location_to_coords(loc)
                player_positions[player].append((x, y))

    positions = {}
    for player, pos_list in player_positions.items():
        if pos_list:
            avg_x = np.mean([p[0] for p in pos_list])
            avg_y = np.mean([p[1] for p in pos_list])
            positions[player] = (avg_x, avg_y)

    # 边 - 记录详细信息
    edges = defaultdict(lambda: {'count': 0, 'shot_types': {'Right Foot': 0, 'Left Foot': 0, 'Head': 0}})
    for route in routes:
        seq = route['sequence']
        shot_type = route['shot_type']
        for i in range(len(seq) - 1):
            p1, p2 = seq[i]['player'], seq[i+1]['player']
            if pd.notna(p1) and pd.notna(p2) and p1 != p2:
                edges[(p1, p2)]['count'] += 1
                edges[(p1, p2)]['shot_types'][shot_type] += 1

    # 球员射门统计
    player_shots = defaultdict(lambda: {'Right Foot': 0, 'Left Foot': 0, 'Head': 0})
    for route in routes:
        if route['sequence']:
            shooter = route['sequence'][-1]['player']
            player_shots[shooter][route['shot_type']] += 1

    return routes, positions, edges, player_shots


# ============ 可视化 ============
def draw_pitch_white(ax):
    """绘制白底球场"""
    ax.set_facecolor('white')

    ax.plot([0, 105], [0, 0], color='#333333', lw=2)
    ax.plot([0, 105], [68, 68], color='#333333', lw=2)
    ax.plot([0, 0], [0, 68], color='#333333', lw=2)
    ax.plot([105, 105], [0, 68], color='#333333', lw=2)

    ax.plot([52.5, 52.5], [0, 68], color='#333333', lw=1.5)

    center_circle = Circle((52.5, 34), 9.15, fill=False, edgecolor='#333333', lw=1.5)
    ax.add_patch(center_circle)

    ax.add_patch(patches.Rectangle((0, 13.84), 16.5, 40.32, fill=False, edgecolor='#333333', lw=1.5))
    ax.add_patch(patches.Rectangle((88.5, 13.84), 16.5, 40.32, fill=False, edgecolor='#333333', lw=1.5))

    ax.add_patch(patches.Rectangle((0, 24.84), 5.5, 18.32, fill=False, edgecolor='#333333', lw=1.5))
    ax.add_patch(patches.Rectangle((99.5, 24.84), 5.5, 18.32, fill=False, edgecolor='#333333', lw=1.5))

    ax.add_patch(Arc((11, 34), 18.3, 18.3, angle=0, theta1=310, theta2=50, color='#333333', lw=1.5))
    ax.add_patch(Arc((94, 34), 18.3, 18.3, angle=0, theta1=130, theta2=230, color='#333333', lw=1.5))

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
    """可视化球队 - Clean风格"""

    fig = plt.figure(figsize=(16, 12), facecolor='white')
    ax = fig.add_subplot(111)

    # 1. 绘制白底球场
    draw_pitch_white(ax)

    # 2. 计算总传球和射门数
    total_passes = sum(e['count'] for e in edges.values())
    total_shots = sum(sum(s.values()) for s in player_shots.values())

    # 3. 绘制边（传球连接）
    for (p1, p2), data in edges.items():
        if p1 in positions and p2 in positions:
            x1, y1 = positions[p1]
            x2, y2 = positions[p2]

            # 线宽根据传球次数
            weight = min(data['count'] / 20, 1) * 4 + 1
            alpha = min(0.4 + data['count'] / 50, 0.9)

            ax.plot([x1, x2], [y1, y2], '#3498DB', lw=weight, alpha=alpha, zorder=2)

            # 标注传球次数和射门类型
            mid_x = (x1 + x2) / 2
            mid_y = (y1 + y2) / 2 + 2

            # 射门类型统计
            r_count = data['shot_types']['Right Foot']
            l_count = data['shot_types']['Left Foot']
            h_count = data['shot_types']['Head']

            label = f"R:{r_count} L:{l_count} H:{h_count}"
            ax.text(mid_x, mid_y, label, fontsize=6, color='#333333',
                   ha='center', va='bottom',
                   bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.8, edgecolor='#cccccc'),
                   zorder=3)

    # 4. 绘制节点（球员）
    for player, (x, y) in positions.items():
        shots = player_shots.get(player, {'Right Foot': 0, 'Left Foot': 0, 'Head': 0})
        total_player_shots = sum(shots.values())

        if total_player_shots > 0:
            dominant = get_dominant_shot_type(shots)
            color = SHOT_COLORS[dominant]
            size = 500 + total_player_shots * 30
        else:
            color = '#3498DB'
            size = 300

        # 绘制节点
        circle = Circle((x, y), radius=np.sqrt(size)/40,
                       facecolor=color, edgecolor='white', lw=2.5, zorder=4)
        ax.add_patch(circle)

        # 球员名字
        name = player.split()[-1][:12] if player else ''
        ax.text(x, y - 3, name, fontsize=8, color='#333333',
               ha='center', va='top', fontweight='bold', zorder=5)

        # 射门统计（如果球员有射门）
        if total_player_shots > 0:
            r = shots['Right Foot']
            l = shots['Left Foot']
            h = shots['Head']

            shot_label = f"R:{r} L:{l} H:{h}"
            ax.text(x, y + 4, shot_label, fontsize=6, color='#333333',
                   ha='center', va='bottom', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.9, edgecolor=color),
                   zorder=5)

    # 5. 标题
    total_r = sum(s['Right Foot'] for s in player_shots.values())
    total_l = sum(s['Left Foot'] for s in player_shots.values())
    total_h = sum(s['Head'] for s in player_shots.values())

    ax.set_title(f'{team_name} - Attack Pattern (GAT Analysis)\n'
                f'Node size = Shots | Color = Main Shot Type | R/L/H = Shots Count',
                fontsize=14, fontweight='bold', color='#333333', pad=20)

    # 6. 进攻方向
    ax.annotate('', xy=(102, 65), xytext=(90, 65),
               arrowprops=dict(arrowstyle='->', color='#333333', lw=2))
    ax.text(96, 68, 'Attack Direction', fontsize=10, color='#333333',
           ha='center', fontweight='bold')

    # 7. 图例
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#E74C3C',
               markersize=15, label='Right Foot', markeredgecolor='white', markeredgewidth=2),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#F39C12',
               markersize=15, label='Left Foot', markeredgecolor='white', markeredgewidth=2),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#3498DB',
               markersize=15, label='Head', markeredgecolor='white', markeredgewidth=2),
        Line2D([0], [0], color='#3498DB', lw=3, label='Pass Connection'),
    ]

    # 添加传球统计图例
    legend_elements.append(Line2D([0], [0], color='none', label=''))
    legend_elements.append(Line2D([0], [0], color='none', label=f'Total Shots: {total_r + total_l + total_h}'))
    legend_elements.append(Line2D([0], [0], color='none', label=f'R:{total_r} L:{total_l} H:{total_h}'))

    ax.legend(handles=legend_elements, loc='upper left', fontsize=9,
             framealpha=0.95, edgecolor='#333333', fancybox=True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()

    print(f'  Saved: {save_path}')


def generate_comparison(all_results, save_path):
    """生成对比图"""
    fig, axes = plt.subplots(1, 3, figsize=(22, 9), facecolor='white')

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

                weight = min(data['count'] / 20, 1) * 3 + 1
                ax.plot([x1, x2], [y1, y2], '#3498DB', lw=weight, alpha=0.6, zorder=2)

        # 绘制节点
        for player, (x, y) in positions.items():
            shots = player_shots.get(player, {'Right Foot': 0, 'Left Foot': 0, 'Head': 0})
            total = sum(shots.values())

            if total > 0:
                dominant = get_dominant_shot_type(shots)
                color = SHOT_COLORS[dominant]
                size = 400 + total * 25
            else:
                color = '#3498DB'
                size = 250

            circle = Circle((x, y), radius=np.sqrt(size)/40,
                           facecolor=color, edgecolor='white', lw=2, zorder=4)
            ax.add_patch(circle)

            name = player.split()[-1][:8] if player else ''
            ax.text(x, y - 3, name, fontsize=7, color='#333333',
                   ha='center', va='top', fontweight='bold', zorder=5)

        total_r = sum(s['Right Foot'] for s in player_shots.values())
        total_l = sum(s['Left Foot'] for s in player_shots.values())
        total_h = sum(s['Head'] for s in player_shots.values())

        ax.set_title(f'{team_name}\n'
                    f'R:{total_r} L:{total_l} H:{total_h}',
                    fontsize=12, fontweight='bold', color='#333333', pad=10)

        ax.annotate('', xy=(102, 65), xytext=(92, 65),
                   arrowprops=dict(arrowstyle='->', color='#333333', lw=1.5))
        ax.text(97, 68, 'ATK', fontsize=9, color='#333333',
               ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f'  Saved comparison: {save_path}')


# ============ 主程序 ============
def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("=" * 60)
    print("Attack Pattern Visualization - Clean Style")
    print("White Background + Nodes + Connections + Shot Stats")
    print("=" * 60)

    events_df, ginf_df = load_data()

    clubs = ['Chelsea', 'Real Madrid', 'Barcelona']
    all_results = {}

    for club in clubs:
        print(f"\n{'='*50}")
        print(f"Processing: {club}")
        print('='*50)

        match_ids = find_club_matches(ginf_df, club, events_df=events_df, limit_matches=80)
        print(f"  Matches: {len(match_ids)}")

        if len(match_ids) == 0:
            continue

        routes, positions, edges, player_shots = extract_all_data(events_df, match_ids, club)

        print(f"  Routes: {len(routes)}")
        print(f"  Player nodes: {len(positions)}")
        print(f"  Pass connections: {len(edges)}")

        total_r = sum(s['Right Foot'] for s in player_shots.values())
        total_l = sum(s['Left Foot'] for s in player_shots.values())
        total_h = sum(s['Head'] for s in player_shots.values())
        print(f"  Shots: R:{total_r} L:{total_l} H:{total_h}")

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
