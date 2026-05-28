"""
进攻路线可视化 - GAT风格（简洁版）
节点 + 连线 + 路线 + 射门方式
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
    'Left Foot': '#3498DB',
    'Head': '#F39C12'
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

    # 路线数据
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

    # 平均位置
    positions = {}
    for player, pos_list in player_positions.items():
        if pos_list:
            avg_x = np.mean([p[0] for p in pos_list])
            avg_y = np.mean([p[1] for p in pos_list])
            positions[player] = (avg_x, avg_y)

    # 边
    edges = Counter()
    for route in routes:
        seq = route['sequence']
        for i in range(len(seq) - 1):
            p1, p2 = seq[i]['player'], seq[i+1]['player']
            if pd.notna(p1) and pd.notna(p2) and p1 != p2:
                edges[(p1, p2)] += 1

    return routes, positions, edges


# ============ 可视化 ============
def draw_pitch(ax):
    """绘制球场"""
    ax.set_facecolor('#1e5631')

    ax.plot([0, 105], [0, 0], 'w-', lw=2)
    ax.plot([0, 105], [68, 68], 'w-', lw=2)
    ax.plot([0, 0], [0, 68], 'w-', lw=2)
    ax.plot([105, 105], [0, 68], 'w-', lw=2)

    ax.plot([52.5, 52.5], [0, 68], 'w--', lw=1.5, alpha=0.4)

    center_circle = Circle((52.5, 34), 9.15, fill=False, edgecolor='white', lw=1.5)
    ax.add_patch(center_circle)

    ax.add_patch(patches.Rectangle((0, 13.84), 16.5, 40.32, fill=False, edgecolor='white', lw=1.5))
    ax.add_patch(patches.Rectangle((88.5, 13.84), 16.5, 40.32, fill=False, edgecolor='white', lw=1.5))

    ax.add_patch(patches.Rectangle((0, 24.84), 5.5, 18.32, fill=False, edgecolor='white', lw=1.5))
    ax.add_patch(patches.Rectangle((99.5, 24.84), 5.5, 18.32, fill=False, edgecolor='white', lw=1.5))

    ax.add_patch(Arc((11, 34), 18.3, 18.3, angle=0, theta1=310, theta2=50, color='white', lw=1.5))
    ax.add_patch(Arc((94, 34), 18.3, 18.3, angle=0, theta1=130, theta2=230, color='white', lw=1.5))

    ax.plot([0, 0], [30.34, 37.66], 'w-', lw=4)
    ax.plot([105, 105], [30.34, 37.66], 'w-', lw=4)

    ax.set_xlim(-3, 108)
    ax.set_ylim(-3, 71)
    ax.set_aspect('equal')
    ax.axis('off')

    return ax


def draw_network(ax, positions, edges, routes):
    """绘制网络：节点和边"""
    # 统计球员射门
    player_shots = defaultdict(lambda: {'count': 0, 'type': None})
    for route in routes:
        if route['sequence']:
            shooter = route['sequence'][-1]['player']
            player_shots[shooter]['count'] += 1
            player_shots[shooter]['type'] = route['shot_type']

    # 绘制边
    for (p1, p2), count in edges.items():
        if p1 in positions and p2 in positions:
            x1, y1 = positions[p1]
            x2, y2 = positions[p2]

            weight = min(count / 8, 1) * 3 + 1
            alpha = min(0.3 + count / 40, 0.7)

            ax.plot([x1, x2], [y1, y2], '#00ff88', lw=weight, alpha=alpha, zorder=2)

    # 绘制节点
    for player, (x, y) in positions.items():
        shots = player_shots[player]['count']
        shot_type = player_shots[player]['type']

        if shots > 0:
            size = 500 + shots * 100
            color = SHOT_COLORS.get(shot_type, '#E74C3C')
        else:
            size = 300
            color = '#3498DB'

        circle = Circle((x, y), radius=np.sqrt(size)/45,
                       facecolor=color, edgecolor='white', lw=2, alpha=0.9, zorder=3)
        ax.add_patch(circle)

        name = player.split()[-1][:8] if player else ''
        ax.text(x, y - 3, name, fontsize=6, ha='center', va='top',
               color='white', fontweight='bold', zorder=4)

        if shots > 0:
            ax.text(x, y + 2, f'{shots}', fontsize=6, ha='center', va='bottom',
                   color='gold', fontweight='bold', zorder=4)


def draw_routes(ax, routes, max_routes=3):
    """绘制清晰的进攻路线"""
    if not routes:
        return

    # 选择最长的路线
    sorted_routes = sorted(routes, key=lambda x: len(x['sequence']), reverse=True)

    selected = []
    for route in sorted_routes:
        if len(selected) >= max_routes:
            break
        if len(route['sequence']) >= 4:
            selected.append(route)

    colors = ['#FFD700', '#FF6B35', '#4ECDC4']

    for idx, route in enumerate(selected):
        sequence = route['sequence']
        shot_type = route['shot_type']
        color = colors[idx % len(colors)]

        coords = []
        for event in sequence:
            loc = event.get('location')
            if pd.notna(loc):
                x, y = location_to_coords(loc)
                coords.append((x, y))

        # 绘制路线
        for i in range(len(coords) - 1):
            x1, y1 = coords[i]
            x2, y2 = coords[i + 1]

            ax.annotate('',
                       xy=(x2, y2), xytext=(x1, y1),
                       arrowprops=dict(
                           arrowstyle='-|>',
                           color=color,
                           lw=2.5,
                           mutation_scale=12,
                           connectionstyle='arc3,rad=0'
                       ),
                       zorder=5)

        # 起点和终点标注
        if coords:
            # 起点
            sx, sy = coords[0]
            start_name = sequence[0]['player'].split()[-1][:10] if sequence[0]['player'] else ''
            ax.text(sx, sy - 6, f'{start_name}', fontsize=8, color='white',
                   ha='center', va='top', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='#27AE60', alpha=0.8),
                   zorder=6)

            # 终点
            ex, ey = coords[-1]
            end_name = sequence[-1]['player'].split()[-1][:10] if sequence[-1]['player'] else ''
            shot_color = SHOT_COLORS.get(shot_type, '#FFFFFF')
            ax.text(ex, ey - 6, f'{end_name}', fontsize=8, color='white',
                   ha='center', va='top', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor=shot_color, alpha=0.8),
                   zorder=6)

            # 射门类型
            ax.text(ex + 8, ey, shot_type, fontsize=9, color=shot_color,
                   fontweight='bold', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=shot_color, lw=1.5),
                   zorder=6)


def visualize_team(team_name, routes, positions, edges, save_path):
    """可视化球队"""

    fig = plt.figure(figsize=(16, 10), facecolor='#0a0a15')
    ax = fig.add_subplot(111)

    # 绘制球场
    draw_pitch(ax)

    # 绘制网络
    draw_network(ax, positions, edges, routes)

    # 绘制路线
    draw_routes(ax, routes, max_routes=3)

    # 标题
    shot_counts = Counter(r['shot_type'] for r in routes)
    total = len(routes)

    ax.set_title(f'{team_name} - GAT Attack Route\n'
                f'Total: {total} | Right: {shot_counts.get("Right Foot", 0)} | '
                f'Left: {shot_counts.get("Left Foot", 0)} | Head: {shot_counts.get("Head", 0)}',
                fontsize=14, fontweight='bold', color='gold', pad=15)

    # 进攻方向
    ax.annotate('', xy=(102, 65), xytext=(90, 65),
               arrowprops=dict(arrowstyle='->', color='gold', lw=2))
    ax.text(96, 68, 'Attack', fontsize=10, color='gold',
           ha='center', fontweight='bold')

    # 图例
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#3498DB',
               markersize=12, label='Passer', markeredgecolor='white'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#E74C3C',
               markersize=14, label='Right Foot Shooter', markeredgecolor='white'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#3498DB',
               markersize=14, label='Left Foot Shooter', markeredgecolor='white'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#F39C12',
               markersize=14, label='Head Shooter', markeredgecolor='white'),
        Line2D([0], [0], color='#00ff88', lw=3, label='Pass Connection'),
        Line2D([0], [0], color='#FFD700', lw=3, label='Attack Route'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=9,
             facecolor='#1a1a2e', edgecolor='gold', labelcolor='white')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()

    print(f'  Saved: {save_path}')


def generate_comparison(all_results, save_path):
    """生成对比图"""
    fig, axes = plt.subplots(1, 3, figsize=(22, 8), facecolor='#0a0a15')

    for idx, (team_name, result) in enumerate(all_results.items()):
        ax = axes[idx]

        draw_pitch(ax)
        draw_network(ax, result['positions'], result['edges'], result['routes'])
        draw_routes(ax, result['routes'], max_routes=1)

        shot_counts = Counter(r['shot_type'] for r in result['routes'])
        total = len(result['routes'])

        ax.set_title(f'{team_name}\n'
                    f'Total: {total} | R: {shot_counts.get("Right Foot", 0)} | '
                    f'L: {shot_counts.get("Left Foot", 0)} | H: {shot_counts.get("Head", 0)}',
                    fontsize=12, fontweight='bold', color='gold', pad=10)

        ax.annotate('', xy=(102, 65), xytext=(92, 65),
                   arrowprops=dict(arrowstyle='->', color='gold', lw=1.5))
        ax.text(97, 68, 'ATK', fontsize=9, color='gold',
               ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()

    print(f'  Saved comparison: {save_path}')


# ============ 主程序 ============
def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("=" * 60)
    print("GAT Attack Route Visualization - Clean Style")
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

        routes, positions, edges = extract_all_data(events_df, match_ids, club)

        print(f"  Routes: {len(routes)}")
        print(f"  Player nodes: {len(positions)}")
        print(f"  Pass connections: {len(edges)}")

        shot_counts = Counter(r['shot_type'] for r in routes)
        print(f"  Shot types: R:{shot_counts.get('Right Foot', 0)} L:{shot_counts.get('Left Foot', 0)} H:{shot_counts.get('Head', 0)}")

        save_path = os.path.join(OUTPUT_PATH, f'{club.replace(" ", "_")}_gat_routes.png')
        visualize_team(club, routes, positions, edges, save_path)

        all_results[club] = {
            'routes': routes,
            'positions': positions,
            'edges': edges
        }

    if len(all_results) >= 2:
        print("\n" + "="*50)
        print("Generating comparison...")
        compare_path = os.path.join(OUTPUT_PATH, 'gat_routes_comparison.png')
        generate_comparison(all_results, compare_path)

    print("\n" + "="*60)
    print("Done!")
    print("="*60)


if __name__ == '__main__':
    main()
