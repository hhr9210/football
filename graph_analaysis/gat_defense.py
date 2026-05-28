"""
GAT Defense Formation Analysis
============================
防守阵型可视化：球场为底，球员为节点
展示防守事件（抢断、拦截、犯规等）的分布
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings('ignore')

# ============ 配置 ============
DATA_PATH = r'd:\desktop\soccer\new - 副本\dataset'
OUTPUT_PATH = r'd:\desktop\soccer\new - 副本\outputs_defense'

# Location 1-18 根据 dictionary.txt 映射到球场坐标
LOCATION_TO_COORDS = {
    1: (70, 32),   # Attacking half
    2: (20, 32),   # Defensive half
    3: (88, 32),   # Centre of the box
    4: (60, 8),    # Left wing
    5: (60, 56),   # Right wing
    6: (50, 10),   # Difficult angle
    7: (85, 12),   # Difficult angle on the left
    8: (85, 52),   # Difficult angle on the right
    9: (87, 22),   # Left side of the box
    10: (94, 42),  # Left side of the six yard box
    11: (87, 42),  # Right side of the box
    12: (94, 22),  # Right side of the six yard box
    13: (90, 32),  # Very close range
    14: (83, 32),  # Penalty spot
    15: (75, 32),  # Outside the box
    16: (65, 32),  # Long range
    17: (55, 32),  # More than 35 yards
    18: (45, 32),  # More than 40 yards
}


# ============ 数据加载 ============
def load_data():
    events_df = pd.read_csv(os.path.join(DATA_PATH, 'events.csv'))
    ginf_df = pd.read_csv(os.path.join(DATA_PATH, 'ginf.csv'))
    return events_df, ginf_df


def find_club_matches(ginf_df, club_name, events_df=None, limit_matches=None):
    """查找俱乐部比赛"""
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


# ============ 防守数据提取 ============
def extract_defense_data(events_df, match_ids, club_name):
    """
    提取防守数据
    防守事件类型：
    - event_type = 3: Foul (犯规)
    - event_type = 9: Offside (越位)
    - event_type = 10: Hand ball (手球)
    - event_type = 11: Penalty conceded (点球)
    """
    club_events = events_df[
        (events_df['id_odsp'].isin(match_ids)) &
        (events_df['event_team'] == club_name)
    ].copy()
    club_events = club_events.sort_values(['id_odsp', 'time', 'sort_order'])

    # 统计每个球员的防守事件
    player_stats = defaultdict(lambda: {
        'fouls': 0,         # 犯规
        'offsides': 0,      # 越位
        'handballs': 0,     # 手球
        'penalties': 0,     # 点球
        'total': 0,         # 总计
        'locations': [],
        'coords': [],
    })

    for _, event in club_events.iterrows():
        event_type = event.get('event_type')
        player = event.get('player')
        location = event.get('location')

        if pd.isna(player):
            continue

        player = str(player).strip()

        defense_type = None
        if event_type == 3:  # Foul
            defense_type = 'fouls'
        elif event_type == 9:  # Offside
            defense_type = 'offsides'
        elif event_type == 10:  # Hand ball
            defense_type = 'handballs'
        elif event_type == 11:  # Penalty
            defense_type = 'penalties'

        if defense_type:
            player_stats[player][defense_type] += 1
            player_stats[player]['total'] += 1

            if pd.notna(location):
                loc = int(location)
                player_stats[player]['locations'].append(loc)
                if loc in LOCATION_TO_COORDS:
                    player_stats[player]['coords'].append(LOCATION_TO_COORDS[loc])

    return player_stats


# ============ 位置计算 ============
def calculate_positions(top_players):
    """计算球员在球场上的位置"""
    positions = {}

    zones = []
    for row in range(5):
        for col in range(5):
            x = 10 + col * 18
            y = 6 + row * 13
            zones.append((x, y))

    sorted_players = sorted(top_players, key=lambda x: x[1], reverse=True)
    used_zones = set()

    for player, total, stats in sorted_players:
        coords = stats['coords']
        if not coords:
            for zone in zones:
                if zone not in used_zones:
                    positions[player] = zone
                    used_zones.add(zone)
                    break
        else:
            avg_x = np.mean([c[0] for c in coords])
            avg_y = np.mean([c[1] for c in coords])
            best_zone = min(zones, key=lambda z: (z[0] - avg_x)**2 + (z[1] - avg_y)**2)

            if best_zone in used_zones:
                remaining = [z for z in zones if z not in used_zones]
                if remaining:
                    best_zone = min(remaining, key=lambda z: (z[0] - avg_x)**2 + (z[1] - avg_y)**2)

            positions[player] = best_zone
            used_zones.add(best_zone)

    return positions


# ============ 可视化 ============
def draw_pitch(ax, color='#1a3a1a'):
    """绘制球场"""
    ax.set_facecolor(color)
    ax.plot([0, 100], [0, 0], 'w-', lw=2.5)
    ax.plot([0, 100], [64, 64], 'w-', lw=2.5)
    ax.plot([0, 0], [0, 64], 'w-', lw=2.5)
    ax.plot([100, 100], [0, 64], 'w-', lw=2.5)
    ax.plot([50, 50], [0, 64], 'w-', lw=1.5, alpha=0.5)
    ax.add_patch(mpatches.Circle((50, 32), 9.15, fill=False, edgecolor='white', lw=1.5, alpha=0.5))
    ax.add_patch(mpatches.Rectangle((0, 20), 16.5, 24, fill=False, edgecolor='white', lw=1.5))
    ax.add_patch(mpatches.Rectangle((83.5, 20), 16.5, 24, fill=False, edgecolor='white', lw=1.5))
    ax.add_patch(mpatches.Rectangle((0, 27), 5.5, 10, fill=False, edgecolor='white', lw=1))
    ax.add_patch(mpatches.Rectangle((94.5, 27), 5.5, 10, fill=False, edgecolor='white', lw=1))
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 67)
    ax.set_aspect('equal')
    ax.axis('off')


def visualize_defense(team_name, player_stats, save_path):
    """单队防守阵型可视化"""
    fig = plt.figure(figsize=(20, 14), facecolor='#0a0a15')
    ax = fig.add_subplot(111)

    draw_pitch(ax, '#0f1923')

    # 选择防守事件最多的球员
    player_scores = []
    for player, stats in player_stats.items():
        total = stats['total']
        if total > 0:
            player_scores.append((player, total, stats))

    player_scores.sort(key=lambda x: x[1], reverse=True)
    top_players = player_scores[:5]

    if not top_players:
        print(f"  No defense data for {team_name}")
        plt.close()
        return

    positions = calculate_positions(top_players)

    # 绘制球员节点
    for player, total, stats in top_players:
        px, py = positions.get(player, (50, 32))
        node_size = 200 + total * 50

        # 颜色基于主要防守类型
        fouls = stats['fouls']
        offsides = stats['offsides']

        if fouls > offsides:
            color = '#e74c3c'  # 红色 = 犯规多
        else:
            color = '#f39c12'  # 橙色 = 越位多

        ax.scatter([px], [py], s=node_size, c=color, edgecolors='white',
                  linewidths=2.5, zorder=5)

        # 球员名字
        parts = player.split()
        if len(parts) >= 2:
            short_name = parts[0][0] + '. ' + parts[-1][:10]
        else:
            short_name = player[:12]

        ax.text(px, py + 8, short_name, fontsize=13, color='white',
               ha='center', va='bottom', fontweight='bold')

        # 防守统计
        foul = stats['fouls']
        off = stats['offsides']
        stat_text = f"Foul:{foul} Off:{off}"
        ax.text(px, py - 8, stat_text, fontsize=9, color='#00ff88',
               ha='center', va='top', family='monospace')

    # 图例
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#e74c3c',
               markersize=18, label='Foul-heavy', markeredgecolor='white'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#f39c12',
               markersize=18, label='Offside-heavy', markeredgecolor='white'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=13,
             facecolor='#1a1a2e', edgecolor='white', labelcolor='white', framealpha=0.95)

    ax.set_title(f"{team_name} - Defense Formation\n"
                f"Node Size = Defense Events | Foul/Offside Count",
                fontsize=18, fontweight='bold', color='gold', pad=25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()
    print(f'  Saved: {save_path}')


def visualize_comparison(all_results, save_path):
    """三队对比"""
    n_teams = len(all_results)

    fig = plt.figure(figsize=(28, 10), facecolor='#0a0a15')

    for idx, (team_name, player_stats) in enumerate(all_results):
        ax = fig.add_subplot(1, n_teams, idx + 1)
        ax.set_facecolor('#0f1923')

        draw_pitch(ax, '#0f1923')

        player_scores = []
        for player, stats in player_stats.items():
            total = stats['total']
            if total > 0:
                player_scores.append((player, total, stats))

        player_scores.sort(key=lambda x: x[1], reverse=True)
        top_players = player_scores[:5]

        if not top_players:
            ax.set_title(f"{team_name}\nNo Data", fontsize=18, fontweight='bold', color='gold')
            continue

        positions = calculate_positions(top_players)

        for player, total, stats in top_players:
            px, py = positions.get(player, (50, 32))
            node_size = 150 + total * 40

            fouls = stats['fouls']
            offsides = stats['offsides']
            color = '#e74c3c' if fouls > offsides else '#f39c12'

            ax.scatter([px], [py], s=node_size, c=color, edgecolors='white',
                      linewidths=2, zorder=5)

            parts = player.split()
            short_name = parts[-1][:10] if len(parts) >= 2 else player[:10]
            ax.text(px, py + 6, short_name, fontsize=11, color='white',
                   ha='center', va='bottom', fontweight='bold')

            ax.text(px, py - 6, f"F{stats['fouls']} O{stats['offsides']}", fontsize=8,
                   color='#00ff88', ha='center', va='top', family='monospace')

        ax.set_title(f"{team_name}", fontsize=20, fontweight='bold', color='gold', pad=15)

    fig.suptitle("Team Defense Comparison\n"
                "Red = Foul-heavy | Orange = Offside-heavy",
                fontsize=22, fontweight='bold', color='gold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()
    print(f'  Saved: {save_path}')


# ============ 主程序 ============
def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("=" * 60)
    print("GAT Defense Formation Analysis")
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

        print("  Extracting defense data...")
        player_stats = extract_defense_data(events_df, match_ids, club)

        total_events = sum(s['total'] for s in player_stats.values())
        print(f"  Total defense events: {total_events}")

        # 统计各类型
        fouls = sum(s['fouls'] for s in player_stats.values())
        offsides = sum(s['offsides'] for s in player_stats.values())
        print(f"  Fouls: {fouls}, Offsides: {offsides}")

        save_path = os.path.join(OUTPUT_PATH, f'{club.replace(" ", "_")}_defense.png')
        visualize_defense(club, player_stats, save_path)

        all_results.append((club, player_stats))

    if len(all_results) > 1:
        print("\n" + "="*50)
        print("Generating comparison...")
        compare_path = os.path.join(OUTPUT_PATH, 'teams_defense_comparison.png')
        visualize_comparison(all_results, compare_path)

    print("\n" + "="*60)
    print("Done!")
    print("="*60)


if __name__ == '__main__':
    main()
