"""
致胜路线可视化 - 只显示最后几位球员
按照 dictionary.txt location 映射定位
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

# location 坐标映射（按照 dictionary.txt）
LOCATION_COORDS = {
    1: (25, 34),   # Attacking half
    2: (15, 34),   # Defensive half
    3: (85, 34),   # Centre of the box
    4: (75, 15),   # Left wing
    5: (75, 53),   # Right wing
    6: (60, 34),   # Difficult angle and long range
    7: (70, 20),   # Difficult angle on the left
    8: (70, 48),   # Difficult angle on the right
    9: (82, 28),   # Left side of the box
    10: (92, 28),  # Left side of the six yard box
    11: (82, 40),  # Right side of the box
    12: (92, 40),  # Right side of the six yard box
    13: (95, 34),  # Very close range
    14: (88, 34),  # Penalty spot
    15: (65, 34),  # Outside the box
    16: (55, 34),  # Long range
    17: (45, 34),  # More than 35 yards
    18: (40, 34),  # More than 40 yards
    19: (50, 34),  # Not recorded
}

# 射门颜色
SHOT_COLORS = {
    1: '#E74C3C',  # right foot
    2: '#F39C12',   # left foot
    3: '#3498DB'    # head
}

SHOT_NAMES = {
    1: 'Right Foot',
    2: 'Left Foot',
    3: 'Head'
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


def location_to_coords(location):
    """将 location 转换为球场坐标"""
    if pd.isna(location):
        return (50, 34)
    try:
        return LOCATION_COORDS.get(int(location), (50, 34))
    except:
        return (50, 34)


# ============ 数据提取 ============
def extract_goal_routes(events_df, match_ids, club_name, last_n_players=5):
    """提取致胜路线 - 只保留最后几位球员"""

    club_events = events_df[
        (events_df['id_odsp'].isin(match_ids)) &
        (events_df['event_team'].str.lower().str.contains(club_name.lower()))
    ].copy()

    club_events = club_events.sort_values(['id_odsp', 'time'])

    # 筛选进球事件
    goal_events = club_events[
        (club_events['event_type'] == 1) &
        (club_events['is_goal'] == 1)
    ]

    print(f"    Total goal events: {len(goal_events)}")

    goal_routes = []
    all_positions = []  # 用于热力图

    for _, goal_event in goal_events.iterrows():
        match_id = goal_event['id_odsp']
        goal_time = goal_event['time']

        # 找到这个进球之前的事件
        match_events = club_events[club_events['id_odsp'] == match_id]
        before_goal = match_events[match_events['time'] < goal_time]

        # 从后往前找传球序列
        current_route = []
        for _, event in before_goal.iloc[::-1].iterrows():
            event_type = event.get('event_type')
            player = event.get('player')
            location = event.get('location')
            event_team = event.get('event_team')

            # 如果是对方球队，中断
            if event_team != club_name:
                break

            # 如果是传球
            if event_type == 3 and pd.notna(player):
                current_route.append({
                    'player': player,
                    'location': location
                })
                if pd.notna(location):
                    x, y = location_to_coords(location)
                    all_positions.append((x, y))

            # 找到足够多的球员就停止
            if len(current_route) >= last_n_players:
                break

        if current_route:
            # 添加射门球员
            current_route.append({
                'player': goal_event.get('player'),
                'location': goal_event.get('location')
            })

            # 记录射门类型
            bodypart = goal_event.get('bodypart')
            shot_type = 1  # default right foot
            if pd.notna(bodypart):
                shot_type = int(bodypart)

            goal_routes.append({
                'sequence': current_route[-last_n_players-1:] if len(current_route) > last_n_players else current_route,
                'shot_type': shot_type,
                'location': goal_event.get('location'),
                'shooter': goal_event.get('player')
            })

            # 添加射门位置
            if pd.notna(goal_event.get('location')):
                x, y = location_to_coords(goal_event.get('location'))
                all_positions.append((x, y))

    print(f"    Goal routes extracted: {len(goal_routes)}")

    return goal_routes, all_positions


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


def draw_goal_routes(ax, goal_routes, max_routes=15):
    """绘制致胜路线"""

    if not goal_routes:
        return {}

    # 选择最具代表性的路线
    selected_routes = []
    for route in goal_routes:
        if len(selected_routes) >= max_routes:
            break
        if len(route['sequence']) >= 2:
            selected_routes.append(route)

    # 统计球员位置
    player_positions = defaultdict(list)

    for route in selected_routes:
        seq = route['sequence']
        shot_type = route['shot_type']
        color = SHOT_COLORS.get(shot_type, '#E74C3C')

        coords = []
        for event in seq:
            loc = event.get('location')
            player = event.get('player')
            if pd.notna(loc) and pd.notna(player):
                x, y = location_to_coords(loc)
                coords.append((x, y, player))

        # 绘制路线
        for i in range(len(coords) - 1):
            x1, y1, p1 = coords[i]
            x2, y2, p2 = coords[i+1]

            # 箭头
            ax.annotate('',
                       xy=(x2, y2), xytext=(x1, y1),
                       arrowprops=dict(
                           arrowstyle='-|>',
                           color=color,
                           lw=2.5,
                           mutation_scale=15,
                           connectionstyle='arc3,rad=0'
                       ),
                       zorder=3)

        # 绘制节点
        for i, (x, y, player) in enumerate(coords):
            is_start = (i == 0)
            is_end = (i == len(coords) - 1)

            if is_start:
                # 起始 - 绿色
                circle = Circle((x, y), radius=4,
                               facecolor='#27AE60', edgecolor='white', lw=2.5, zorder=5)
                ax.add_patch(circle)
                ax.text(x, y, 'S', fontsize=8, color='white',
                       ha='center', va='center', fontweight='bold', zorder=6)

                name = player.split()[-1][:12] if player else ''
                ax.text(x, y - 6, name, fontsize=9, color='#333333',
                       ha='center', va='top', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9),
                       zorder=6)

            elif is_end:
                # 终点 - 射门颜色
                circle = Circle((x, y), radius=4.5,
                               facecolor=color, edgecolor='white', lw=2.5, zorder=5)
                ax.add_patch(circle)
                ax.text(x, y, 'E', fontsize=8, color='white',
                       ha='center', va='center', fontweight='bold', zorder=6)

                name = player.split()[-1][:12] if player else ''
                ax.text(x, y - 6, name, fontsize=9, color='#333333',
                       ha='center', va='top', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor=color, alpha=0.3),
                       zorder=6)

                # 射门类型标注
                shot_name = SHOT_NAMES.get(shot_type, 'Unknown')
                ax.text(x + 8, y, shot_name, fontsize=10, color=color,
                       fontweight='bold', va='center',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=color, lw=2),
                       zorder=6)

            else:
                # 中间 - 蓝色
                circle = Circle((x, y), radius=2.5,
                               facecolor='#3498DB', edgecolor='white', lw=2, zorder=4)
                ax.add_patch(circle)

            # 传球序号
            if i > 0:
                mid_x = (coords[i-1][0] + x) / 2
                mid_y = (coords[i-1][1] + y) / 2
                ax.text(mid_x, mid_y, str(i), fontsize=7, color='white',
                       ha='center', va='center', fontweight='bold',
                       bbox=dict(boxstyle='circle,pad=0.2', facecolor='#333333', alpha=0.9),
                       zorder=6)

    # 统计信息
    shot_counts = Counter(r['shot_type'] for r in goal_routes)
    return shot_counts


def visualize_team(team_name, goal_routes, save_path):
    """可视化球队"""

    fig = plt.figure(figsize=(16, 12), facecolor='white')
    ax = fig.add_subplot(111)

    # 绘制球场
    draw_pitch_white(ax)

    # 绘制致胜路线
    shot_counts = draw_goal_routes(ax, goal_routes, max_routes=15)

    # 标题
    total_goals = len(goal_routes)
    ax.set_title(f'{team_name} - Goal Scoring Routes\n'
                f'Total Goals: {total_goals}',
                fontsize=16, fontweight='bold', color='#333333', pad=20)

    # 进攻方向
    ax.annotate('', xy=(102, 65), xytext=(90, 65),
               arrowprops=dict(arrowstyle='->', color='#333333', lw=2))
    ax.text(96, 68, 'Attack Direction', fontsize=11, color='#333333',
           ha='center', fontweight='bold')

    # 图例
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#27AE60',
               markersize=18, label='Start Player (S)', markeredgecolor='white', markeredgewidth=2),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#3498DB',
               markersize=14, label='Pass Player', markeredgecolor='white', markeredgewidth=2),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#E74C3C',
               markersize=18, label='Shooter - Right Foot (E)', markeredgecolor='white', markeredgewidth=2),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#F39C12',
               markersize=18, label='Shooter - Left Foot (E)', markeredgecolor='white', markeredgewidth=2),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#3498DB',
               markersize=18, label='Shooter - Head (E)', markeredgecolor='white', markeredgewidth=2),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10,
             framealpha=0.95, edgecolor='#333333', fancybox=True)

    # 统计信息
    r_count = shot_counts.get(1, 0)
    l_count = shot_counts.get(2, 0)
    h_count = shot_counts.get(3, 0)

    stats_text = (f"Goals: {total_goals}\n"
                 f"Right Foot: {r_count}\n"
                 f"Left Foot: {l_count}\n"
                 f"Head: {h_count}")

    ax.text(0.98, 0.02, stats_text, transform=ax.transAxes,
           fontsize=11, color='#333333', ha='right', va='bottom',
           bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#333333', lw=2))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()

    print(f'  Saved: {save_path}')


def generate_comparison(all_results, save_path):
    """生成对比图"""
    fig, axes = plt.subplots(1, 3, figsize=(22, 8), facecolor='white')

    for idx, (team_name, result) in enumerate(all_results.items()):
        ax = axes[idx]

        draw_pitch_white(ax)
        draw_goal_routes(ax, result['goal_routes'], max_routes=8)

        total = len(result['goal_routes'])
        shot_counts = Counter(r['shot_type'] for r in result['goal_routes'])
        r = shot_counts.get(1, 0)
        l = shot_counts.get(2, 0)
        h = shot_counts.get(3, 0)

        ax.set_title(f'{team_name}\nGoals: {total} | R:{r} L:{l} H:{h}',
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
    print("Goal Scoring Routes Visualization")
    print("Last N Players + Location from dictionary.txt")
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

        # 提取致胜路线，最后5位球员
        goal_routes, positions = extract_goal_routes(events_df, match_ids, club, last_n_players=5)

        if len(goal_routes) == 0:
            print(f"  No goal routes found for {club}")
            continue

        save_path = os.path.join(OUTPUT_PATH, f'{club.replace(" ", "_")}_goal_routes.png')
        visualize_team(club, goal_routes, save_path)

        all_results[club] = {
            'goal_routes': goal_routes,
            'positions': positions
        }

    if len(all_results) >= 2:
        print("\n" + "="*50)
        print("Generating comparison...")
        compare_path = os.path.join(OUTPUT_PATH, 'goal_routes_comparison.png')
        generate_comparison(all_results, compare_path)

    print("\n" + "="*60)
    print("Done!")
    print("="*60)


if __name__ == '__main__':
    main()
