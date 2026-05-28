"""
巴塞罗那最佳进攻路线分析 - GAT风格
球员节点按实际位置显示，箭头显示进攻范式
白色背景风格
"""

import os
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Circle, Arc, FancyBboxPatch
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
    """将location ID转换为球场坐标 (0-105, 0-68)

    location 1-18 对应球场上的不同区域
    数值越大表示越靠近对方球门
    """
    # 修正映射：从本方半场到对方球门的顺序
    location_mapping = {
        # 本方半场
        1: (10, 34),   # 门将
        2: (20, 34),   # 后卫
        3: (25, 20),   # 左后卫
        4: (25, 48),   # 右后卫
        5: (35, 34),   # 防守中场
        6: (35, 20),   # 左中场
        7: (35, 48),   # 右中场
        # 中场
        8: (45, 34),   # 中场
        9: (45, 20),   # 左中场
        10: (45, 48),  # 右中场
        11: (50, 34),  # 进攻中场
        # 对方半场
        12: (55, 20),  # 左翼
        13: (55, 48),  # 右翼
        14: (60, 34),  # 禁区外
        15: (65, 25),  # 左肋部
        16: (65, 43),  # 右肋部
        17: (75, 34),  # 点球点
        18: (88, 34),  # 禁区内中央（球门区）
    }

    if pd.isna(location):
        return (50, 34)
    try:
        loc_id = int(float(location))
        return location_mapping.get(loc_id, (50, 34))
    except:
        return (50, 34)


# ============ 提取进攻路线数据 ============
def extract_barca_data(events_df, match_ids, club_name='Barcelona'):
    """提取巴塞罗那数据"""

    club_events = events_df[
        (events_df['id_odsp'].isin(match_ids)) &
        (events_df['event_team'].str.lower().str.contains(club_name.lower()))
    ].copy()

    club_events = club_events.sort_values(['id_odsp', 'time'])

    # 提取进攻路线
    routes = []
    current_route = []

    for _, event in club_events.iterrows():
        event_type = event.get('event_type')
        location = event.get('location')
        player = event.get('player')
        event_team = event.get('event_team')
        bodypart = event.get('bodypart')
        is_goal = event.get('is_goal', 0)

        if event_type == 1:  # 射门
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
                    'location': location,
                    'is_goal': is_goal if pd.notna(is_goal) else 0
                })
            current_route = []

        elif event_type == 3 and pd.notna(player):
            current_route.append({'player': player, 'location': location})

        elif event_team != club_name:
            current_route = []

        if len(current_route) > 15:
            current_route = current_route[-10:]

    return routes, club_events


def build_attention_graph(routes, club_events):
    """构建GAT风格的注意力图"""

    # 1. 从所有俱乐部事件中收集球员位置
    player_positions = defaultdict(list)

    for _, event in club_events.iterrows():
        player = event.get('player')
        location = event.get('location')
        event_type = event.get('event_type')

        # 从传球(3)和射门(1)事件中收集位置
        if pd.notna(player) and pd.notna(location) and event_type in [1, 3]:
            try:
                x, y = location_to_coords(location)
                player_positions[player].append((x, y))
            except:
                pass

    # 计算平均位置（保持球场实际比例）
    positions = {}
    player_list = list(player_positions.keys())

    for idx, player in enumerate(player_list):
        pos_list = player_positions[player]
        if pos_list:
            # 直接使用平均位置，不做偏移
            avg_x = np.mean([p[0] for p in pos_list])
            avg_y = np.mean([p[1] for p in pos_list])
            positions[player] = (avg_x, avg_y)

    # 2. 构建边（传球关系）
    edges = defaultdict(lambda: {'count': 0, 'goals': 0, 'shot_types': Counter(), 'positions': []})

    for route in routes:
        seq = route['sequence']
        shot_type = route['shot_type']
        is_goal = route.get('is_goal', 0)

        for i in range(len(seq) - 1):
            p1, p2 = seq[i]['player'], seq[i+1]['player']
            loc2 = seq[i+1]['location']

            if pd.notna(p1) and pd.notna(p2) and p1 != p2:
                edges[(p1, p2)]['count'] += 1
                edges[(p1, p2)]['shot_types'][shot_type] += 1
                if is_goal:
                    edges[(p1, p2)]['goals'] += 1
                if pd.notna(loc2):
                    x, y = location_to_coords(loc2)
                    edges[(p1, p2)]['positions'].append((x, y))

    # 3. 计算GAT注意力分数
    edge_attention = {}
    for (p1, p2), data in edges.items():
        base_score = data['count']
        goal_bonus = data['goals'] * 10
        if data['positions']:
            avg_dist = np.mean([np.sqrt((p[0]-50)**2 + (p[1]-34)**2) for p in data['positions']])
            distance_bonus = max(0, 40 - avg_dist) / 10
        else:
            distance_bonus = 0

        attention = base_score * (1 + goal_bonus/50) * (1 + distance_bonus * 0.3)

        edge_attention[(p1, p2)] = {
            'score': attention,
            'count': data['count'],
            'goals': data['goals'],
            'shot_types': dict(data['shot_types'])
        }

    # 4. 球员射门统计
    player_shots = defaultdict(lambda: {'Right Foot': 0, 'Left Foot': 0, 'Head': 0, 'goals': 0})
    for route in routes:
        if route['sequence']:
            shooter = route['sequence'][-1]['player']
            player_shots[shooter][route['shot_type']] += 1
            player_shots[shooter]['goals'] += route.get('is_goal', 0)

    return positions, edge_attention, player_shots


def find_best_patterns(routes, edge_attention, positions, n_players=5, top_n=1):
    """找出进球频率最高的进攻范式（每球员唯一）"""

    # 1. 首先筛选出所有进球的路线
    goal_routes = [r for r in routes if r.get('is_goal', 0) == 1]
    print(f"  Goal routes: {len(goal_routes)}")

    all_patterns = []

    for route in goal_routes:
        seq = route['sequence']
        if len(seq) < n_players:
            continue

        # 检查seq中不同球员的数量
        unique_players = []
        seen = set()
        for event in seq:
            p = event['player']
            if pd.notna(p) and p not in seen:
                seen.add(p)
                unique_players.append(event)

        if len(unique_players) < n_players:
            continue

        pattern_seq = unique_players[:n_players]
        shot_type = route['shot_type']
        is_goal = 1

        # 验证这条传球路径在edge_attention中是否存在
        valid_pattern = True
        for i in range(len(pattern_seq) - 1):
            p1 = pattern_seq[i]['player']
            p2 = pattern_seq[i+1]['player']
            if (p1, p2) not in edge_attention:
                valid_pattern = False
                break

        if not valid_pattern:
            continue

        # 计算路线得分（基于传球频率）
        score = 0
        for i in range(len(pattern_seq) - 1):
            p1 = pattern_seq[i]['player']
            p2 = pattern_seq[i+1]['player']
            score += edge_attention[(p1, p2)]['count']

        all_patterns.append({
            'sequence': pattern_seq,
            'score': score,
            'shot_type': shot_type,
            'is_goal': is_goal,
            'end_location': pattern_seq[-1]['location']
        })

    # 去重（基于球员组合）
    seen_patterns = set()
    unique_patterns = []
    for p in all_patterns:
        players = tuple(sorted([e['player'] for e in p['sequence'] if pd.notna(e['player'])]))
        if players not in seen_patterns and len(players) >= 4:
            seen_patterns.add(players)
            unique_patterns.append(p)

    # 按分数（传球频率）排序
    unique_patterns.sort(key=lambda x: x['score'], reverse=True)
    return unique_patterns[:top_n]


# ============ 可视化 ============
def draw_pitch_white(ax):
    """绘制白底球场"""
    ax.set_facecolor('white')

    ax.plot([0, 105], [0, 0], color='#333333', lw=2)
    ax.plot([0, 105], [68, 68], color='#333333', lw=2)
    ax.plot([0, 0], [0, 68], color='#333333', lw=2)
    ax.plot([105, 105], [0, 68], color='#333333', lw=2)

    ax.plot([52.5, 52.5], [0, 68], color='#cccccc', lw=1.5, linestyle='--')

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


def visualize_single_pattern(team_name, routes, positions, edge_attention,
                          player_shots, best_pattern, save_path):
    """可视化单条最佳进攻范式"""

    fig = plt.figure(figsize=(18, 12), facecolor='white')

    # 主图
    ax = fig.add_axes([0.08, 0.12, 0.65, 0.83])
    draw_pitch_white(ax)

    pattern = best_pattern
    seq = pattern['sequence']
    shot_type = pattern['shot_type']
    is_goal = pattern['is_goal']
    score = pattern['score']
    color = '#E74C3C'

    # 获取路线中每个球员的实际位置坐标
    pattern_positions = []
    for event in seq:
        player = event['player']
        loc = event['location']
        if pd.notna(loc):
            x, y = location_to_coords(loc)
        else:
            x, y = positions.get(player, (50, 34)) if player in positions else (50, 34)
        pattern_positions.append({'player': player, 'x': x, 'y': y})

    # 绘制路线箭头
    for i in range(len(pattern_positions) - 1):
        x1, y1 = pattern_positions[i]['x'], pattern_positions[i]['y']
        x2, y2 = pattern_positions[i+1]['x'], pattern_positions[i+1]['y']

        ax.annotate('',
                   xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(
                       arrowstyle='-|>',
                       color=color,
                       lw=2.5,
                       mutation_scale=15,
                       connectionstyle='arc3,rad=0'
                   ),
                   zorder=10)

        # 传球顺序
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        ax.text(mid_x, mid_y + 1.5, str(i+1), fontsize=8, color='white',
               ha='center', va='center', fontweight='bold',
               bbox=dict(boxstyle='circle,pad=0.15', facecolor=color, edgecolor='white', lw=1.5),
               zorder=15)

    # 绘制节点
    for i, p in enumerate(pattern_positions):
        player = p['player']
        x, y = p['x'], p['y']
        is_start = (i == 0)
        is_end = (i == len(pattern_positions) - 1)

        if is_start:
            circle = Circle((x, y), radius=3,
                          facecolor='#27AE60', edgecolor='white', lw=2, zorder=20)
            ax.add_patch(circle)
            ax.text(x, y, 'S', fontsize=8, color='white',
                   ha='center', va='center', fontweight='bold', zorder=21)
        elif is_end:
            shot_color = SHOT_COLORS.get(shot_type, '#E74C3C')
            circle = Circle((x, y), radius=4,
                          facecolor=shot_color, edgecolor='white', lw=2, zorder=20)
            ax.add_patch(circle)
            if is_goal:
                ax.text(x, y, 'GOAL!', fontsize=8, color='white',
                       ha='center', va='center', fontweight='bold', zorder=21)
            else:
                ax.text(x, y, 'E', fontsize=8, color='white',
                       ha='center', va='center', fontweight='bold', zorder=21)
        else:
            circle = Circle((x, y), radius=2.5,
                          facecolor=color, edgecolor='white', lw=1.5, zorder=15)
            ax.add_patch(circle)

        # 球员名字
        try:
            name = str(player).split()[-1][:12]
        except:
            name = 'Player'

        y_offset = -5 if is_end else -4
        ax.text(x, y + y_offset, name, fontsize=8, color='#333333',
               ha='center', va='top', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.95, edgecolor=color, lw=1.5),
               zorder=22)

    # 射门类型标签
    ex, ey = pattern_positions[-1]['x'], pattern_positions[-1]['y']
    shot_color = SHOT_COLORS.get(shot_type, '#E74C3C')
    ax.text(ex + 8, ey, shot_type, fontsize=9, color='white',
           fontweight='bold', va='center',
           bbox=dict(boxstyle='round,pad=0.3', facecolor=shot_color, edgecolor='white', lw=1.5),
           zorder=22)

    # 标题
    players_str = ' -> '.join([str(p['player']).split()[-1] for p in pattern_positions])
    ax.set_title(f'{team_name} - Best Attack Pattern (GAT)\n{players_str}',
                fontsize=16, fontweight='bold', color='#333333', pad=15)

    # 进攻方向
    ax.annotate('', xy=(102, 65), xytext=(85, 65),
               arrowprops=dict(arrowstyle='->', color='#333333', lw=2))
    ax.text(93, 68, 'Attack', fontsize=12, color='#333333',
           ha='center', fontweight='bold')

    # 右侧信息面板
    ax_info = fig.add_axes([0.76, 0.35, 0.22, 0.50])
    ax_info.set_facecolor('#f8f9fa')
    ax_info.axis('off')

    ax_info.text(0.5, 0.98, 'Pattern Info', fontsize=14, fontweight='bold',
                color='#333333', ha='center', transform=ax_info.transAxes)

    info_text = (
        f'\n'
        f'Best Pattern (Score: {score:.0f})\n'
        f'----------------------------\n'
        f'\n'
        f'Players: {len(seq)}\n'
        f'\n'
        f'Shot Type: {shot_type}\n'
        f'\n'
        f'Goal: {"Yes" if is_goal else "No"}\n'
        f'\n'
        f'----------------------------\n'
        f'\n'
        f'Pass Sequence:\n'
    )

    for i, p in enumerate(pattern_positions):
        try:
            name = str(p['player']).split()[-1]
        except:
            name = 'Player'
        if i == 0:
            info_text += f'  {i+1}. {name} [S]\n'
        elif i == len(pattern_positions) - 1:
            info_text += f'  {i+1}. {name} [E]\n'
        else:
            info_text += f'  {i+1}. {name}\n'

    ax_info.text(0.5, 0.85, info_text, fontsize=11, color='#333333',
                ha='center', va='top', transform=ax_info.transAxes)

    # 统计面板
    ax_stats = fig.add_axes([0.76, 0.10, 0.22, 0.22])
    ax_stats.set_facecolor('#f8f9fa')
    ax_stats.axis('off')

    ax_stats.text(0.5, 0.95, 'Statistics', fontsize=12, fontweight='bold',
                 color='#333333', ha='center', transform=ax_stats.transAxes)

    total_shots = sum(sum(s.values()) - s.get('goals', 0) for s in player_shots.values())
    total_goals = sum(s.get('goals', 0) for s in player_shots.values())

    stats_text = (
        f'Total Shots: {total_shots}\n'
        f'Total Goals: {total_goals}\n'
        f'Patterns Found: {len(routes)}'
    )

    ax_stats.text(0.5, 0.70, stats_text, fontsize=11, color='#333333',
                 ha='center', va='top', transform=ax_stats.transAxes)

    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()

    print(f'  Saved: {save_path}')
    return best_pattern


# ============ 主程序 ============
def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("=" * 60)
    print("Barcelona Best Attack Patterns - GAT Analysis")
    print("Player nodes at positions + Attack pattern arrows")
    print("=" * 60)

    events_df, ginf_df = load_data()

    club = 'Barcelona'
    print(f"\nProcessing: {club}")

    match_ids = find_club_matches(ginf_df, club, events_df=events_df, limit_matches=100)
    print(f"  Matches: {len(match_ids)}")

    if len(match_ids) == 0:
        print("  No matches found!")
        return

    routes, club_events = extract_barca_data(events_df, match_ids, club)
    positions, edge_attention, player_shots = build_attention_graph(routes, club_events)

    print(f"  Total routes: {len(routes)}")
    print(f"  Player nodes: {len(positions)}")
    print(f"  Pass connections: {len(edge_attention)}")

    best_pattern = find_best_patterns(routes, edge_attention, positions, n_players=5, top_n=1)
    print(f"  Best pattern found: {len(best_pattern)}")

    if best_pattern:
        print("\n  Best Attack Pattern:")
        p = best_pattern[0]
        players = [str(e['player']).split()[-1] for e in p['sequence']]
        print(f"    {' -> '.join(players)}")
        print(f"    Shot: {p['shot_type']}, Goal: {p['is_goal']}, Score: {p['score']:.0f}")

    save_path = os.path.join(OUTPUT_PATH, 'Barcelona_best_gat_pattern_single.png')
    visualize_single_pattern(club, routes, positions, edge_attention, player_shots, best_pattern[0] if best_pattern else None, save_path)

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == '__main__':
    main()
