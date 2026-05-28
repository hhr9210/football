"""
进攻路线可视化 - GAT风格 增强版
特点：清晰路线 + 明确射门区域 + 白底热力图
"""

import os
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Circle, Arc, FancyArrow
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from scipy.ndimage import gaussian_filter
import warnings
warnings.filterwarnings('ignore')

# ============ 配置 ============
DATA_PATH = r'd:\desktop\soccer\new - 副本\dataset'
OUTPUT_PATH = r'd:\desktop\soccer\new - 副本\outputs_attack_routes'

# 球场尺寸
PITCH_LENGTH = 105
PITCH_WIDTH = 68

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


# ============ 路线提取 ============
def location_to_coords(location):
    """将location ID转换为球场坐标"""
    location_mapping = {
        # 后场
        1: (15, 34),   # Own half
        2: (10, 34),   # Defensive third
        4: (12, 12),   # Left flank
        5: (12, 56),   # Right flank

        # 中场
        6: (42, 34),   # Central third
        7: (40, 22),   # Left central
        8: (40, 46),   # Right central
        15: (52, 34),  # Outside box
        16: (48, 52),  # Midfield right
        17: (48, 16),  # Midfield left

        # 前场/进攻
        3: (68, 34),   # Attacking third
        9: (88, 34),   # Goal area
        10: (80, 18),  # Wide left
        11: (80, 50),  # Wide right
        12: (90, 34),  # Central box
        13: (75, 26),  # Outer box left
        14: (75, 42),  # Penalty area
        18: (100, 34), # Goal
    }

    if pd.isna(location):
        return (50, 34)
    loc_int = int(location)
    return location_mapping.get(loc_int, (50, 34))


def extract_heat_data(events_df, match_ids, club_name):
    """提取热力图数据 - 进攻半场"""
    club_events = events_df[
        (events_df['id_odsp'].isin(match_ids)) &
        (events_df['event_team'].str.lower().str.contains(club_name.lower()))
    ]

    heat_data = []
    for _, event in club_events.iterrows():
        location = event.get('location')
        if pd.isna(location):
            continue

        loc_int = int(location)
        x, y = location_to_coords(loc_int)

        # 进攻半场 x >= 50
        if x >= 50:
            heat_data.append((x, y))

    return heat_data


def extract_routes_with_positions(events_df, match_ids, club_name):
    """提取完整进攻路线和球员位置"""
    club_events = events_df[
        (events_df['id_odsp'].isin(match_ids)) &
        (events_df['event_team'].str.lower().str.contains(club_name.lower()))
    ].copy()

    club_events = club_events.sort_values(['id_odsp', 'time'])

    routes = []
    current_route = []
    player_positions = defaultdict(list)  # 记录球员活动位置
    player_stats = defaultdict(lambda: {'shots': 0, 'goals': 0, 'passes': 0, 'assists': 0, 'positions': []})

    for _, event in club_events.iterrows():
        event_type = event.get('event_type')
        location = event.get('location')
        player = event.get('player')
        player2 = event.get('player2')
        event_team = event.get('event_team')
        bodypart = event.get('bodypart')

        # 射门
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
                    'location': location,
                    'shooter': current_route[-1]['player'],
                    'start_player': current_route[0]['player']
                })

                # 更新射手统计
                shooter = current_route[-1]['player']
                player_stats[shooter]['shots'] += 1
                player_stats[shooter]['positions'].append(location)

            current_route = []

        # 传球
        elif event_type == 3 and pd.notna(player):
            current_route.append({
                'player': player,
                'location': location
            })
            player_stats[player]['passes'] += 1

        # 助攻
        if pd.notna(player2) and event_type == 3:
            player_stats[player2]['assists'] += 1

        # 对方球队，中断路线
        if event_team != club_name:
            current_route = []

        if len(current_route) > 15:
            current_route = current_route[-10:]

    return routes, player_stats


def calculate_player_positions(routes, player_stats):
    """计算球员在球场上的位置（基于传球和射门位置）"""
    player_pos = defaultdict(list)

    for route in routes:
        for event in route['sequence']:
            player = event['player']
            loc = event['location']
            if pd.notna(loc):
                x, y = location_to_coords(loc)
                player_pos[player].append((x, y))

    # 计算每个球员的平均位置
    final_positions = {}
    for player, positions in player_pos.items():
        if positions:
            avg_x = np.mean([p[0] for p in positions])
            avg_y = np.mean([p[1] for p in positions])
            final_positions[player] = (avg_x, avg_y)

    return final_positions


def select_distinct_routes(routes, max_routes=5):
    """选择位置分散的不同路线"""
    if not routes:
        return []

    # 按传球次数排序
    sorted_routes = sorted(routes, key=lambda x: len(x['sequence']), reverse=True)

    selected = []
    used_regions = set()

    for route in sorted_routes:
        if len(selected) >= max_routes:
            break

        if len(route['sequence']) < 3:
            continue

        # 获取路线终点区域
        end_loc = route['sequence'][-1].get('location')
        if pd.isna(end_loc):
            continue

        end_x, end_y = location_to_coords(end_loc)

        # 检查是否与已有路线太近
        region_key = f"{int(end_x // 15)}_{int(end_y // 10)}"
        if region_key not in used_regions:
            selected.append(route)
            used_regions.add(region_key)

    return selected


# ============ 可视化 ============
def draw_pitch_white(ax):
    """绘制白底球场"""
    ax.set_facecolor('white')

    # 球场边界
    ax.plot([0, 105], [0, 0], color='#333333', linewidth=2)
    ax.plot([0, 105], [68, 68], color='#333333', linewidth=2)
    ax.plot([0, 0], [0, 68], color='#333333', linewidth=2)
    ax.plot([105, 105], [0, 68], color='#333333', linewidth=2)

    # 中线
    ax.plot([52.5, 52.5], [0, 68], color='#333333', linewidth=1.5)

    # 中圈
    center_circle = Circle((52.5, 34), 9.15, fill=False, edgecolor='#333333', linewidth=1.5)
    ax.add_patch(center_circle)

    # 左侧禁区
    left_penalty = patches.Rectangle((0, 13.84), 16.5, 40.32,
                                     fill=False, edgecolor='#333333', linewidth=1.5)
    ax.add_patch(left_penalty)

    # 左侧小禁区
    left_goal_area = patches.Rectangle((0, 24.84), 5.5, 18.32,
                                       fill=False, edgecolor='#333333', linewidth=1.5)
    ax.add_patch(left_goal_area)

    # 左侧禁区弧
    left_arc = Arc((11, 34), 18.3, 18.3, angle=0, theta1=310, theta2=50,
                   color='#333333', linewidth=1.5)
    ax.add_patch(left_arc)

    # 左侧球门
    ax.plot([0, 0], [30.34, 37.66], color='#333333', linewidth=4)

    # 右侧禁区
    right_penalty = patches.Rectangle((88.5, 13.84), 16.5, 40.32,
                                      fill=False, edgecolor='#333333', linewidth=1.5)
    ax.add_patch(right_penalty)

    # 右侧小禁区
    right_goal_area = patches.Rectangle((99.5, 24.84), 5.5, 18.32,
                                        fill=False, edgecolor='#333333', linewidth=1.5)
    ax.add_patch(right_goal_area)

    # 右侧禁区弧
    right_arc = Arc((94, 34), 18.3, 18.3, angle=0, theta1=130, theta2=230,
                    color='#333333', linewidth=1.5)
    ax.add_patch(right_arc)

    # 右侧球门
    ax.plot([105, 105], [30.34, 37.66], color='#333333', linewidth=4)

    ax.set_xlim(-3, 108)
    ax.set_ylim(-3, 71)
    ax.set_aspect('equal')
    ax.axis('off')

    return ax


def draw_shot_zone_highlight(ax):
    """绘制射门区域高亮"""
    # 禁区区域
    penalty_rect = patches.Rectangle((88.5, 13.84), 16.5, 40.32,
                                     fill=True, facecolor='#E74C3C', alpha=0.1,
                                     edgecolor='#E74C3C', linewidth=2, linestyle='--')
    ax.add_patch(penalty_rect)

    # 球门区域
    goal_area = patches.Rectangle((99.5, 24.84), 5.5, 18.32,
                                   fill=True, facecolor='#E74C3C', alpha=0.15,
                                   edgecolor='#E74C3C', linewidth=2)
    ax.add_patch(goal_area)

    # 标注
    ax.text(96.75, 68, 'SHOT ZONE', fontsize=10, color='#E74C3C',
           ha='center', fontweight='bold', alpha=0.8)


def draw_heatmap(ax, heat_data):
    """绘制热力图 - 进攻半场"""
    if not heat_data:
        return

    x_coords = [p[0] for p in heat_data]
    y_coords = [p[1] for p in heat_data]

    # 只在进攻半场 (x >= 50) 绘制
    heatmap, xedges, yedges = np.histogram2d(
        x_coords, y_coords,
        bins=25,
        range=[[50, 105], [0, 68]]
    )

    heatmap = gaussian_filter(heatmap.T, sigma=2)
    heatmap = heatmap / (heatmap.max() + 1e-6)  # 归一化

    extent = [50, 105, 0, 68]
    im = ax.imshow(heatmap, extent=extent, origin='lower',
                   cmap='YlOrRd', alpha=0.5, aspect='auto', zorder=1)

    return im


def draw_clear_route(ax, route, player_positions, route_id=1, total_routes=5):
    """绘制清晰的单条进攻路线"""

    sequence = route['sequence']
    shot_type = route['shot_type']
    shot_color = SHOT_COLORS.get(shot_type, '#333333')

    if len(sequence) < 2:
        return None

    # 为每条路线分配不同的路径偏移，避免重叠
    angle_offset = (route_id - 1) / max(total_routes - 1, 1) * 0.4 - 0.2

    coords = []
    for event in sequence:
        loc = event.get('location')
        if pd.notna(loc):
            x, y = location_to_coords(loc)
            # 添加轻微的垂直偏移来区分路线
            y_offset = np.sin(route_id * 0.5) * 3
            coords.append((x, y + y_offset))
        else:
            coords.append(coords[-1] if coords else (50, 34))

    # 绘制路线
    for i in range(len(coords) - 1):
        x1, y1 = coords[i]
        x2, y2 = coords[i + 1]

        # 箭头样式
        ax.annotate('',
                   xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(
                       arrowstyle='-|>',
                       color=shot_color,
                       lw=2.5,
                       mutation_scale=12,
                       connectionstyle='arc3,rad=0'
                   ),
                   zorder=3)

    # 绘制球员节点
    for i, (x, y) in enumerate(coords):
        player = sequence[i]['player']
        is_start = (i == 0)
        is_end = (i == len(coords) - 1)

        if is_start:
            # 起始球员 - 绿色大圆
            circle = Circle((x, y), radius=3,
                           facecolor='#27AE60', edgecolor='white',
                           linewidth=2, zorder=5)
            ax.add_patch(circle)
            ax.text(x, y, f'S{route_id}', fontsize=7, color='white',
                   ha='center', va='center', fontweight='bold', zorder=6)

            # 起始球员名字
            name = player.split()[-1][:10] if player else 'Unknown'
            ax.text(x, y - 5, name, fontsize=8, color='#333333',
                   ha='center', va='top', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

        elif is_end:
            # 终点球员 - 射门颜色
            circle = Circle((x, y), radius=3.5,
                           facecolor=shot_color, edgecolor='white',
                           linewidth=2, zorder=5)
            ax.add_patch(circle)
            ax.text(x, y, 'E', fontsize=7, color='white',
                   ha='center', va='center', fontweight='bold', zorder=6)

            # 终点球员名字
            name = player.split()[-1][:10] if player else 'Unknown'
            ax.text(x, y - 5, name, fontsize=8, color='#333333',
                   ha='center', va='top', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor=shot_color, alpha=0.2))

        else:
            # 中间球员 - 蓝色
            circle = Circle((x, y), radius=2,
                           facecolor='#3498DB', edgecolor='white',
                           linewidth=1.5, zorder=4)
            ax.add_patch(circle)

    # 在路线上添加传球序号
    for i in range(1, len(coords)):
        x = (coords[i-1][0] + coords[i][0]) / 2
        y = (coords[i-1][1] + coords[i][1]) / 2
        ax.text(x, y, f'{i}', fontsize=7, color='white',
               ha='center', va='center', fontweight='bold',
               bbox=dict(boxstyle='circle,pad=0.2', facecolor=shot_color, alpha=0.9),
               zorder=6)

    # 标注射门类型
    end_x, end_y = coords[-1]
    ax.annotate('', xy=(end_x + 3, end_y), xytext=(end_x, end_y),
               arrowprops=dict(arrowstyle='->', color=shot_color, lw=2),
               zorder=3)

    ax.text(end_x + 5, end_y, shot_type, fontsize=9, color=shot_color,
           fontweight='bold', va='center',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=shot_color, linewidth=1.5))

    return {
        'start': sequence[0]['player'].split()[-1][:15] if sequence[0]['player'] else 'Unknown',
        'end': sequence[-1]['player'].split()[-1][:15] if sequence[-1]['player'] else 'Unknown',
        'shot_type': shot_type,
        'passes': len(sequence),
        'route_num': route_id
    }


def visualize_gat_style(team_name, routes, heat_data, player_stats, save_path):
    """生成GAT风格可视化"""

    fig = plt.figure(figsize=(20, 12), facecolor='white')

    # 左侧：球场可视化
    ax_pitch = fig.add_axes([0.05, 0.1, 0.65, 0.85])

    # 1. 绘制白底球场
    draw_pitch_white(ax_pitch)

    # 2. 绘制射门区域高亮
    draw_shot_zone_highlight(ax_pitch)

    # 3. 绘制热力图
    draw_heatmap(ax_pitch, heat_data)

    # 4. 选择并绘制清晰的路线
    selected_routes = select_distinct_routes(routes, max_routes=5)
    route_details = []

    for idx, route in enumerate(selected_routes):
        detail = draw_clear_route(ax_pitch, route, {}, route_id=idx+1, total_routes=len(selected_routes))
        if detail:
            route_details.append(detail)

    # 5. 标题
    shot_counts = Counter(r['shot_type'] for r in routes)
    total_shots = len(routes)

    ax_pitch.set_title(f'{team_name} - GAT Attack Route Analysis\n'
                       f'Total Shots: {total_shots} | '
                       f'Right Foot: {shot_counts.get("Right Foot", 0)} | '
                       f'Left Foot: {shot_counts.get("Left Foot", 0)} | '
                       f'Head: {shot_counts.get("Head", 0)}',
                       fontsize=14, fontweight='bold', color='#333333', pad=15)

    # 6. 进攻方向
    ax_pitch.annotate('', xy=(102, 65), xytext=(90, 65),
                      arrowprops=dict(arrowstyle='->', color='#333333', lw=2))
    ax_pitch.text(96, 68, 'Attack Direction', fontsize=10, color='#333333',
                 ha='center', fontweight='bold')

    # 右侧：路线详情与统计表格
    ax_routes = fig.add_axes([0.72, 0.55, 0.26, 0.4])
    ax_routes.axis('off')

    # 路线详情标题
    ax_routes.text(0.5, 1.0, 'Route Details', fontsize=12, fontweight='bold',
                  color='#333333', ha='center', transform=ax_routes.transAxes)

    # 路线表格
    route_text = '┌─────────────────────────────────┐\n'
    route_text += '│ #  │ From      │ To        │ Pass │ Shot Type  │\n'
    route_text += '├────┼───────────┼───────────┼──────┼────────────┤\n'

    for i, detail in enumerate(route_details):
        route_text += f"│ {i+1:<2} │ {detail['start'][:9]:<9} │ {detail['end'][:9]:<9} │ {detail['passes']:<4} │ {detail['shot_type']:<10} │\n"

    route_text += '└─────────────────────────────────┘'

    ax_routes.text(0.5, 0.85, route_text, fontsize=9, color='#333333',
                  ha='center', va='top', fontfamily='monospace',
                  transform=ax_routes.transAxes)

    # 图例
    ax_legend = fig.add_axes([0.72, 0.45, 0.26, 0.1])
    ax_legend.axis('off')

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#27AE60',
               markersize=12, label='Start (S)', markeredgecolor='white'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#3498DB',
               markersize=10, label='Pass Player', markeredgecolor='white'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=SHOT_COLORS['Right Foot'],
               markersize=12, label='End (E) - Right Foot', markeredgecolor='white'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=SHOT_COLORS['Left Foot'],
               markersize=12, label='End (E) - Left Foot', markeredgecolor='white'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=SHOT_COLORS['Head'],
               markersize=12, label='End (E) - Head', markeredgecolor='white'),
    ]

    ax_legend.legend(handles=legend_elements, loc='center', fontsize=8,
                    framealpha=0.9, edgecolor='#333333', ncol=2)

    # 球员统计
    ax_stats = fig.add_axes([0.72, 0.05, 0.26, 0.35])
    ax_stats.axis('off')

    ax_stats.text(0.5, 1.0, 'Player Statistics', fontsize=12, fontweight='bold',
                 color='#333333', ha='center', transform=ax_stats.transAxes)

    # 获取前10名球员
    top_players = sorted(player_stats.items(), key=lambda x: x[1]['shots'], reverse=True)[:10]

    stats_text = '┌──────────────────────────────────────┐\n'
    stats_text += '│ Player       │ Goals │ Shots │ Passes │\n'
    stats_text += '├──────────────┼───────┼───────┼────────┤\n'

    for player, stats in top_players:
        name = player.split()[-1][:12] if player else 'Unknown'
        goals = stats.get('goals', 0)
        shots = stats.get('shots', 0)
        passes = stats.get('passes', 0)
        stats_text += f"│ {name:<12} │ {goals:<5} │ {shots:<5} │ {passes:<6} │\n"

    stats_text += '└──────────────────────────────────────┘'

    ax_stats.text(0.5, 0.88, stats_text, fontsize=9, color='#333333',
                 ha='center', va='top', fontfamily='monospace',
                 transform=ax_stats.transAxes)

    # 热力图色标
    ax_cbar = fig.add_axes([0.05, 0.02, 0.3, 0.02])
    ax_cbar.axis('off')

    # 添加色标
    cmap = plt.cm.YlOrRd
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar_ax = fig.add_axes([0.05, 0.02, 0.3, 0.025])
    cbar = plt.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Activity Density (Attack Half)', fontsize=9)
    cbar.outline.set_edgecolor('#333333')

    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()

    print(f'  Saved: {save_path}')
    return route_details


def generate_comparison(all_results, save_path):
    """生成三队对比图"""

    fig = plt.figure(figsize=(22, 8), facecolor='white')

    for idx, (team_name, result) in enumerate(all_results.items()):
        ax = fig.add_subplot(1, 3, idx + 1)

        # 绘制球场
        draw_pitch_white(ax)
        draw_shot_zone_highlight(ax)
        draw_heatmap(ax, result['heat_data'])

        # 选择一条代表性路线
        routes = result['routes']
        if routes:
            selected = select_distinct_routes(routes, max_routes=1)
            if selected:
                draw_clear_route(ax, selected[0], {}, route_id=1, total_routes=1)

        # 标题
        shot_counts = Counter(r['shot_type'] for r in routes)
        total = len(routes)

        ax.set_title(f'{team_name}\n'
                    f'Total: {total} | R: {shot_counts.get("Right Foot", 0)} | '
                    f'L: {shot_counts.get("Left Foot", 0)} | H: {shot_counts.get("Head", 0)}',
                    fontsize=11, fontweight='bold', color='#333333', pad=10)

        ax.annotate('', xy=(102, 65), xytext=(92, 65),
                   arrowprops=dict(arrowstyle='->', color='#333333', lw=1.5))
        ax.text(97, 68, 'ATK', fontsize=9, color='#333333', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f'  Saved comparison: {save_path}')


# ============ 主程序 ============
def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("=" * 60)
    print("GAT Attack Route Visualization - Enhanced")
    print("Features: Clear Routes + Shot Zone + White Background")
    print("=" * 60)

    events_df, ginf_df = load_data()

    clubs = ['Chelsea', 'Real Madrid', 'Barcelona']
    all_results = {}

    for club in clubs:
        print(f"\n{'='*50}")
        print(f"Processing: {club}")
        print('='*50)

        MAX_MATCHES = 80
        match_ids = find_club_matches(ginf_df, club, events_df=events_df, limit_matches=MAX_MATCHES)
        print(f"  Matches: {len(match_ids)}")

        if len(match_ids) == 0:
            continue

        # 提取热力图数据
        print("  Extracting heatmap data...")
        heat_data = extract_heat_data(events_df, match_ids, club)
        print(f"  Heatmap points: {len(heat_data)}")

        # 提取路线和球员统计
        print("  Extracting routes...")
        routes, player_stats = extract_routes_with_positions(events_df, match_ids, club)
        print(f"  Routes: {len(routes)}")
        print(f"  Players with stats: {len(player_stats)}")

        if len(routes) == 0:
            continue

        # 统计
        shot_counts = Counter(r['shot_type'] for r in routes)
        print(f"  Shot types:")
        for shot_type, count in shot_counts.most_common():
            print(f"    {shot_type}: {count}")

        # 生成可视化
        save_path = os.path.join(OUTPUT_PATH, f'{club.replace(" ", "_")}_gat_routes_v2.png')
        visualize_gat_style(club, routes, heat_data, player_stats, save_path)

        all_results[club] = {
            'routes': routes,
            'heat_data': heat_data,
            'player_stats': player_stats
        }

    # 对比图
    if len(all_results) >= 2:
        print("\n" + "="*50)
        print("Generating comparison...")
        compare_path = os.path.join(OUTPUT_PATH, 'gat_routes_comparison_v2.png')
        generate_comparison(all_results, compare_path)

    print("\n" + "="*60)
    print("Done!")
    print("="*60)


if __name__ == '__main__':
    main()
