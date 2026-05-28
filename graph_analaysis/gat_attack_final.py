"""
进攻路线可视化 - GAT风格（节点+连线）
特点：球员节点 + 传球连线 + 清晰路线 + 射门区域 + 热力图
"""

import os
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Circle, Arc
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from scipy.ndimage import gaussian_filter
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
    """提取所有数据：路线、热力图、节点、边"""
    club_events = events_df[
        (events_df['id_odsp'].isin(match_ids)) &
        (events_df['event_team'].str.lower().str.contains(club_name.lower()))
    ].copy()

    club_events = club_events.sort_values(['id_odsp', 'time'])

    # 1. 热力图数据
    heat_data = []
    for _, event in club_events.iterrows():
        location = event.get('location')
        if pd.notna(location):
            x, y = location_to_coords(location)
            if x >= 50:  # 进攻半场
                heat_data.append((x, y))

    # 2. 路线数据
    routes = []
    current_route = []

    for _, event in club_events.iterrows():
        event_type = event.get('event_type')
        location = event.get('location')
        player = event.get('player')
        event_team = event.get('event_team')
        bodypart = event.get('bodypart')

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
                    'location': location
                })
            current_route = []

        elif event_type == 3 and pd.notna(player):
            current_route.append({'player': player, 'location': location})

        elif event_team != club_name:
            current_route = []

        if len(current_route) > 15:
            current_route = current_route[-10:]

    # 3. 节点数据（球员位置）
    player_positions = defaultdict(list)
    for route in routes:
        for event in route['sequence']:
            player = event['player']
            loc = event['location']
            if pd.notna(loc):
                x, y = location_to_coords(loc)
                player_positions[player].append((x, y))

    # 计算平均位置
    avg_positions = {}
    for player, positions in player_positions.items():
        if positions:
            avg_x = np.mean([p[0] for p in positions])
            avg_y = np.mean([p[1] for p in positions])
            # 分散位置避免重叠
            idx = list(player_positions.keys()).index(player)
            avg_x = np.clip(avg_x + (idx % 3 - 1) * 3, 50, 95)
            avg_y = np.clip(avg_y + (idx // 3 - 1) * 3, 10, 58)
            avg_positions[player] = (avg_x, avg_y)

    # 4. 边数据（传球连接）
    edges = Counter()
    for route in routes:
        seq = route['sequence']
        for i in range(len(seq) - 1):
            p1 = seq[i]['player']
            p2 = seq[i+1]['player']
            if pd.notna(p1) and pd.notna(p2) and p1 != p2:
                edges[(p1, p2)] += 1

    return heat_data, routes, avg_positions, edges


# ============ 可视化 ============
def draw_pitch(ax, pitch_color='#1e5631'):
    """绘制球场"""
    ax.set_facecolor(pitch_color)

    ax.plot([0, 105], [0, 0], 'w-', lw=2)
    ax.plot([0, 105], [68, 68], 'w-', lw=2)
    ax.plot([0, 0], [0, 68], 'w-', lw=2)
    ax.plot([105, 105], [0, 68], 'w-', lw=2)

    ax.plot([52.5, 52.5], [0, 68], 'w--', lw=1.5, alpha=0.5)

    center_circle = Circle((52.5, 34), 9.15, fill=False, edgecolor='white', lw=1.5)
    ax.add_patch(center_circle)

    # 禁区
    ax.add_patch(patches.Rectangle((0, 13.84), 16.5, 40.32, fill=False, edgecolor='white', lw=1.5))
    ax.add_patch(patches.Rectangle((88.5, 13.84), 16.5, 40.32, fill=False, edgecolor='white', lw=1.5))

    # 小禁区
    ax.add_patch(patches.Rectangle((0, 24.84), 5.5, 18.32, fill=False, edgecolor='white', lw=1.5))
    ax.add_patch(patches.Rectangle((99.5, 24.84), 5.5, 18.32, fill=False, edgecolor='white', lw=1.5))

    # 禁区弧
    ax.add_patch(Arc((11, 34), 18.3, 18.3, angle=0, theta1=310, theta2=50, color='white', lw=1.5))
    ax.add_patch(Arc((94, 34), 18.3, 18.3, angle=0, theta1=130, theta2=230, color='white', lw=1.5))

    # 球门
    ax.plot([0, 0], [30.34, 37.66], 'w-', lw=4)
    ax.plot([105, 105], [30.34, 37.66], 'w-', lw=4)

    ax.set_xlim(-3, 108)
    ax.set_ylim(-3, 71)
    ax.set_aspect('equal')
    ax.axis('off')

    return ax


def draw_shot_zone_box(ax):
    """绘制射门区域框"""
    # 禁区高亮
    rect = patches.Rectangle((88.5, 13.84), 16.5, 40.32,
                            fill=True, facecolor='#E74C3C', alpha=0.2,
                            edgecolor='#E74C3C', lw=2, linestyle='--')
    ax.add_patch(rect)

    # 标注
    ax.text(96.75, 66, 'SHOT ZONE', fontsize=11, color='#FFD700',
           ha='center', fontweight='bold')


def draw_heatmap(ax, heat_data):
    """绘制热力图"""
    if not heat_data:
        return

    x_coords = [p[0] for p in heat_data]
    y_coords = [p[1] for p in heat_data]

    heatmap, _, _ = np.histogram2d(x_coords, y_coords, bins=25, range=[[50, 105], [0, 68]])
    heatmap = gaussian_filter(heatmap.T, sigma=2)
    heatmap = heatmap / (heatmap.max() + 1e-6)

    extent = [50, 105, 0, 68]
    im = ax.imshow(heatmap, extent=extent, origin='lower', cmap='YlOrRd', alpha=0.5, aspect='auto', zorder=1)

    return im


def draw_nodes_and_edges(ax, positions, edges, player_stats):
    """绘制节点和边"""
    # 绘制边（传球连线）
    for (p1, p2), count in edges.items():
        if p1 in positions and p2 in positions:
            x1, y1 = positions[p1]
            x2, y2 = positions[p2]

            weight = min(count / 10, 1) * 4 + 1
            alpha = min(0.3 + count / 50, 0.7)

            ax.plot([x1, x2], [y1, y2], '#00ff88', lw=weight, alpha=alpha, zorder=2)

    # 绘制节点
    for player, (x, y) in positions.items():
        stats = player_stats.get(player, {})
        shots = stats.get('shots', 0)
        size = 400 + shots * 80

        # 根据射门类型决定颜色
        if shots > 0:
            node_color = '#E74C3C'
        else:
            node_color = '#3498DB'

        circle = Circle((x, y), radius=np.sqrt(size)/40,
                       facecolor=node_color, edgecolor='white', lw=2, alpha=0.9, zorder=3)
        ax.add_patch(circle)

        # 球员名字
        name = player.split()[-1][:8] if player else ''
        ax.text(x, y - 4, name, fontsize=6, ha='center', va='top',
               color='white', fontweight='bold', zorder=4)


def draw_clear_route(ax, route, positions, route_id=1, total=5):
    """绘制清晰的单条完整进攻路线 - 只显示最后5名球员"""

    sequence = route['sequence']
    shot_type = route['shot_type']
    shot_color = SHOT_COLORS.get(shot_type, '#FFFFFF')

    if len(sequence) < 2:
        return None

    # 只取最后5名球员
    last_n = 5
    sequence_last5 = sequence[-last_n:] if len(sequence) >= last_n else sequence

    # 获取路线坐标
    coords = []
    for event in sequence_last5:
        loc = event.get('location')
        if pd.notna(loc):
            x, y = location_to_coords(loc)
            coords.append((x, y))
        else:
            coords.append(coords[-1] if coords else (50, 34))

    # 偏移角度避免路线重叠
    offset_angle = (route_id - 1) / max(total - 1, 1) * 0.3 - 0.15

    # 绘制路线 - 粗箭头
    for i in range(len(coords) - 1):
        x1, y1 = coords[i]
        x2, y2 = coords[i + 1]

        ax.annotate('',
                   xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(
                       arrowstyle='-|>',
                       color='#FFD700',  # 金色路线
                       lw=3,
                       mutation_scale=15,
                       connectionstyle='arc3,rad=0'
                   ),
                   zorder=4)

    # 绘制路线上的球员节点
    for i, (x, y) in enumerate(coords):
        player = sequence_last5[i]['player']
        is_start = (i == 0)
        is_end = (i == len(coords) - 1)

        if is_start:
            # 起始 - 绿色大圈
            circle = Circle((x, y), radius=4,
                           facecolor='#27AE60', edgecolor='white', lw=3, zorder=5)
            ax.add_patch(circle)
            ax.text(x, y, 'S', fontsize=8, color='white',
                   ha='center', va='center', fontweight='bold', zorder=6)

            name = player.split()[-1][:12] if player else ''
            ax.text(x, y - 6, name, fontsize=9, color='#FFFFFF',
                   ha='center', va='top', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='#27AE60', alpha=0.8),
                   zorder=6)

            # 如果总球员数超过5，显示省略信息
            if len(sequence) > last_n:
                ax.text(x, y + 6, f'+{len(sequence) - last_n}...', fontsize=7, color='#888888',
                       ha='center', va='bottom', fontweight='bold', zorder=6)

        elif is_end:
            # 终点 - 射门颜色
            circle = Circle((x, y), radius=4.5,
                           facecolor=shot_color, edgecolor='white', lw=3, zorder=5)
            ax.add_patch(circle)
            ax.text(x, y, 'E', fontsize=8, color='white',
                   ha='center', va='center', fontweight='bold', zorder=6)

            name = player.split()[-1][:12] if player else ''
            ax.text(x, y - 6, name, fontsize=9, color='#FFFFFF',
                   ha='center', va='top', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor=shot_color, alpha=0.8),
                   zorder=6)

            # 射门类型标注
            ax.text(x + 7, y, shot_type, fontsize=10, color=shot_color,
                   fontweight='bold', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=shot_color, lw=2),
                   zorder=6)

        else:
            # 中间球员 - 蓝色
            circle = Circle((x, y), radius=2.5,
                           facecolor='#3498DB', edgecolor='white', lw=2, zorder=4)
            ax.add_patch(circle)

        # 传球序号
        if i > 0:
            mid_x = (coords[i-1][0] + x) / 2
            mid_y = (coords[i-1][1] + y) / 2
            # 显示从倒数第几个
            order_num = len(sequence) - last_n + i if len(sequence) > last_n else i
            ax.text(mid_x, mid_y, str(order_num), fontsize=7, color='#FFD700',
                   ha='center', va='center', fontweight='bold',
                   bbox=dict(boxstyle='circle,pad=0.15', facecolor='#1e5631', alpha=0.9),
                   zorder=6)

    return {
        'start': sequence_last5[0]['player'].split()[-1][:15] if sequence_last5[0]['player'] else 'Unknown',
        'end': sequence_last5[-1]['player'].split()[-1][:15] if sequence_last5[-1]['player'] else 'Unknown',
        'shot_type': shot_type,
        'passes': len(sequence),  # 总传球数
        'passes_shown': len(sequence_last5)  # 显示的传球数
    }


def select_distinct_routes(routes, max_routes=5):
    """选择位置分散的不同路线"""
    if not routes:
        return []

    sorted_routes = sorted(routes, key=lambda x: len(x['sequence']), reverse=True)
    selected = []
    used_regions = set()

    for route in sorted_routes:
        if len(selected) >= max_routes:
            break
        if len(route['sequence']) < 3:
            continue

        end_loc = route['sequence'][-1].get('location')
        if pd.isna(end_loc):
            continue

        end_x, end_y = location_to_coords(end_loc)
        region_key = f"{int(end_x // 15)}_{int(end_y // 10)}"

        if region_key not in used_regions:
            selected.append(route)
            used_regions.add(region_key)

    return selected


def calculate_player_stats(routes):
    """计算球员统计"""
    stats = defaultdict(lambda: {'shots': 0, 'goals': 0})

    for route in routes:
        seq = route['sequence']
        if seq:
            shooter = seq[-1]['player']
            stats[shooter]['shots'] += 1

    return stats


def visualize_team(team_name, heat_data, routes, positions, edges, save_path):
    """可视化球队 - GAT风格（节点+连线）"""

    fig = plt.figure(figsize=(20, 14), facecolor='#0a0a15')

    # 左侧主图
    ax_main = fig.add_axes([0.05, 0.1, 0.6, 0.85])

    # 1. 绘制球场
    draw_pitch(ax_main, pitch_color='#1e5631')

    # 2. 绘制射门区域
    draw_shot_zone_box(ax_main)

    # 3. 绘制热力图
    draw_heatmap(ax_main, heat_data)

    # 4. 计算球员统计
    player_stats = calculate_player_stats(routes)

    # 5. 绘制节点和边
    draw_nodes_and_edges(ax_main, positions, edges, player_stats)

    # 6. 选择并绘制清晰路线
    selected_routes = select_distinct_routes(routes, max_routes=5)
    route_details = []

    for idx, route in enumerate(selected_routes):
        detail = draw_clear_route(ax_main, route, positions, route_id=idx+1, total=len(selected_routes))
        if detail:
            route_details.append(detail)

    # 7. 标题
    shot_counts = Counter(r['shot_type'] for r in routes)
    total_shots = len(routes)

    ax_main.set_title(f'{team_name} - GAT Attack Route Analysis\n'
                      f'Total Shots: {total_shots} | '
                      f'Right Foot: {shot_counts.get("Right Foot", 0)} | '
                      f'Left Foot: {shot_counts.get("Left Foot", 0)} | '
                      f'Head: {shot_counts.get("Head", 0)}',
                      fontsize=14, fontweight='bold', color='gold', pad=15)

    # 进攻方向
    ax_main.annotate('', xy=(102, 65), xytext=(90, 65),
                    arrowprops=dict(arrowstyle='->', color='gold', lw=2))
    ax_main.text(96, 68, 'Attack Direction', fontsize=10, color='gold',
                ha='center', fontweight='bold')

    # 右侧信息面板
    ax_info = fig.add_axes([0.68, 0.55, 0.30, 0.40])
    ax_info.set_facecolor('#1a1a2e')
    ax_info.axis('off')

    # 路线详情
    ax_info.text(0.5, 0.95, 'Route Details (Last 5 Players)', fontsize=12, fontweight='bold',
                color='gold', ha='center', transform=ax_info.transAxes)

    route_table = '┌───────────────────────────────────────────┐\n'
    route_table += '│ #  │ From          │ To            │ Pass │ Type      │\n'
    route_table += '├────┼───────────────┼───────────────┼──────┼───────────┤\n'

    for i, detail in enumerate(route_details):
        passes_str = f"{detail['passes_shown']}/{detail['passes']}"
        route_table += f"│ {i+1:<2} │ {detail['start'][:13]:<13} │ {detail['end'][:13]:<13} │ {passes_str:<4} │ {detail['shot_type']:<9} │\n"

    route_table += '└───────────────────────────────────────────┘'
    ax_info.text(0.5, 0.82, route_table, fontsize=9, color='white',
                ha='center', va='top', fontfamily='monospace',
                transform=ax_info.transAxes)

    # 图例
    ax_legend = fig.add_axes([0.68, 0.35, 0.30, 0.18])
    ax_legend.set_facecolor('#1a1a2e')
    ax_legend.axis('off')

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#27AE60',
               markersize=15, label='Start Player (S)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#3498DB',
               markersize=12, label='Pass Player'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#E74C3C',
               markersize=15, label='Shooter (E)'),
        Line2D([0], [0], color='#00ff88', lw=3, label='Pass Connection'),
        Line2D([0], [0], color='#FFD700', lw=3, label='Attack Route'),
    ]

    ax_legend.legend(handles=legend_elements, loc='center', fontsize=9,
                    facecolor='#1a1a2e', edgecolor='gold', labelcolor='white',
                    framealpha=0.9)

    # 射门类型图例
    ax_shot = fig.add_axes([0.68, 0.25, 0.30, 0.08])
    ax_shot.set_facecolor('#1a1a2e')
    ax_shot.axis('off')

    shot_legend = 'Shot Types: '
    for shot_type, color in SHOT_COLORS.items():
        shot_legend += f'● {shot_type}  '

    ax_shot.text(0.5, 0.5, shot_legend, fontsize=10, color='white',
                ha='center', va='center', transform=ax_shot.transAxes,
                bbox=dict(boxstyle='round', facecolor='#2a2a4a', edgecolor='gold'))

    # 热力图标尺
    ax_cbar = fig.add_axes([0.05, 0.02, 0.25, 0.025])
    cmap = plt.cm.YlOrRd
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=ax_cbar, orientation='horizontal')
    cbar.set_label('Activity Density (Attack Half)', fontsize=9, color='white')
    cbar.ax.tick_params(colors='white')

    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()

    print(f'  Saved: {save_path}')
    return route_details


def generate_comparison(all_results, save_path):
    """生成三队对比图"""

    fig = plt.figure(figsize=(22, 8), facecolor='#0a0a15')

    for idx, (team_name, result) in enumerate(all_results.items()):
        ax = fig.add_subplot(1, 3, idx + 1)

        draw_pitch(ax, pitch_color='#1e5631')
        draw_shot_zone_box(ax)
        draw_heatmap(ax, result['heat_data'])

        player_stats = calculate_player_stats(result['routes'])
        draw_nodes_and_edges(ax, result['positions'], result['edges'], player_stats)

        # 选一条路线
        selected = select_distinct_routes(result['routes'], max_routes=1)
        if selected:
            draw_clear_route(ax, selected[0], result['positions'], route_id=1, total=1)

        shot_counts = Counter(r['shot_type'] for r in result['routes'])

        ax.set_title(f'{team_name}\n'
                    f'Total: {len(result["routes"])} | '
                    f'R: {shot_counts.get("Right Foot", 0)} | '
                    f'L: {shot_counts.get("Left Foot", 0)} | '
                    f'H: {shot_counts.get("Head", 0)}',
                    fontsize=12, fontweight='bold', color='gold', pad=10)

        ax.annotate('', xy=(102, 65), xytext=(92, 65),
                   arrowprops=dict(arrowstyle='->', color='gold', lw=1.5))
        ax.text(97, 68, 'ATK', fontsize=9, color='gold', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='#0a0a15')
    plt.close()

    print(f'  Saved comparison: {save_path}')


# ============ 主程序 ============
def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("=" * 60)
    print("GAT Attack Route Visualization")
    print("Style: Nodes + Connections + Clear Routes")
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

        print("  Extracting data...")
        heat_data, routes, positions, edges = extract_all_data(events_df, match_ids, club)

        print(f"  Routes: {len(routes)}")
        print(f"  Player nodes: {len(positions)}")
        print(f"  Pass connections: {len(edges)}")

        if len(routes) == 0:
            continue

        shot_counts = Counter(r['shot_type'] for r in routes)
        print(f"  Shot types:")
        for shot_type, count in shot_counts.most_common():
            print(f"    {shot_type}: {count}")

        save_path = os.path.join(OUTPUT_PATH, f'{club.replace(" ", "_")}_gat_attack.png')
        visualize_team(club, heat_data, routes, positions, edges, save_path)

        all_results[club] = {
            'routes': routes,
            'heat_data': heat_data,
            'positions': positions,
            'edges': edges
        }

    if len(all_results) >= 2:
        print("\n" + "="*50)
        print("Generating comparison...")
        compare_path = os.path.join(OUTPUT_PATH, 'gat_attack_comparison.png')
        generate_comparison(all_results, compare_path)

    print("\n" + "="*60)
    print("Done!")
    print("="*60)


if __name__ == '__main__':
    main()
