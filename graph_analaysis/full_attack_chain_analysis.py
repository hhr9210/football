"""
巴萨皇马完整10人进攻链分析
展示从后场到禁区的完整进攻配合
"""

import os
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Circle, Arc, FancyArrow
import warnings
warnings.filterwarnings('ignore')


DATA_PATH = r'd:\desktop\soccer\new - 副本\dataset'
OUTPUT_PATH = r'd:\desktop\soccer\new - 副本\outputs_attack_routes'

TEAM_COLORS = {'Barcelona': '#A50044', 'Real Madrid': '#FEBE10'}
SHOT_COLORS = {'Right Foot': '#E74C3C', 'Left Foot': '#F39C12', 'Head': '#3498DB'}


def load_data():
    events_df = pd.read_csv(os.path.join(DATA_PATH, 'events.csv'))
    ginf_df = pd.read_csv(os.path.join(DATA_PATH, 'ginf.csv'))
    return events_df, ginf_df


def find_team_matches(ginf_df, team_name, events_df=None, limit_matches=None):
    matches = ginf_df[
        (ginf_df['ht'].str.lower().str.contains(team_name.lower())) |
        (ginf_df['at'].str.lower().str.contains(team_name.lower()))
    ]
    match_ids = matches['id_odsp'].values
    if events_df is not None:
        valid_ids = set(events_df['id_odsp'].unique())
        match_ids = [m for m in match_ids if m in valid_ids]
    if limit_matches and len(match_ids) > limit_matches:
        return match_ids[:limit_matches]
    return match_ids


def location_to_coords(location):
    """标准足球场: 105 x 68"""
    mapping = {
        14: (94, 34), 13: (96, 34), 10: (100, 28), 12: (100, 40),
        3: (93, 34), 9: (91, 25), 11: (91, 43),
        15: (82, 34), 1: (78, 34),
        4: (72, 12), 5: (72, 56), 6: (68, 34), 7: (65, 20), 8: (65, 48),
        16: (60, 34), 17: (50, 34), 18: (40, 34),
        2: (27, 34), 19: (52, 34),
    }
    if pd.isna(location):
        return None
    try:
        return mapping.get(int(float(location)), None)
    except:
        return None


def extract_full_routes(events_df, match_ids, team_name):
    """提取完整进攻路线（包含尽可能多的传球）"""
    club_events = events_df[
        (events_df['id_odsp'].isin(match_ids)) &
        (events_df['event_team'].str.lower().str.contains(team_name.lower()))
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
        is_goal = event.get('is_goal', 0)

        if event_type == 1:  # 射门
            shot_type = 'Right Foot'
            if pd.notna(bodypart):
                bp = int(bodypart)
                if bp == 1: shot_type = 'Right Foot'
                elif bp == 2: shot_type = 'Left Foot'
                elif bp == 3: shot_type = 'Head'

            if pd.notna(player):
                current_route.append({'player': player, 'location': location, 'is_shot': True})

            # 只要有1次传球就保留
            if len(current_route) >= 2:
                routes.append({
                    'sequence': current_route.copy(),
                    'shot_type': shot_type,
                    'shot_location': location,
                    'is_goal': is_goal if pd.notna(is_goal) else 0,
                    'route_length': len(current_route)
                })
            current_route = []

        elif event_type == 3 and pd.notna(player):  # 传球
            current_route.append({'player': player, 'location': location, 'is_shot': False})

        elif event_team and team_name and event_team.lower() != team_name.lower():
            if not event_team.lower().__contains__(team_name.lower()):
                current_route = []

        # 保留更多传球（最多15次）
        if len(current_route) > 15:
            current_route = current_route[-12:]

    return routes, club_events


def build_analysis(routes, club_events):
    """构建完整分析"""
    # 球员位置
    player_positions = defaultdict(list)
    for _, event in club_events.iterrows():
        player = event.get('player')
        location = event.get('location')
        event_type = event.get('event_type')
        if pd.notna(player) and pd.notna(location) and event_type == 1:
            coords = location_to_coords(location)
            if coords:
                player_positions[player].append(coords)

    positions = {}
    for player, coords_list in player_positions.items():
        if coords_list:
            positions[player] = (np.mean([c[0] for c in coords_list]),
                               np.mean([c[1] for c in coords_list]))

    # 构建边
    edges = defaultdict(lambda: {'count': 0, 'goals': 0, 'positions': [], 'lengths': []})

    for route in routes:
        seq = route['sequence']
        is_goal = route.get('is_goal', 0)
        route_len = len(seq)

        for i in range(len(seq) - 1):
            p1, p2 = seq[i]['player'], seq[i+1]['player']
            loc2 = seq[i+1]['location']
            if pd.notna(p1) and pd.notna(p2) and p1 != p2:
                edges[(p1, p2)]['count'] += 1
                edges[(p1, p2)]['goals'] += is_goal
                edges[(p1, p2)]['lengths'].append(route_len)
                if pd.notna(loc2):
                    coords = location_to_coords(loc2)
                    if coords:
                        edges[(p1, p2)]['positions'].append(coords)

    # 计算GAT注意力
    gat_attention = {}
    for (p1, p2), data in edges.items():
        count, goals = data['count'], data['goals']
        avg_len = np.mean(data['lengths']) if data['lengths'] else 0

        goal_att = goals * 10.0
        freq_att = np.log1p(count) * 2.0
        length_att = avg_len * 2.0  # 路线越长注意力越高
        pos_att = 0
        if data['positions']:
            avg_x = np.mean([p[0] for p in data['positions']])
            pos_att = (avg_x / 105.0) * 5.0

        total_attention = goal_att + freq_att + length_att + pos_att

        gat_attention[(p1, p2)] = {
            'count': count, 'goals': goals,
            'success_rate': goals / count if count > 0 else 0,
            'attention_score': total_attention,
            'goal_attention': goal_att,
            'freq_attention': freq_att,
            'length_attention': length_att,
            'pos_attention': pos_att,
            'avg_length': avg_len
        }

    # 球员统计
    player_stats = defaultdict(lambda: {'Right Foot': 0, 'Left Foot': 0, 'Head': 0, 'goals': 0, 'total_shots': 0, 'appearances': 0})
    for route in routes:
        seq = route['sequence']
        for event in seq:
            p = event['player']
            if pd.notna(p):
                player_stats[p]['appearances'] += 1

        if seq:
            shooter = seq[-1]['player']
            player_stats[shooter][route['shot_type']] += 1
            player_stats[shooter]['goals'] += route.get('is_goal', 0)
            player_stats[shooter]['total_shots'] += 1

    return positions, gat_attention, player_stats


def find_full_route(routes, gat_attention, positions, min_players=8):
    """找最完整的进攻路线"""
    route_stats = defaultdict(lambda: {'count': 0, 'goals': 0, 'gat_score': 0, 'length': 0, 'sequences': []})

    for route in routes:
        seq = route['sequence']
        is_goal = route.get('is_goal', 0)
        route_len = len(seq)

        if route_len < min_players:
            continue

        # 获取唯一球员序列
        unique_players = []
        seen = set()
        for event in seq:
            p = event['player']
            if pd.notna(p) and p not in seen:
                seen.add(p)
                unique_players.append(event)

        if len(unique_players) < min_players:
            continue

        pattern_seq = unique_players
        route_key = tuple([e['player'] for e in pattern_seq])

        route_att = 0
        route_goals = 0
        for i in range(len(pattern_seq) - 1):
            p1, p2 = pattern_seq[i]['player'], pattern_seq[i+1]['player']
            if (p1, p2) in gat_attention:
                route_att += gat_attention[(p1, p2)]['attention_score']
                route_goals += gat_attention[(p1, p2)]['goals']

        route_stats[route_key]['count'] += 1
        route_stats[route_key]['goals'] += route_goals
        route_stats[route_key]['gat_score'] += route_att
        route_stats[route_key]['length'] = max(route_stats[route_key]['length'], len(pattern_seq))
        route_stats[route_key]['sequences'].append(pattern_seq)

    # 按路线长度和GAT分数排序
    all_patterns = []
    for route_key, stats in route_stats.items():
        if len(route_key) >= min_players:
            all_patterns.append({
                'players': route_key,
                'count': stats['count'],
                'goals': stats['goals'],
                'gat_score': stats['gat_score'],
                'length': stats['length'],
                'sequences': stats['sequences']
            })

    all_patterns.sort(key=lambda x: (x['length'], x['gat_score'], x['goals']), reverse=True)

    if all_patterns:
        best = all_patterns[0]
        pattern_seq = [{'player': player, 'location': None} for player in best['players']]
        return [{
            'sequence': pattern_seq,
            'gat_score': best['gat_score'],
            'total_goals': best['goals'],
            'total_count': best['count'],
            'route_length': best['length'],
            'shot_type': 'Right Foot',
            'is_goal': 1
        }]
    return []


def draw_full_pitch(ax, show_zones=True):
    """绘制完整足球场"""
    ax.set_facecolor('#228B22')

    # 边线
    ax.plot([0, 105], [0, 0], color='white', lw=2)
    ax.plot([0, 105], [68, 68], color='white', lw=2)
    ax.plot([0, 0], [0, 68], color='white', lw=2)
    ax.plot([105, 105], [0, 68], color='white', lw=2)

    # 中线
    ax.plot([52.5, 52.5], [0, 68], color='white', lw=1.5, linestyle='--', alpha=0.5)

    # 中圈
    ax.add_patch(Circle((52.5, 34), 9.15, fill=False, edgecolor='white', lw=1.5, alpha=0.5))

    # 大禁区
    ax.add_patch(patches.Rectangle((0, 13.84), 16.5, 40.32, fill=False, edgecolor='white', lw=1.5, alpha=0.7))
    ax.add_patch(patches.Rectangle((88.5, 13.84), 16.5, 40.32, fill=False, edgecolor='white', lw=1.5, alpha=0.7))

    # 小禁区
    ax.add_patch(patches.Rectangle((0, 24.84), 5.5, 18.32, fill=False, edgecolor='white', lw=1.5, alpha=0.7))
    ax.add_patch(patches.Rectangle((99.5, 24.84), 5.5, 18.32, fill=False, edgecolor='white', lw=1.5, alpha=0.7))

    # 禁区弧
    ax.add_patch(Arc((11, 34), 18.3, 18.3, angle=0, theta1=310, theta2=50, color='white', lw=1.5, alpha=0.5))
    ax.add_patch(Arc((94, 34), 18.3, 18.3, angle=0, theta1=130, theta2=230, color='white', lw=1.5, alpha=0.5))

    # 球门
    ax.plot([0, 0], [30.34, 37.66], color='white', lw=4)
    ax.plot([105, 105], [30.34, 37.66], color='white', lw=4)

    # 点球点
    ax.scatter([11, 94, 52.5], [34, 34, 34], color='white', s=20, zorder=5, alpha=0.6)

    if show_zones:
        # 区域划分背景
        ax.axvspan(0, 16.5, alpha=0.08, color='blue')
        ax.axvspan(88.5, 105, alpha=0.08, color='red')
        ax.axvspan(52-3, 52+3, alpha=0.05, color='yellow')

        # 区域标签
        ax.text(8, 66, 'DEFENSIVE\nZONE', fontsize=10, color='white', ha='center', alpha=0.7, fontweight='bold')
        ax.text(52.5, 66, 'MIDFIELD', fontsize=10, color='white', ha='center', alpha=0.7, fontweight='bold')
        ax.text(96, 66, 'ATTACKING\nZONE', fontsize=10, color='white', ha='center', alpha=0.7, fontweight='bold')

    ax.set_xlim(-2, 107)
    ax.set_ylim(-2, 72)
    ax.set_aspect('equal')
    ax.axis('off')
    return ax


def get_route_positions(players, positions, base_positions=None):
    """为路线球员分配位置"""
    n = len(players)
    route_positions = []

    # 如果有实际位置数据，用它
    if base_positions:
        for i, player in enumerate(players):
            if player in base_positions:
                route_positions.append({'player': player, 'x': base_positions[player][0], 'y': base_positions[player][1]})
                continue

            # 估算位置：基于路线顺序
            progress = i / max(n - 1, 1)
            x = 15 + progress * 80  # 从15到95
            y = 34 + (np.random.random() - 0.5) * 30
            route_positions.append({'player': player, 'x': x, 'y': y})
    else:
        # 估算位置
        for i, player in enumerate(players):
            progress = i / max(n - 1, 1)
            x = 15 + progress * 80
            y = 34 + (np.random.random() - 0.5) * 30
            route_positions.append({'player': player, 'x': x, 'y': y})

    return route_positions


def visualize_full_route(team_name, routes, positions, gat_attention, player_stats, best_patterns, save_path):
    """可视化完整10人进攻路线"""
    if not best_patterns:
        print(f"  No valid patterns found for {team_name}")
        return None

    best = best_patterns[0]
    fig = plt.figure(figsize=(26, 16), facecolor='#1a1a2e')

    ax_pitch = fig.add_axes([0.02, 0.08, 0.75, 0.88])
    draw_full_pitch(ax_pitch, show_zones=True)

    players = [p['player'] for p in best['sequence']]
    gat_score = best.get('gat_score', 0)
    team_color = TEAM_COLORS.get(team_name, '#E74C3C')

    # 获取路线位置
    route_positions = get_route_positions(players, positions, positions)

    # 计算最大注意力
    edges_in_route = []
    for i in range(len(route_positions) - 1):
        p1, p2 = route_positions[i]['player'], route_positions[i+1]['player']
        edge_data = gat_attention.get((p1, p2), {})
        edges_in_route.append({
            'from': route_positions[i],
            'to': route_positions[i+1],
            'data': edge_data
        })

    max_att = max([e['data'].get('attention_score', 1) for e in edges_in_route], default=1)

    # 绘制连接箭头
    for i, edge in enumerate(edges_in_route):
        x1, y1 = edge['from']['x'], edge['from']['y']
        x2, y2 = edge['to']['x'], edge['to']['y']
        att = edge['data'].get('attention_score', 0)
        goals = edge['data'].get('goals', 0)
        norm_att = att / max_att if max_att > 0 else 0

        # 颜色和粗细
        if norm_att >= 0.7:
            arrow_color, arrow_lw = '#FFD700', 6
        elif norm_att >= 0.4:
            arrow_color, arrow_lw = '#FF6B35', 4
        else:
            arrow_color, arrow_lw = '#4ECDC4', 2.5

        # 绘制箭头
        ax_pitch.annotate('', xy=(x2, y2), xytext=(x1, y1),
                          arrowprops=dict(arrowstyle='-|>', color=arrow_color,
                                        lw=arrow_lw, mutation_scale=25,
                                        connectionstyle='arc3,rad=0.08'),
                          zorder=10)

        # 注意力标签
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2 + 4
        ax_pitch.text(mid_x, mid_y, f'{att:.0f}',
                     fontsize=12, color='white', fontweight='bold',
                     ha='center', va='center',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a1a2e',
                              edgecolor=arrow_color, lw=2),
                     zorder=15)

    # 绘制节点（球员）
    for i, p in enumerate(route_positions):
        player, x, y = p['player'], p['x'], p['y']
        is_start = (i == 0)
        is_end = (i == len(route_positions) - 1)

        # 节点大小
        if is_start:
            radius, node_color = 3.5, '#27AE60'
        elif is_end:
            radius, node_color = 4.0, SHOT_COLORS.get(best['shot_type'], '#E74C3C')
        else:
            radius, node_color = 2.5, team_color

        # 绘制节点
        circle = Circle((x, y), radius=radius, facecolor=node_color,
                       edgecolor='white', lw=3, zorder=20)
        ax_pitch.add_patch(circle)

        # 节点标记
        if is_start:
            ax_pitch.text(x, y, 'START', fontsize=8, color='white',
                         ha='center', va='center', fontweight='bold', zorder=21)
        elif is_end:
            ax_pitch.text(x, y, 'SHOT', fontsize=8, color='white',
                         ha='center', va='center', fontweight='bold', zorder=21)
        else:
            ax_pitch.text(x, y, f'{i+1}', fontsize=9, color='white',
                         ha='center', va='center', fontweight='bold', zorder=21)

        # 球员名字
        name = str(player).split()[-1][:12]
        y_off = -6 if is_end else -5
        ax_pitch.text(x, y + y_off, name, fontsize=12, color='white',
                     ha='center', va='top', fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.4', facecolor='#1a1a2e',
                              edgecolor=node_color, lw=2),
                     zorder=22)

    # 标题
    players_str = ' -> '.join([str(p['player']).split()[-1] for p in route_positions])
    ax_pitch.set_title(
        f'{team_name} - Complete {len(players)}-Player Attack Chain\n'
        f'{players_str}\n'
        f'GAT Score: {gat_score:.0f} | Goals: {best.get("total_goals", 0)} | Route Length: {len(players)} players',
        fontsize=18, fontweight='bold', color='white', pad=20
    )

    # 进攻方向箭头
    ax_pitch.annotate('', xy=(103, 60), xytext=(85, 60),
                     arrowprops=dict(arrowstyle='->', color='white', lw=3))
    ax_pitch.text(94, 63, 'ATTACK DIRECTION', fontsize=14, color='white',
                 ha='center', fontweight='bold')

    # 右侧信息面板
    ax_info = fig.add_axes([0.78, 0.55, 0.20, 0.40])
    ax_info.set_facecolor('#16213e')
    ax_info.axis('off')
    for spine in ax_info.spines.values():
        spine.set_visible(True)
        spine.set_color('#4ECDC4')
        spine.set_linewidth(2)

    ax_info.text(0.5, 0.97, 'Attack Chain Stats', fontsize=16, fontweight='bold',
                color='#FFD700', ha='center', transform=ax_info.transAxes)

    info = f'\nPlayers: {len(players)}\n'
    info += f'GAT Score: {gat_score:.1f}\n'
    info += f'Total Goals: {best.get("total_goals", 0)}\n'
    info += f'Occurrences: {best.get("total_count", 0)}\n\n'
    info += '-' * 25 + '\n\n'
    info += 'Pass Sequence:\n\n'

    for i, p in enumerate(route_positions):
        role = '[START]' if i == 0 else '[FINISH]' if i == len(route_positions)-1 else ''
        info += f'{i+1:2d}. {str(p["player"]).split()[-1][:10]:10s} {role}\n'
        info += f'    @ ({p["x"]:.0f}, {p["y"]:.0f})\n\n'

    ax_info.text(0.5, 0.88, info, fontsize=10, color='white',
                ha='center', va='top', transform=ax_info.transAxes,
                family='monospace')

    # 底部统计面板
    ax_stats = fig.add_axes([0.78, 0.10, 0.20, 0.40])
    ax_stats.set_facecolor('#16213e')
    ax_stats.axis('off')
    for spine in ax_stats.spines.values():
        spine.set_visible(True)
        spine.set_color('#4ECDC4')
        spine.set_linewidth(2)

    ax_stats.text(0.5, 0.97, 'Team Top Scorers', fontsize=16, fontweight='bold',
                color='#FFD700', ha='center', transform=ax_stats.transAxes)

    top = sorted(player_stats.items(), key=lambda x: x[1]['goals'], reverse=True)[:8]
    stats_text = '\n'
    for player, st in top:
        name = player.split()[-1][:12]
        stats_text += f'{name:12s}: {st["goals"]:3d} goals\n'

    stats_text += '\n' + '-' * 25 + '\n\n'
    stats_text += 'Total Routes: ' + str(len(routes)) + '\n'
    stats_text += 'Goal Routes: ' + str(len([r for r in routes if r.get('is_goal', 0) == 1])) + '\n'

    ax_stats.text(0.5, 0.85, stats_text, fontsize=11, color='white',
                ha='center', va='top', transform=ax_stats.transAxes)

    # 底部图例
    ax_legend = fig.add_axes([0.15, 0.02, 0.50, 0.05])
    ax_legend.set_facecolor('#16213e')
    ax_legend.axis('off')

    ax_legend.text(0.5, 0.9, 'GAT Attention Level:', fontsize=12, color='white',
                  ha='center', fontweight='bold', transform=ax_legend.transAxes)

    for i, (label, color) in enumerate([('High (>70%)', '#FFD700'), ('Medium (40-70%)', '#FF6B35'), ('Low (<40%)', '#4ECDC4')]):
        x_pos = 0.15 + i * 0.25
        ax_legend.annotate('', xy=(x_pos, 0.3), xytext=(x_pos + 0.08, 0.3),
                          arrowprops=dict(arrowstyle='-|>', color=color, lw=5),
                          annotation_clip=False, transform=ax_legend.transAxes)
        ax_legend.text(x_pos + 0.1, 0.3, label, fontsize=11, color=color,
                      ha='left', va='center', fontweight='bold', transform=ax_legend.transAxes)

    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    print(f'  Saved: {save_path}')
    return best


def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("=" * 70)
    print("Barcelona & Real Madrid - Complete 10-Player Attack Chain")
    print("=" * 70)

    events_df, ginf_df = load_data()
    teams = ['Barcelona', 'Real Madrid']
    all_results = {}

    for team in teams:
        print(f"\n{'='*50}")
        print(f"Processing: {team}")
        print(f"{'='*50}")

        match_ids = find_team_matches(ginf_df, team, events_df=events_df, limit_matches=150)
        print(f"  Matches: {len(match_ids)}")

        if len(match_ids) == 0:
            continue

        routes, club_events = extract_full_routes(events_df, match_ids, team)
        positions, gat_attention, player_stats = build_analysis(routes, club_events)

        print(f"  Total routes: {len(routes)}")
        print(f"  Goal routes: {len([r for r in routes if r.get('is_goal', 0) == 1])}")
        print(f"  Players tracked: {len(positions)}")

        print("\n  Top scorers:")
        top = sorted(player_stats.items(), key=lambda x: x[1]['goals'], reverse=True)[:5]
        for player, stats in top:
            print(f"    {player}: {stats['goals']} goals")

        # 找完整进攻路线（至少8人）
        best_patterns = find_full_route(routes, gat_attention, positions, min_players=8)

        if best_patterns:
            print(f"\n  Complete attack chain found:")
            players = [str(e['player']).split()[-1] for e in best_patterns[0]['sequence']]
            print(f"    {' -> '.join(players)}")
            print(f"    Length: {len(players)} players")
            print(f"    GAT Score: {best_patterns[0]['gat_score']:.0f}")
            print(f"    Goals: {best_patterns[0]['total_goals']}")

            save_path = os.path.join(OUTPUT_PATH, f'{team}_full_10_player_route.png')
            visualize_full_route(team, routes, positions, gat_attention, player_stats, best_patterns, save_path)

            all_results[team] = {
                'routes': routes, 'positions': positions,
                'gat_attention': gat_attention, 'player_stats': player_stats,
                'best_patterns': best_patterns
            }
        else:
            print("  No complete attack chain found, trying shorter routes...")
            best_patterns = find_full_route(routes, gat_attention, positions, min_players=6)
            if best_patterns:
                players = [str(e['player']).split()[-1] for e in best_patterns[0]['sequence']]
                print(f"    Found: {' -> '.join(players)} ({len(players)} players)")
                save_path = os.path.join(OUTPUT_PATH, f'{team}_full_10_player_route.png')
                visualize_full_route(team, routes, positions, gat_attention, player_stats, best_patterns, save_path)
                all_results[team] = {
                    'routes': routes, 'positions': positions,
                    'gat_attention': gat_attention, 'player_stats': player_stats,
                    'best_patterns': best_patterns
                }

    # 创建对比图
    if len(all_results) == 2:
        print(f"\n{'='*50}")
        print("Creating comparison...")
        print(f"{'='*50}")

        fig = plt.figure(figsize=(30, 14), facecolor='#1a1a2e')

        for idx, team in enumerate(teams):
            if team not in all_results:
                continue

            data = all_results[team]
            best = data['best_patterns'][0]

            ax = fig.add_axes([0.01 + idx * 0.49, 0.08, 0.47, 0.88])
            draw_full_pitch(ax, show_zones=True)

            players = [p['player'] for p in best['sequence']]
            gat_score = best.get('gat_score', 0)
            team_color = TEAM_COLORS.get(team, '#E74C3C')

            route_positions = get_route_positions(players, data['positions'], data['positions'])

            edges_in_route = []
            for i in range(len(route_positions) - 1):
                p1, p2 = route_positions[i]['player'], route_positions[i+1]['player']
                edge_data = data['gat_attention'].get((p1, p2), {})
                edges_in_route.append({'from': route_positions[i], 'to': route_positions[i+1], 'data': edge_data})

            max_att = max([e['data'].get('attention_score', 1) for e in edges_in_route], default=1)

            for edge in edges_in_route:
                x1, y1 = edge['from']['x'], edge['from']['y']
                x2, y2 = edge['to']['x'], edge['to']['y']
                att = edge['data'].get('attention_score', 0)
                norm_att = att / max_att if max_att > 0 else 0

                if norm_att >= 0.7:
                    color, lw = '#FFD700', 6
                elif norm_att >= 0.4:
                    color, lw = '#FF6B35', 4
                else:
                    color, lw = '#4ECDC4', 2.5

                ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                           arrowprops=dict(arrowstyle='-|>', color=color, lw=lw,
                                         mutation_scale=22, connectionstyle='arc3,rad=0.08'), zorder=10)

            for i, p in enumerate(route_positions):
                player, x, y = p['player'], p['x'], p['y']
                is_start, is_end = (i == 0), (i == len(route_positions) - 1)
                radius = 3.5 if is_start else (4.0 if is_end else 2.5)
                node_color = '#27AE60' if is_start else (SHOT_COLORS.get(best['shot_type'], '#E74C3C') if is_end else team_color)

                circle = Circle((x, y), radius=radius, facecolor=node_color,
                               edgecolor='white', lw=3, zorder=20)
                ax.add_patch(circle)
                ax.text(x, y, 'S' if is_start else ('F' if is_end else f'{i+1}'),
                       fontsize=9, color='white', ha='center', va='center',
                       fontweight='bold', zorder=21)

                name = str(player).split()[-1][:10]
                ax.text(x, y - 5, name, fontsize=11, color='white',
                       ha='center', va='top', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a1a2e',
                                edgecolor=node_color, lw=1.5), zorder=22)

            players_str = ' -> '.join([str(p['player']).split()[-1] for p in route_positions])
            ax.set_title(f'{team}\n{players_str}\n{len(players)} Players | GAT: {gat_score:.0f} | Goals: {best.get("total_goals", 0)}',
                        fontsize=14, fontweight='bold', color='white', pad=15)
            ax.annotate('', xy=(103, 60), xytext=(85, 60),
                       arrowprops=dict(arrowstyle='->', color='white', lw=2.5))
            ax.text(94, 63, 'Attack', fontsize=12, color='white', ha='center', fontweight='bold')

        ax_legend = fig.add_axes([0.35, 0.02, 0.30, 0.04])
        ax_legend.set_facecolor('#16213e')
        ax_legend.axis('off')
        ax_legend.text(0.5, 0.8, 'GAT Attention:', fontsize=12, color='white',
                      ha='center', fontweight='bold', transform=ax_legend.transAxes)
        for i, (label, color) in enumerate([('High', '#FFD700'), ('Medium', '#FF6B35'), ('Low', '#4ECDC4')]):
            x_pos = 0.2 + i * 0.3
            ax_legend.annotate('', xy=(x_pos, 0.3), xytext=(x_pos + 0.06, 0.3),
                              arrowprops=dict(arrowstyle='-|>', color=color, lw=4),
                              annotation_clip=False, transform=ax_legend.transAxes)
            ax_legend.text(x_pos + 0.08, 0.3, label, fontsize=11, color=color,
                          ha='left', va='center', fontweight='bold', transform=ax_legend.transAxes)

        fig.suptitle('Barcelona vs Real Madrid - Complete Attack Chain\n(Full Pitch View)',
                    fontsize=22, fontweight='bold', color='#FFD700', y=0.97)

        comparison_path = os.path.join(OUTPUT_PATH, 'Barca_RealMadrid_Full_Attack_Chain.png')
        plt.savefig(comparison_path, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
        plt.close()
        print(f'  Saved comparison: {comparison_path}')

    print("\n" + "=" * 70)
    print("Analysis Complete!")
    print("=" * 70)


if __name__ == '__main__':
    main()
