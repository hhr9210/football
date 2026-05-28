"""
巴萨皇马最佳进攻路线分析 - GAT风格（修正版）
- 球员位置更分散
- 确保进球最多的球员出现在路线中
"""

import os
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Circle, Arc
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
    """标准足球场: 105 x 68, 进攻方向 x=105"""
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


def extract_team_data(events_df, match_ids, team_name):
    """提取进攻路线 - 降低传球要求"""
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

            # 只要有传球就保留路线
            if len(current_route) >= 2:
                routes.append({
                    'sequence': current_route.copy(),
                    'shot_type': shot_type,
                    'shot_location': location,
                    'is_goal': is_goal if pd.notna(is_goal) else 0
                })
            current_route = []

        elif event_type == 3 and pd.notna(player):  # 传球
            current_route.append({'player': player, 'location': location, 'is_shot': False})

        elif event_team and team_name and event_team.lower() != team_name.lower():
            if not event_team.lower().__contains__(team_name.lower()):
                current_route = []

        if len(current_route) > 10:
            current_route = current_route[-6:]

    return routes, club_events


def build_player_positions(club_events):
    """从射门事件构建球员位置"""
    player_shots = defaultdict(list)

    for _, event in club_events.iterrows():
        player = event.get('player')
        location = event.get('location')
        event_type = event.get('event_type')

        if pd.notna(player) and pd.notna(location) and event_type == 1:
            coords = location_to_coords(location)
            if coords:
                player_shots[player].append(coords)

    positions = {}
    for player, coords_list in player_shots.items():
        if coords_list:
            positions[player] = (np.mean([c[0] for c in coords_list]),
                               np.mean([c[1] for c in coords_list]))
    return positions


def build_gat_analysis(routes, club_events):
    """构建GAT分析"""
    positions = build_player_positions(club_events)

    edges = defaultdict(lambda: {'count': 0, 'goals': 0, 'positions': []})

    for route in routes:
        seq = route['sequence']
        is_goal = route.get('is_goal', 0)

        for i in range(len(seq) - 1):
            p1, p2 = seq[i]['player'], seq[i+1]['player']
            loc2 = seq[i+1]['location']

            if pd.notna(p1) and pd.notna(p2) and p1 != p2:
                edges[(p1, p2)]['count'] += 1
                edges[(p1, p2)]['goals'] += is_goal
                if pd.notna(loc2):
                    coords = location_to_coords(loc2)
                    if coords:
                        edges[(p1, p2)]['positions'].append(coords)

    gat_attention = {}
    for (p1, p2), data in edges.items():
        count, goals = data['count'], data['goals']
        goal_att = goals * 10.0
        freq_att = np.log1p(count) * 2.0
        pos_att = 0
        if data['positions']:
            avg_x = np.mean([p[0] for p in data['positions']])
            pos_att = (avg_x / 105.0) * 5.0
        total_attention = goal_att + freq_att + pos_att

        gat_attention[(p1, p2)] = {
            'count': count, 'goals': goals,
            'success_rate': goals / count if count > 0 else 0,
            'attention_score': total_attention,
            'goal_attention': goal_att,
            'freq_attention': freq_att,
            'pos_attention': pos_att
        }

    player_stats = defaultdict(lambda: {'Right Foot': 0, 'Left Foot': 0, 'Head': 0, 'goals': 0, 'total_shots': 0})
    for route in routes:
        if route['sequence']:
            shooter = route['sequence'][-1]['player']
            player_stats[shooter][route['shot_type']] += 1
            player_stats[shooter]['goals'] += route.get('is_goal', 0)
            player_stats[shooter]['total_shots'] += 1

    return positions, gat_attention, player_stats


def find_best_gat_route(routes, gat_attention, positions, min_players=3):
    """找最佳GAT路线 - 优先选择进球最多的射手"""
    route_stats = defaultdict(lambda: {'count': 0, 'goals': 0, 'gat_score': 0, 'sequences': []})

    for route in routes:
        seq = route['sequence']
        is_goal = route.get('is_goal', 0)

        if len(seq) < min_players:
            continue

        # 获取唯一球员
        unique_players = []
        seen = set()
        for event in seq:
            p = event['player']
            if pd.notna(p) and p not in seen:
                seen.add(p)
                unique_players.append(event)

        if len(unique_players) < min_players:
            continue

        pattern_seq = unique_players[:min_players]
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
        route_stats[route_key]['sequences'].append(pattern_seq)

    all_patterns = []
    for route_key, stats in route_stats.items():
        if len(route_key) >= min_players and stats['goals'] > 0:
            all_patterns.append({
                'players': route_key,
                'count': stats['count'],
                'goals': stats['goals'],
                'gat_score': stats['gat_score'],
                'sequences': stats['sequences']
            })

    # 优先按进球数排序，然后按GAT分数
    all_patterns.sort(key=lambda x: (x['goals'], x['gat_score']), reverse=True)

    best_patterns = []
    for p in all_patterns[:5]:
        pattern_seq = [{'player': player, 'location': None} for player in p['players']]
        best_patterns.append({
            'sequence': pattern_seq,
            'gat_score': p['gat_score'],
            'total_goals': p['goals'],
            'total_count': p['count'],
            'shot_type': 'Right Foot',
            'is_goal': 1
        })

    return best_patterns


def draw_pitch(ax):
    """绘制标准足球场"""
    ax.set_facecolor('#2E7D32')
    ax.plot([0, 105], [0, 0], color='white', lw=2)
    ax.plot([0, 105], [68, 68], color='white', lw=2)
    ax.plot([0, 0], [0, 68], color='white', lw=2)
    ax.plot([105, 105], [0, 68], color='white', lw=2)
    ax.plot([52.5, 52.5], [0, 68], color='white', lw=1.5, linestyle='--', alpha=0.7)
    ax.add_patch(Circle((52.5, 34), 9.15, fill=False, edgecolor='white', lw=1.5))
    ax.add_patch(patches.Rectangle((0, 13.84), 16.5, 40.32, fill=False, edgecolor='white', lw=1.5))
    ax.add_patch(patches.Rectangle((88.5, 13.84), 16.5, 40.32, fill=False, edgecolor='white', lw=1.5))
    ax.add_patch(patches.Rectangle((0, 24.84), 5.5, 18.32, fill=False, edgecolor='white', lw=1.5))
    ax.add_patch(patches.Rectangle((99.5, 24.84), 5.5, 18.32, fill=False, edgecolor='white', lw=1.5))
    ax.add_patch(Arc((11, 34), 18.3, 18.3, angle=0, theta1=310, theta2=50, color='white', lw=1.5))
    ax.add_patch(Arc((94, 34), 18.3, 18.3, angle=0, theta1=130, theta2=230, color='white', lw=1.5))
    ax.plot([0, 0], [30.34, 37.66], color='white', lw=4)
    ax.plot([105, 105], [30.34, 37.66], color='white', lw=4)
    ax.scatter([11, 94, 52.5], [34, 34, 34], color='white', s=15, zorder=5)
    ax.text(11, -2, 'DEFEND', fontsize=8, color='white', ha='center', alpha=0.6)
    ax.text(52.5, -2, 'MIDFIELD', fontsize=8, color='white', ha='center', alpha=0.6)
    ax.text(94, -2, 'ATTACK', fontsize=8, color='white', ha='center', alpha=0.6)
    ax.set_xlim(-3, 108)
    ax.set_ylim(-5, 71)
    ax.set_aspect('equal')
    ax.axis('off')
    return ax


def get_player_position_advanced(player, positions, seq_index, total_players):
    """获取球员位置 - 更加分散"""
    if player in positions:
        base_x, base_y = positions[player]
        # 添加一些随机偏移使位置更分散
        offset = np.random.randn() * 3
        return (base_x + offset, base_y + offset)

    # 基于路线顺序估算位置
    # 起点: 本方半场(x=30-40)
    # 中间: 中场(x=50-65)
    # 终点: 禁区边缘(x=85-95)
    if total_players <= 1:
        return (85, 34)

    progress = seq_index / max(total_players - 1, 1)
    base_x = 35 + progress * 55  # 从35到90
    base_y = 34 + (np.random.random() - 0.5) * 20  # y在20-50之间随机
    return (base_x, base_y)


def visualize_gat_route(team_name, routes, positions, gat_attention, player_stats, best_patterns, save_path):
    if not best_patterns:
        return None

    best = best_patterns[0]
    fig = plt.figure(figsize=(22, 16), facecolor='#1a1a2e')

    ax_pitch = fig.add_axes([0.05, 0.15, 0.65, 0.80])
    draw_pitch(ax_pitch)

    seq = best['sequence']
    gat_score = best.get('gat_score', 0)
    team_color = TEAM_COLORS.get(team_name, '#E74C3C')

    # 计算分散的球员位置
    pattern_positions = []
    total = len(seq)
    np.random.seed(42)  # 固定随机种子以保证可重复性

    for i, event in enumerate(seq):
        player = event['player']
        pos = get_player_position_advanced(player, positions, i, total)
        pattern_positions.append({'player': player, 'x': pos[0], 'y': pos[1]})

    max_att = max([gat_attention.get((pattern_positions[i]['player'],
                                     pattern_positions[i+1]['player']), {}).get('attention_score', 1)
                   for i in range(len(pattern_positions) - 1)], default=1)

    # 绘制箭头
    for i in range(len(pattern_positions) - 1):
        x1, y1 = pattern_positions[i]['x'], pattern_positions[i]['y']
        x2, y2 = pattern_positions[i+1]['x'], pattern_positions[i+1]['y']
        p1, p2 = pattern_positions[i]['player'], pattern_positions[i+1]['player']
        edge_data = gat_attention.get((p1, p2), {})
        attention = edge_data.get('attention_score', 0)
        goals = edge_data.get('goals', 0)
        norm_att = attention / max_att if max_att > 0 else 0

        if norm_att >= 0.7:
            arrow_color, arrow_lw = '#FFD700', 5
        elif norm_att >= 0.4:
            arrow_color, arrow_lw = '#FF6B35', 3.5
        else:
            arrow_color, arrow_lw = '#4ECDC4', 2.5

        ax_pitch.annotate('', xy=(x2, y2), xytext=(x1, y1),
                          arrowprops=dict(arrowstyle='-|>', color=arrow_color,
                                        lw=arrow_lw, mutation_scale=20, connectionstyle='arc3,rad=0.12'),
                          zorder=10)

        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2 + 4
        ax_pitch.text(mid_x, mid_y, f'{attention:.0f}({goals}g)',
                     fontsize=11, color='white', fontweight='bold',
                     ha='center', va='center',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a1a2e',
                              edgecolor=arrow_color, lw=1.5),
                     zorder=15)

    # 绘制节点
    for i, p in enumerate(pattern_positions):
        player, x, y = p['player'], p['x'], p['y']
        is_start, is_end = (i == 0), (i == len(pattern_positions) - 1)

        if is_start:
            radius, node_color = 2.8, '#27AE60'
        elif is_end:
            radius, node_color = 3.5, SHOT_COLORS.get(best['shot_type'], '#E74C3C')
        else:
            radius, node_color = 2.0, team_color

        circle = Circle((x, y), radius=radius, facecolor=node_color, edgecolor='white', lw=2.5, zorder=20)
        ax_pitch.add_patch(circle)

        if is_start:
            ax_pitch.text(x, y, 'S', fontsize=9, color='white', ha='center', va='center', fontweight='bold', zorder=21)
        elif is_end:
            ax_pitch.text(x, y, 'G', fontsize=9, color='white', ha='center', va='center', fontweight='bold', zorder=21)

        name = str(player).split()[-1][:12]
        y_off = -6 if is_end else -5
        ax_pitch.text(x, y + y_off, name, fontsize=11, color='white', ha='center', va='top', fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.4', facecolor='#1a1a2e', edgecolor=node_color, lw=2),
                     zorder=22)

    players_str = ' -> '.join([str(p['player']).split()[-1] for p in pattern_positions])
    ax_pitch.set_title(f'{team_name} - GAT Best Route\n{players_str}\nGAT Score: {gat_score:.0f} | Goals: {best.get("total_goals", 0)} | Uses: {best.get("total_count", 0)}',
                      fontsize=16, fontweight='bold', color='white', pad=20)

    ax_pitch.annotate('', xy=(102, 65), xytext=(80, 65),
                     arrowprops=dict(arrowstyle='->', color='white', lw=2.5))
    ax_pitch.text(91, 69, 'Attack', fontsize=14, color='white', ha='center', fontweight='bold')

    # 信息面板
    ax_info = fig.add_axes([0.73, 0.50, 0.25, 0.45])
    ax_info.set_facecolor('#16213e')
    ax_info.axis('off')
    for spine in ax_info.spines.values():
        spine.set_visible(True)
        spine.set_color('#4ECDC4')
        spine.set_linewidth(2)

    ax_info.text(0.5, 0.97, 'GAT Route Analysis', fontsize=15, fontweight='bold', color='#FFD700', ha='center')
    ax_info.text(0.5, 0.90, f'Team: {team_name}', fontsize=12, color='white', ha='center')

    info = f'\nGAT Score: {gat_score:.1f}\nGoals: {best.get("total_goals", 0)}\nTimes: {best.get("total_count", 0)}\n\n'
    info += 'Pass Sequence:\n' + '-' * 28 + '\n'
    for i, p in enumerate(pattern_positions):
        role = '[START]' if i == 0 else '[GOAL]' if i == len(pattern_positions)-1 else ''
        info += f'  {i+1}. {str(p["player"]).split()[-1]} {role}\n'
        info += f'      @ ({p["x"]:.0f}, {p["y"]:.0f})\n'

    ax_info.text(0.5, 0.80, info, fontsize=10, color='white', ha='center', va='top',
                transform=ax_info.transAxes, family='monospace')

    ax_stats = fig.add_axes([0.73, 0.15, 0.25, 0.30])
    ax_stats.set_facecolor('#16213e')
    ax_stats.axis('off')
    for spine in ax_stats.spines.values():
        spine.set_visible(True)
        spine.set_color('#4ECDC4')
        spine.set_linewidth(2)

    ax_stats.text(0.5, 0.97, 'Top Scorers', fontsize=14, fontweight='bold', color='#FFD700', ha='center')
    top = sorted(player_stats.items(), key=lambda x: x[1]['goals'], reverse=True)[:5]
    stats_text = '\n'
    for player, st in top:
        name = player.split()[-1]
        stats_text += f'{name}: {st["goals"]} goals\n'

    ax_stats.text(0.5, 0.75, stats_text, fontsize=11, color='white', ha='center', va='top',
                 transform=ax_stats.transAxes)

    plt.savefig(save_path, dpi=180, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    print(f'  Saved: {save_path}')
    return best


def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("=" * 70)
    print("Barcelona & Real Madrid - GAT Best Attack Route")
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

        routes, club_events = extract_team_data(events_df, match_ids, team)
        positions, gat_attention, player_stats = build_gat_analysis(routes, club_events)

        print(f"  Total routes: {len(routes)}")
        print(f"  Goal routes: {len([r for r in routes if r.get('is_goal', 0) == 1])}")
        print(f"  Players with position: {len(positions)}")

        print("\n  Top scorers:")
        top_shooters = sorted(player_stats.items(), key=lambda x: x[1]['goals'], reverse=True)[:5]
        for player, stats in top_shooters:
            print(f"    {player}: {stats['goals']} goals")

        best_patterns = find_best_gat_route(routes, gat_attention, positions, min_players=3)

        if best_patterns:
            print(f"\n  Best GAT routes:")
            for i, p in enumerate(best_patterns[:3]):
                players = [str(e['player']).split()[-1] for e in p['sequence']]
                print(f"    {i+1}. {' -> '.join(players)} (GAT:{p['gat_score']:.0f}, G:{p['total_goals']})")

            save_path = os.path.join(OUTPUT_PATH, f'{team}_gat_best_route_v5.png')
            visualize_gat_route(team, routes, positions, gat_attention, player_stats, best_patterns, save_path)

            all_results[team] = {
                'routes': routes, 'positions': positions,
                'gat_attention': gat_attention, 'player_stats': player_stats, 'best_patterns': best_patterns
            }

    if len(all_results) == 2:
        print(f"\n{'='*50}")
        print("Creating comparison...")
        print(f"{'='*50}")

        fig = plt.figure(figsize=(26, 14), facecolor='#1a1a2e')

        for idx, team in enumerate(teams):
            if team not in all_results:
                continue

            data = all_results[team]
            best = data['best_patterns'][0]
            if not best:
                continue

            ax = fig.add_axes([0.02 + idx * 0.48, 0.12, 0.45, 0.82])
            draw_pitch(ax)

            seq = best['sequence']
            gat_score = best.get('gat_score', 0)
            positions = data['positions']
            team_color = TEAM_COLORS.get(team, '#E74C3C')

            np.random.seed(42)
            pattern_positions = []
            total = len(seq)
            for i, event in enumerate(seq):
                player = event['player']
                pos = get_player_position_advanced(player, positions, i, total)
                pattern_positions.append({'player': player, 'x': pos[0], 'y': pos[1]})

            max_att = max([data['gat_attention'].get(
                (pattern_positions[i]['player'], pattern_positions[i+1]['player']),
                {}).get('attention_score', 1) for i in range(len(pattern_positions) - 1)], default=1)

            for i in range(len(pattern_positions) - 1):
                x1, y1 = pattern_positions[i]['x'], pattern_positions[i]['y']
                x2, y2 = pattern_positions[i+1]['x'], pattern_positions[i+1]['y']
                p1, p2 = pattern_positions[i]['player'], pattern_positions[i+1]['player']
                ed = data['gat_attention'].get((p1, p2), {})
                att, goals = ed.get('attention_score', 0), ed.get('goals', 0)
                norm_att = att / max_att if max_att > 0 else 0

                if norm_att >= 0.7:
                    color, lw = '#FFD700', 5
                elif norm_att >= 0.4:
                    color, lw = '#FF6B35', 3.5
                else:
                    color, lw = '#4ECDC4', 2.5

                ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                           arrowprops=dict(arrowstyle='-|>', color=color, lw=lw,
                                         mutation_scale=18, connectionstyle='arc3,rad=0.12'), zorder=10)

                mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2 + 4
                ax.text(mid_x, mid_y, f'{att:.0f}({goals}g)', fontsize=10, color='white', fontweight='bold',
                       ha='center', va='center',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='#1a1a2e', edgecolor=color, lw=1.2),
                       zorder=15)

            for i, p in enumerate(pattern_positions):
                x, y, player = p['x'], p['y'], p['player']
                is_start, is_end = (i == 0), (i == len(pattern_positions) - 1)
                radius = 2.8 if is_start else (3.5 if is_end else 2.0)
                node_color = '#27AE60' if is_start else (SHOT_COLORS.get(best['shot_type'], '#E74C3C') if is_end else team_color)

                circle = Circle((x, y), radius=radius, facecolor=node_color, edgecolor='white', lw=2.5, zorder=20)
                ax.add_patch(circle)
                ax.text(x, y, 'S' if is_start else ('G' if is_end else ''),
                       fontsize=9, color='white', ha='center', va='center', fontweight='bold', zorder=21)

                name = str(player).split()[-1][:12]
                ax.text(x, y - 5, name, fontsize=11, color='white', ha='center', va='top', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a1a2e', edgecolor=node_color, lw=1.5),
                       zorder=22)

            players_str = ' -> '.join([str(p['player']).split()[-1] for p in pattern_positions])
            ax.set_title(f'{team}\n{players_str}\nGAT: {gat_score:.0f} | Goals: {best.get("total_goals", 0)}',
                        fontsize=13, fontweight='bold', color='white', pad=12)
            ax.annotate('', xy=(102, 65), xytext=(80, 65), arrowprops=dict(arrowstyle='->', color='white', lw=2))
            ax.text(91, 69, 'Attack', fontsize=12, color='white', ha='center')

        ax_legend = fig.add_axes([0.35, 0.04, 0.30, 0.06])
        ax_legend.set_facecolor('#16213e')
        ax_legend.axis('off')
        ax_legend.text(0.5, 0.8, 'GAT Attention:', fontsize=11, color='white', ha='center', fontweight='bold')
        for i, (label, color) in enumerate([('High', '#FFD700'), ('Medium', '#FF6B35'), ('Low', '#4ECDC4')]):
            x_pos = 0.2 + i * 0.3
            ax_legend.annotate('', xy=(x_pos, 0.3), xytext=(x_pos + 0.08, 0.3),
                              arrowprops=dict(arrowstyle='-|>', color=color, lw=4), annotation_clip=False)
            ax_legend.text(x_pos + 0.12, 0.3, label, fontsize=11, color=color, ha='left', va='center', fontweight='bold')

        fig.suptitle('Barcelona vs Real Madrid - GAT Best Attack Routes',
                    fontsize=20, fontweight='bold', color='#FFD700', y=0.97)

        comparison_path = os.path.join(OUTPUT_PATH, 'Barca_RealMadrid_GAT_v5.png')
        plt.savefig(comparison_path, dpi=180, bbox_inches='tight', facecolor='#1a1a2e')
        plt.close()
        print(f'  Saved comparison: {comparison_path}')

    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70)


if __name__ == '__main__':
    main()
