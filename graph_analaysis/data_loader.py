import os
from collections import Counter

import kagglehub
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


# Download dataset from kagglehub and return local path.
def download_data():
    path = kagglehub.dataset_download("secareanualin/football-events")
    print(f"数据集已下载至: {path}")
    return path


def _to_numeric(series, fill_value=0.0):
    return pd.to_numeric(series, errors="coerce").fillna(fill_value)


def _safe_ratio(a, b):
    return a / b if b != 0 else 0.0


def _encode_location(loc):
    """将 location 编码为区域特征 (1-19)
    1=进攻半场, 2=防守半场
    3,9,10,11,12=禁区相关区域
    4,5=边路
    15,16,17,18=远射/长传
    """
    if pd.isna(loc):
        return 0  # 未记录
    loc = int(loc)
    if loc == 1:
        return 1  # Attacking half
    elif loc == 2:
        return 2  # Defensive half
    elif loc in [3, 9, 10, 11, 12, 13, 14]:
        return 3  # Box area (禁区和禁区附近)
    elif loc in [4, 5]:
        return 4  # Wing (边路)
    elif loc in [6, 7, 8]:
        return 5  # Difficult angle (困难角度)
    else:
        return 6  # Long range / Outside box / Other


def _encode_bodypart(bp):
    """编码身体部位: 0=未知, 1=右脚, 2=左脚, 3=头"""
    if pd.isna(bp):
        return 0
    return int(bp)


def _encode_assist_method(am):
    """编码助攻方式: 0=无, 1=传球, 2=传中, 3=头球, 4=直塞"""
    if pd.isna(am):
        return 0
    return int(am)


def load_and_process_data(path, num_matches=None):
    events_path = os.path.join(path, "events.csv")
    ginf_path = os.path.join(path, "ginf.csv")

    events_df = pd.read_csv(events_path)
    ginf_df = pd.read_csv(ginf_path)

    # Normalize numeric columns used in feature engineering.
    for col in ["time", "event_type", "event_type2", "is_goal", "fast_break", "situation",
                "location", "bodypart", "assist_method", "shot_place", "shot_outcome", "side"]:
        if col in events_df.columns:
            events_df[col] = _to_numeric(events_df[col], fill_value=0.0)

    if num_matches:
        print(f"将处理 {num_matches} 场比赛。")
        selected_matches = ginf_df.head(num_matches)["id_odsp"].values
        events_df = events_df[events_df["id_odsp"].isin(selected_matches)]
        ginf_df = ginf_df[ginf_df["id_odsp"].isin(selected_matches)]
    else:
        selected_matches = ginf_df["id_odsp"].values

    dataset = []
    print("正在构建增强版比赛图特征...")

    for i, match_id in enumerate(selected_matches, start=1):
        match_events = events_df[events_df["id_odsp"] == match_id]
        if match_events.empty:
            continue

        match_rows = ginf_df[ginf_df["id_odsp"] == match_id]
        if match_rows.empty:
            continue
        match_info = match_rows.iloc[0]

        # Label: 0 home win, 1 away win, 2 draw
        if match_info["fthg"] > match_info["ftag"]:
            label = 0
        elif match_info["fthg"] < match_info["ftag"]:
            label = 1
        else:
            label = 2

        home_team_name = match_info["ht"]
        away_team_name = match_info["at"]

        home_events = match_events[match_events["event_team"] == home_team_name]
        away_events = match_events[match_events["event_team"] == away_team_name]

        # Keep matches with enough event signal on both teams.
        if len(home_events) < 12 or len(away_events) < 12:
            continue

        home_players = set(home_events["player"].dropna().unique())
        home_players.update(home_events["player2"].dropna().unique())
        away_players = set(away_events["player"].dropna().unique())
        away_players.update(away_events["player2"].dropna().unique())

        players = set()
        players.update(home_players)
        players.update(away_players)
        if not players:
            continue

        player_to_idx = {p: idx for idx, p in enumerate(players)}
        idx_to_player = {idx: p for p, idx in player_to_idx.items()}
        num_nodes = len(players)

        # Rich edge attributes: total interactions, 1H, 2H, shot-links, goal-links, spatial features.
        interaction_counts = Counter()

        def accumulate_team_edges(team_events):
            for _, event in team_events.iterrows():
                p1 = event.get("player")
                p2 = event.get("player2")
                if pd.isna(p1) or pd.isna(p2):
                    continue
                if p1 not in player_to_idx or p2 not in player_to_idx:
                    continue
                u, v = player_to_idx[p1], player_to_idx[p2]
                if u == v:
                    continue

                time_val = float(event.get("time", 0.0))
                event_type = int(event.get("event_type", 0.0))
                
                # 空间信息特征
                loc = _encode_location(event.get("location"))
                assist_method = _encode_assist_method(event.get("assist_method"))
                bodypart = _encode_bodypart(event.get("bodypart"))
                is_shot = 1.0 if event_type == 1 else 0.0
                is_key_pass = 1.0 if event.get("event_type2") == 12 else 0.0

                feats = np.array(
                    [
                        1.0,                              # 交互次数
                        1.0 if time_val <= 45 else 0.0,  # 上半场
                        1.0 if time_val > 45 else 0.0,   # 下半场
                        is_shot,                          # 射门相关
                        is_key_pass,                      # 关键传球
                        float(loc),                       # 位置区域 (编码后)
                        float(assist_method),             # 助攻方式
                        float(bodypart),                  # 身体部位
                    ],
                    dtype=np.float32,
                )

                interaction_counts[(u, v)] += feats
                interaction_counts[(v, u)] += feats

        accumulate_team_edges(home_events)
        accumulate_team_edges(away_events)

        if not interaction_counts:
            continue

        src, dst, edge_feats = [], [], []
        for (u, v), f in interaction_counts.items():
            src.append(u)
            dst.append(v)
            edge_feats.append(f)

        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(np.array(edge_feats), dtype=torch.float)
        # Column-wise normalization for edge features.
        col_max = edge_attr.max(dim=0).values
        edge_attr = edge_attr / (col_max + 1e-6)

        # Node features: player performance + match-phase dynamics + spatial features.
        node_features = []
        node_team = []

        home_events_time = home_events["time"].values
        away_events_time = away_events["time"].values

        for idx in range(num_nodes):
            p_name = idx_to_player[idx]
            is_away = 1 if p_name in away_players and p_name not in home_players else 0
            team_events = away_events if is_away == 1 else home_events

            p_events = team_events[team_events["player"] == p_name]
            p_as_p2 = team_events[team_events["player2"] == p_name]

            p_events_time = p_events["time"].values if len(p_events) > 0 else np.array([])
            p_as_p2_time = p_as_p2["time"].values if len(p_as_p2) > 0 else np.array([])

            # === 基础统计特征 ===
            f_total_involve = len(p_events) + len(p_as_p2)
            f_initiated = len(p_events)
            f_received = len(p_as_p2)
            f_shots = int((p_events["event_type"] == 1).sum())
            f_key_links = int((p_as_p2["event_type"] == 1).sum())
            f_set_piece = int(p_events["situation"].isin([2, 3, 4]).sum()) if "situation" in p_events.columns else 0
            f_fast_break = int((p_events["fast_break"] == 1).sum())
            f_first_half = int((p_events_time <= 45).sum() + (p_as_p2_time <= 45).sum())
            f_second_half = int((p_events_time > 45).sum() + (p_as_p2_time > 45).sum())
            f_momentum = float(f_second_half - f_first_half)
            
            # === 位置相关特征 (for better position inference) ===
            f_pass_ratio = f_initiated / max(f_total_involve, 1)
            f_shot_rate = f_shots / max(f_total_involve, 1)
            f_receive_ratio = f_received / max(f_total_involve, 1)
            f_activity_spread = min(f_first_half, f_second_half) / max(f_total_involve, 0.5)
            f_forward_zone = f_shots + f_key_links
            
            # === 空间信息特征 (新增) ===
            # 位置区域分布
            p_loc = p_events["location"].dropna() if len(p_events) > 0 else pd.Series()
            f_attacking_half = int((p_loc == 1).sum()) if len(p_loc) > 0 else 0
            f_defensive_half = int((p_loc == 2).sum()) if len(p_loc) > 0 else 0
            f_box_area = int(p_loc.isin([3, 9, 10, 11, 12, 13, 14]).sum()) if len(p_loc) > 0 else 0
            f_wing_area = int(p_loc.isin([4, 5]).sum()) if len(p_loc) > 0 else 0
            f_long_range = int(p_loc.isin([15, 16, 17, 18]).sum()) if len(p_loc) > 0 else 0
            
            # 位置区域占比
            total_loc = f_attacking_half + f_defensive_half + f_box_area + f_wing_area + f_long_range
            f_attacking_ratio = f_attacking_half / max(total_loc, 1)
            f_box_ratio = f_box_area / max(total_loc, 1)
            f_wing_ratio = f_wing_area / max(total_loc, 1)
            f_long_range_ratio = f_long_range / max(total_loc, 1)
            
            # 身体部位分布
            p_bp = p_events["bodypart"].dropna() if "bodypart" in p_events.columns else pd.Series()
            f_right_foot = int((p_bp == 1).sum()) if len(p_bp) > 0 else 0
            f_left_foot = int((p_bp == 2).sum()) if len(p_bp) > 0 else 0
            f_head = int((p_bp == 3).sum()) if len(p_bp) > 0 else 0
            f_head_ratio = f_head / max(len(p_bp), 1)
            
            # 助攻方式分布
            p_am = p_events["assist_method"].dropna() if "assist_method" in p_events.columns else pd.Series()
            p_am = p_am[p_am > 0]  # 排除0(无)
            f_pass_assist = int((p_am == 1).sum()) if len(p_am) > 0 else 0
            f_cross_assist = int((p_am == 2).sum()) if len(p_am) > 0 else 0
            f_through_ball = int((p_am == 4).sum()) if len(p_am) > 0 else 0
            f_ground_pass = f_pass_assist  # 地面传球
            f_aerial_pass = f_cross_assist + int((p_am == 3).sum())  # 空中传球
            
            # 射门质量特征
            p_shots = p_events[p_events["event_type"] == 1] if len(p_events) > 0 else pd.DataFrame()
            if len(p_shots) > 0 and "shot_place" in p_shots.columns:
                shot_places = p_shots["shot_place"].dropna()
                f_on_target = int((p_shots["shot_outcome"] == 1).sum()) if "shot_outcome" in p_shots.columns else 0
                f_big_chance = int(shot_places.isin([3, 5, 11]).sum())  # 正对球门
                f_difficult_shot = int(shot_places.isin([6, 7, 8, 10]).sum())  # 高难度
            else:
                f_on_target = 0
                f_big_chance = 0
                f_difficult_shot = 0
            
            # 位置推断特征 (综合)
            f_is_forward = f_box_ratio * 0.4 + f_shot_rate * 0.4 + f_long_range_ratio * 0.2
            f_is_winger = f_wing_ratio * 0.6 + f_cross_assist * 0.4
            f_is_defender = f_defensive_half / max(f_attacking_half + f_defensive_half, 1) if (f_attacking_half + f_defensive_half) > 0 else 0
            
            node_features.append(
                [
                    # --- 基础统计特征 ---
                    f_total_involve,
                    f_initiated,
                    f_received,
                    f_shots,
                    f_key_links,
                    f_set_piece,
                    f_fast_break,
                    f_first_half,
                    f_second_half,
                    f_momentum,
                    # --- 位置推断特征 ---
                    f_pass_ratio,
                    f_shot_rate,
                    f_receive_ratio,
                    f_activity_spread,
                    f_forward_zone,
                    # --- 空间信息: 位置区域 ---
                    f_attacking_half,
                    f_defensive_half,
                    f_box_area,
                    f_wing_area,
                    f_long_range,
                    f_attacking_ratio,
                    f_box_ratio,
                    f_wing_ratio,
                    f_long_range_ratio,
                    # --- 空间信息: 身体部位 ---
                    f_right_foot,
                    f_left_foot,
                    f_head,
                    f_head_ratio,
                    # --- 空间信息: 助攻方式 ---
                    f_pass_assist,
                    f_cross_assist,
                    f_through_ball,
                    f_ground_pass,
                    f_aerial_pass,
                    # --- 空间信息: 射门质量 ---
                    f_on_target,
                    f_big_chance,
                    f_difficult_shot,
                    # --- 综合位置推断 ---
                    f_is_forward,
                    f_is_winger,
                    f_is_defender,
                ]
            )
            node_team.append(is_away)

        x_base = torch.tensor(np.array(node_features), dtype=torch.float)

        # Per-graph min-max normalize node features.
        min_vals = x_base.min(dim=0).values
        max_vals = x_base.max(dim=0).values
        x_base = (x_base - min_vals) / (max_vals - min_vals + 1e-6)

        team_feat = torch.tensor(node_team, dtype=torch.float).view(-1, 1)
        x = torch.cat([x_base, team_feat], dim=1)

        # Graph-level match dynamics features (with spatial info)
        home_shots = int((home_events["event_type"] == 1).sum())
        away_shots = int((away_events["event_type"] == 1).sum())
        home_fast = int((home_events["fast_break"] == 1).sum())
        away_fast = int((away_events["fast_break"] == 1).sum())
        home_late = int((home_events_time >= 75).sum())
        away_late = int((away_events_time >= 75).sum())
        
        # 空间信息图级特征
        home_box_shots = int(home_events["location"].isin([3, 9, 10, 11, 12, 13, 14]).sum()) if "location" in home_events.columns else 0
        away_box_shots = int(away_events["location"].isin([3, 9, 10, 11, 12, 13, 14]).sum()) if "location" in away_events.columns else 0
        home_long_range = int(home_events["location"].isin([15, 16, 17, 18]).sum()) if "location" in home_events.columns else 0
        away_long_range = int(away_events["location"].isin([15, 16, 17, 18]).sum()) if "location" in away_events.columns else 0
        
        home_cross = int((home_events["assist_method"] == 2).sum()) if "assist_method" in home_events.columns else 0
        away_cross = int((away_events["assist_method"] == 2).sum()) if "assist_method" in away_events.columns else 0
        home_through = int((home_events["assist_method"] == 4).sum()) if "assist_method" in home_events.columns else 0
        away_through = int((away_events["assist_method"] == 4).sum()) if "assist_method" in away_events.columns else 0
        
        home_head = int((home_events["bodypart"] == 3).sum()) if "bodypart" in home_events.columns else 0
        away_head = int((away_events["bodypart"] == 3).sum()) if "bodypart" in away_events.columns else 0

        graph_feat = torch.tensor(
            [
                len(home_events),
                len(away_events),
                home_shots - away_shots,
                home_fast - away_fast,
                home_late - away_late,
                _safe_ratio(home_shots, len(home_events)),
                _safe_ratio(away_shots, len(away_events)),
                # 空间信息图级特征
                home_box_shots - away_box_shots,
                home_long_range - away_long_range,
                home_cross - away_cross,
                home_through - away_through,
                home_head - away_head,
                _safe_ratio(home_box_shots, home_shots) if home_shots > 0 else 0,
                _safe_ratio(away_box_shots, away_shots) if away_shots > 0 else 0,
            ],
            dtype=torch.float,
        )

        # Normalize graph features by max abs value for stability.
        graph_feat = graph_feat / (graph_feat.abs().max() + 1e-6)

        match_meta = {
            "match_id": match_id,
            "home_team": home_team_name,
            "away_team": away_team_name,
            "score": f"{match_info['fthg']}-{match_info['ftag']}",
            "league": match_info.get("league", ""),
            "season": match_info.get("season", ""),
            "date": match_info.get("date", ""),
        }

        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            graph_attr=graph_feat,
            y=torch.tensor([label], dtype=torch.long),
        )
        data.match_meta = match_meta
        data.idx_to_player = idx_to_player
        data.node_team = torch.tensor(node_team, dtype=torch.long)
        dataset.append(data)

        if i % 500 == 0:
            print(f"已处理 {i} 场比赛...")

    print(f"总共处理了 {len(dataset)} 个图数据。")
    return dataset

