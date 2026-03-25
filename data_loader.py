"""
data_loader.py
--------------
Loads and preprocesses the Kaggle football event dataset.

Kaggle dataset used: "Football Events" by Mart Jürisoo
  https://www.kaggle.com/datasets/secareanualin/football-events

Expected CSV columns (events.csv):
  id_odsp, id_event, sort_order, time, text, event_type, event_type2,
  side, event_team, opponent, player, player2, player_in, player_out,
  shot_place, shot_outcome, is_goal, location, bodypart, assist_method,
  situation, fast_break

event_type == 1 corresponds to a pass event.

The module exposes:
  - download_dataset()           → download via kagglehub (auto-cached)
  - load_events(path)            → raw DataFrame
  - filter_passes(df)            → pass events only
  - build_team_match_samples(df) → list of (match_id, team, pass_df)

Kaggle 认证说明（kagglehub）
----------------------------
kagglehub 是 Kaggle 官方新 SDK，认证更简便：

方式 1 – 首次交互式登录（最简单）
  直接运行代码，kagglehub 会在终端提示输入用户名和 API token，
  输入一次后自动缓存，之后无需再次输入。

方式 2 – 环境变量（适合服务器/CI）
  set KAGGLE_USERNAME=your_username
  set KAGGLE_KEY=your_api_key

方式 3 – 已有 kaggle.json
  若 ~/.kaggle/kaggle.json 存在，kagglehub 会自动读取。

API token 获取地址：
  https://www.kaggle.com/settings → API → Create New Token

数据缓存位置：~/.cache/kagglehub/（重复调用不会重复下载）
"""

import os
import pandas as pd


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Kaggle dataset identifier
KAGGLE_DATASET   = "secareanualin/football-events"
# Primary file we need from the zip
EVENTS_FILENAME  = "events.csv"

# event_type value for a pass in the Kaggle "Football Events" dataset
PASS_EVENT_TYPE = 1

# Minimum number of pass events for a team-match sample to be kept
MIN_PASSES = 5


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def download_dataset() -> str:
    """
    Download the Kaggle Football Events dataset via kagglehub.

    kagglehub 自动管理本地缓存（~/.cache/kagglehub/）：
    - 首次调用：下载数据集并缓存。
    - 再次调用：直接返回缓存路径，不重复下载。
    - 认证：首次运行时交互式提示输入用户名和 API token，之后自动缓存；
            也可提前设置环境变量 KAGGLE_USERNAME / KAGGLE_KEY。

    Returns
    -------
    str
        Absolute path to ``events.csv``.

    Raises
    ------
    ImportError
        If the ``kagglehub`` package is not installed.
    """
    try:
        import kagglehub
    except ImportError as exc:
        raise ImportError(
            "The 'kagglehub' package is required.\n"
            "Install it with:  pip install kagglehub"
        ) from exc

    print(f"  [data_loader] 正在获取数据集 '{KAGGLE_DATASET}' (kagglehub 自动缓存) …")
    # kagglehub.dataset_download 返回数据集根目录，已自动解压
    dataset_dir = kagglehub.dataset_download(KAGGLE_DATASET)
    print(f"  [data_loader] 数据集目录: {dataset_dir}")

    target = os.path.join(dataset_dir, EVENTS_FILENAME)
    if not os.path.isfile(target):
        raise FileNotFoundError(
            f"'{EVENTS_FILENAME}' not found in '{dataset_dir}'.\n"
            "Please verify the dataset contents on Kaggle."
        )

    print(f"  [data_loader] events.csv 路径: {target}")
    return target


def load_events(path: str) -> pd.DataFrame:
    """
    Load the raw events CSV file.

    Parameters
    ----------
    path : str
        Filesystem path to events.csv (or equivalent).

    Returns
    -------
    pd.DataFrame
        Raw event records.
    """
    df = pd.read_csv(path, low_memory=False)
    _validate_columns(df)
    return df


def filter_passes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only pass events and drop records with missing passer or recipient.

    Parameters
    ----------
    df : pd.DataFrame
        Raw event DataFrame (output of load_events).

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame containing only valid pass rows.
    """
    passes = df[df["event_type"] == PASS_EVENT_TYPE].copy()

    # player  = the player who made the pass
    # player2 = the recipient of the pass
    passes = passes.dropna(subset=["player", "player2"])
    passes = passes[passes["player"].str.strip() != ""]
    passes = passes[passes["player2"].str.strip() != ""]

    passes.reset_index(drop=True, inplace=True)
    return passes


def build_team_match_samples(df: pd.DataFrame) -> list:
    """
    Group pass events by (match_id, team) to create individual team-match
    samples.

    Each sample represents "one team's passing behaviour during one match"
    and is the fundamental unit used throughout the rest of the pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Filtered pass DataFrame (output of filter_passes).

    Returns
    -------
    list of dict
        Each element has keys:
          - "match_id"  : str, the Kaggle match identifier (id_odsp)
          - "team"      : str, team name
          - "passes"    : pd.DataFrame, pass rows for this sample
    """
    samples = []
    grouped = df.groupby(["id_odsp", "event_team"])

    for (match_id, team), group in grouped:
        if len(group) < MIN_PASSES:
            # Too few passes to construct a meaningful network – skip.
            continue
        samples.append(
            {
                "match_id": match_id,
                "team": team,
                "passes": group.reset_index(drop=True),
            }
        )

    return samples


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_columns(df: pd.DataFrame) -> None:
    """Raise ValueError if required columns are absent."""
    required = {
        "id_odsp", "event_type", "event_team",
        "player", "player2",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"events.csv is missing required columns: {missing}\n"
            "Please check that you are using the correct dataset file."
        )
