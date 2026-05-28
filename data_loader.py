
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
