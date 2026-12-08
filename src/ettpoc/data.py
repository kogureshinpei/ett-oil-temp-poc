"""ETT データの読み込みと検証。"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
LOAD_COLS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
TARGET = "OT"


def load_ett(name: str = "ETTh1", data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """CSV を読み、date を index にした DataFrame を返す。

    欠損・重複・非等間隔はサイレントに直さず例外で止める（後段の前提が崩れるため）。
    """
    df = pd.read_csv(Path(data_dir) / f"{name}.csv", parse_dates=["date"])
    missing = set(LOAD_COLS + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"{name}: 列が足りない {missing}")
    if df.isna().any().any():
        raise ValueError(f"{name}: 欠損値がある")
    if df["date"].duplicated().any():
        raise ValueError(f"{name}: 重複した時刻がある")
    steps = df["date"].diff().dropna().unique()
    if len(steps) != 1:
        raise ValueError(f"{name}: 時刻が等間隔でない {steps[:5]}")
    return df.set_index("date")[LOAD_COLS + [TARGET]].astype(float)


def artifact_hours(df: pd.DataFrame) -> pd.Series:
    """全列が 1 日中まったく同じ値の日（= 欠測を埋めた疑いが強い日）に属する時刻を True にする。

    ETTh1/ETTh2 とも、毎月 31 日（全 14 日）がこれに該当する（EDA で確認）。
    """
    day = df.index.normalize()
    constant = df.groupby(day).transform("nunique").eq(1).all(axis=1)
    return constant
