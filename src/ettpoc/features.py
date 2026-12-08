"""特徴量と目的変数の作成。

原則: 時刻 t の特徴量は t 時点までに観測済みの値だけで作る（未来リーク禁止）。
例外は「予測対象時刻 t+h のカレンダー情報」で、これは事前に確定しているため使ってよい。

    過去 ──────────── t ────── t+h
    ラグ・移動統計 ───┘        └─ 目的変数 OT[t+h]、対象時刻の時/曜日/年内日
"""

import numpy as np
import pandas as pd

from ettpoc.data import LOAD_COLS, TARGET, artifact_hours

HORIZONS = [1, 24]  # 1時間後（即時対応） / 翌日（運用計画）。168h は対象外（CLAUDE.md §10）
OT_LAGS = [1, 2, 3, 6, 12, 24, 48, 168]
LOAD_LAGS = [1, 24]
MAX_LOOKBACK = 168 + 168  # 最大ラグ + 最大移動窓（分割ギャップの計算に使う）


def _cyclic(prefix: str, values: np.ndarray, period: float) -> dict:
    return {
        f"{prefix}_sin": np.sin(2 * np.pi * values / period),
        f"{prefix}_cos": np.cos(2 * np.pi * values / period),
    }


def make_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """時刻 t の行に、t までの情報から作った特徴量を並べる。"""
    ot = df[TARGET]
    feats: dict[str, pd.Series | np.ndarray] = {"OT_now": ot}
    for lag in OT_LAGS:
        feats[f"OT_lag{lag}"] = ot.shift(lag)
    for w in [24, 168]:
        feats[f"OT_mean{w}"] = ot.rolling(w).mean()
        feats[f"OT_max{w}"] = ot.rolling(w).max()
        feats[f"OT_min{w}"] = ot.rolling(w).min()
    feats["OT_diff1"] = ot.diff(1)
    feats["OT_diff24"] = ot.diff(24)
    for c in LOAD_COLS:
        feats[c] = df[c]
        for lag in LOAD_LAGS:
            feats[f"{c}_lag{lag}"] = df[c].shift(lag)
        feats[f"{c}_mean24"] = df[c].rolling(24).mean()

    # 予測対象時刻 t+h のカレンダー（事前に確定している情報）
    target_time = df.index + pd.Timedelta(hours=horizon)
    feats.update(_cyclic("tgt_hour", target_time.hour.to_numpy(), 24))
    feats.update(_cyclic("tgt_doy", target_time.day_of_year.to_numpy(), 365.25))
    feats["tgt_dow"] = target_time.day_of_week.to_numpy()
    return pd.DataFrame(feats, index=df.index)


def make_target(df: pd.DataFrame, horizon: int) -> pd.Series:
    """時刻 t の行に OT[t+h] を置く。"""
    return df[TARGET].shift(-horizon).rename(f"OT_t+{horizon}")


def make_xy(df: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    X = make_features(df, horizon)
    y = make_target(df, horizon)
    # 目的変数が「埋められた疑いのある日」に当たる行は学習にも評価にも使わない
    bad_target = artifact_hours(df).shift(-horizon, fill_value=True)
    ok = X.notna().all(axis=1) & y.notna() & ~bad_target
    return X[ok], y[ok]
