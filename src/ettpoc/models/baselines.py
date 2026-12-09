"""比較基準（これを超えなければモデルに価値はない）。"""

import numpy as np
import pandas as pd


def persistence(X: pd.DataFrame) -> np.ndarray:
    """「今の温度がそのまま続く」予測。現行の閾値監視の考え方に相当。"""
    return X["OT_now"].to_numpy()


def seasonal_naive(ot: pd.Series, index: pd.DatetimeIndex, horizon: int) -> np.ndarray:
    """「予測対象 t+h の 1 周期前（h<=24 は 1 日前、h=168 は 1 週間前）と同じ」予測。

    周期を P とすると OT[t+h-P] は t 時点で観測済み（h <= P のため）。
    """
    period = 24 if horizon <= 24 else 168
    return ot.shift(period - horizon).loc[index].to_numpy()


def climatology_prob(
    y_train: pd.Series,
    train_index: pd.DatetimeIndex,
    test_index: pd.DatetimeIndex,
    horizon: int,
    threshold: float,
) -> np.ndarray:
    """「過去の同じ月・同じ時刻に閾値を超えた割合」を確率とする（経験則の定量版）。"""
    t_tr = train_index + pd.Timedelta(hours=horizon)
    t_te = test_index + pd.Timedelta(hours=horizon)
    exceed = pd.Series((y_train.to_numpy() > threshold).astype(float))
    table = exceed.groupby([t_tr.month, t_tr.hour]).mean()
    keys = list(zip(t_te.month, t_te.hour))
    base = exceed.mean()
    return np.array([table.get(k, base) for k in keys])
