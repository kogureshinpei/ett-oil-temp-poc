"""日単位の判定「明日は高温になる日か」。翌日の運用計画（負荷配分・人員・作業延期）向け。

    D 日 18:00（当日のピーク 15〜17 時の後）に判定を出す
    |---- D 日 ----|18:00 判定|---- D+1 日 0:00〜23:00 ----|
                               └─ 1 時間でも閾値を超えれば「高温日」
"""

import pandas as pd

from ettpoc.data import TARGET, artifact_hours
from ettpoc.features import make_features
from ettpoc.models.lgbm import prepare

ISSUE_HOUR = 18
MAX_LEAD_H = 24 - ISSUE_HOUR + 23  # 判定時刻から翌日 23 時まで = 29 時間（分割のギャップに使う）


def make_daily_xy(df: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.Series]:
    """行 = D 日 18:00。X は 18:00 時点までの情報、y は D+1 日に閾値超えがあるか。"""
    feats = make_features(df, horizon=21)  # 対象時刻のカレンダーは翌日 15 時（ピーク帯）
    X = prepare(feats)
    # 閾値との比較には絶対水準が要るため、直近の最高温度は絶対値でも持たせる
    X["OT_max24_abs"] = feats["OT_max24"]
    X["OT_max168_abs"] = feats["OT_max168"]
    X = X[X.index.hour == ISSUE_HOUR]

    day = df.index.normalize()
    daily_hot = (df[TARGET] > threshold).groupby(day).any()
    daily_bad = artifact_hours(df).groupby(day).any()
    next_day = X.index.normalize() + pd.Timedelta(days=1)
    y = pd.Series(daily_hot.reindex(next_day).to_numpy(), index=X.index, name="hot_next_day")
    bad = daily_bad.reindex(next_day).fillna(True).to_numpy().astype(bool)
    ok = X.notna().all(axis=1).to_numpy() & y.notna().to_numpy() & ~bad
    return X[ok], y[ok].astype(int)
