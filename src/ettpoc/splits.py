"""時系列の分割（ローリングオリジン, expanding window）。

テスト期間を 2 ヶ月ずつずらし、それより前の全期間で学習する。
学習の最後の行の目的変数 OT[t+h] がテスト期間に入らないよう、horizon 分のギャップを空ける。

    |=========== train ===========|-gap-|== test (2ヶ月) ==|
"""

from dataclasses import dataclass

import pandas as pd

# 最初の 1 年（2016-07〜2017-06）は必ず学習に含め、以降を 2 ヶ月ずつ評価する
TEST_STARTS = ["2017-07-01", "2017-09-01", "2017-11-01", "2018-01-01", "2018-03-01", "2018-05-01"]
FIRST_YEAR_END = "2017-06-30 23:00"


@dataclass(frozen=True)
class Fold:
    name: str
    train_end: pd.Timestamp  # この時刻まで（含む）を学習に使う
    test_start: pd.Timestamp
    test_end: pd.Timestamp  # この時刻まで（含む）


def rolling_folds(index: pd.DatetimeIndex, horizon: int) -> list[Fold]:
    folds = []
    starts = [pd.Timestamp(s) for s in TEST_STARTS]
    for i, start in enumerate(starts):
        end = starts[i + 1] - pd.Timedelta(hours=1) if i + 1 < len(starts) else index.max()
        train_end = start - pd.Timedelta(hours=horizon + 1)
        folds.append(Fold(start.strftime("%Y-%m"), train_end, start, min(end, index.max())))
    return folds


def split(X: pd.DataFrame, y: pd.Series, fold: Fold):
    tr = X.index <= fold.train_end
    te = (X.index >= fold.test_start) & (X.index <= fold.test_end)
    return X[tr], y[tr], X[te], y[te]
