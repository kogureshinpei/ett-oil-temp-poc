"""設計判断の根拠: 「温度そのもの」を予測するか「今からの変化量」を予測するか。

ETTh1 は年によって温度水準が約 10℃ 下がっており（EDA）、水準を直接学習すると
過去の水準に引きずられる。変化量予測・相対特徴・季節特徴の有無を比較する。
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from ettpoc.data import load_ett
from ettpoc.features import HORIZONS, make_xy
from ettpoc.models.lgbm import PARAMS
from ettpoc.plots import save_table
from ettpoc.splits import rolling_folds, split

P = PARAMS | {"n_estimators": 300, "learning_rate": 0.05}
DOY = ["tgt_doy_sin", "tgt_doy_cos"]


def relative(X: pd.DataFrame) -> pd.DataFrame:
    """過去の温度を「今の温度との差」に変換する（水準に依存しない特徴）。"""
    X = X.copy()
    for c in X.columns:
        if c.startswith(("OT_lag", "OT_mean", "OT_max", "OT_min")):
            X[c] = X[c] - X["OT_now"]
    return X


def fit_predict(Xtr, ytr, Xte, delta: bool):
    target = ytr - Xtr["OT_now"] if delta else ytr
    p = lgb.LGBMRegressor(objective="l1", **P).fit(Xtr, target).predict(Xte)
    return Xte["OT_now"].to_numpy() + p if delta else p


rows = []
for n in ["ETTh1", "ETTh2"]:
    df = load_ett(n)
    for h in HORIZONS:
        X, y = make_xy(df, h)
        for f in rolling_folds(X.index, h):
            Xtr, ytr, Xte, yte = split(X, y, f)
            res = {
                "persistence": Xte["OT_now"].to_numpy(),
                "A_水準を予測": fit_predict(Xtr, ytr, Xte, delta=False),
                "B_変化量を予測": fit_predict(Xtr, ytr, Xte, delta=True),
                "C_変化量+季節特徴なし": fit_predict(
                    Xtr.drop(columns=DOY), ytr, Xte.drop(columns=DOY), delta=True
                ),
                "D_変化量+相対特徴+季節なし": fit_predict(
                    relative(Xtr).drop(columns=DOY),
                    ytr,
                    relative(Xte).drop(columns=DOY),
                    delta=True,
                ),
            }
            for k, p in res.items():
                rows.append(
                    {
                        "name": n,
                        "h": h,
                        "fold": f.name,
                        "variant": k,
                        "mae": float(np.mean(np.abs(yte.to_numpy() - p))),
                    }
                )

r = pd.DataFrame(rows)
save_table(r, "ablation_target_by_fold")
summary = r.groupby(["name", "h", "variant"])["mae"].mean().unstack().round(3)
save_table(summary, "ablation_target")
print(summary)
