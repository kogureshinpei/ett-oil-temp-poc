"""LightGBM（ホライズンごとに別モデル = direct 戦略）。

- 回帰: 「今からの変化量」OT[t+h] - OT[t] を予測し、OT[t] に足して温度に戻す
- 分類: OT[t+h] > 閾値 となる確率を予測 →「超える可能性 ○○%」

特徴量は過去の温度を「今との差」に変換し、季節（年内日）は使わない。
ETTh1 は年ごとに温度水準が変わっており、水準や季節を覚えると外れるため
（根拠: scripts/ablation_target.py → outputs/tables/ablation_target.csv）。
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

SEED = 42
PARAMS = {
    "n_estimators": 600,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": SEED,
    "verbose": -1,
    "n_jobs": 4,
}
DROP = ["tgt_doy_sin", "tgt_doy_cos"]


def prepare(X: pd.DataFrame) -> pd.DataFrame:
    X = X.drop(columns=DROP).copy()
    for c in X.columns:
        if c.startswith(("OT_lag", "OT_mean", "OT_max", "OT_min")):
            X[c] = X[c] - X["OT_now"]
    return X


class DeltaRegressor:
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DeltaRegressor":
        self.model = lgb.LGBMRegressor(objective="l1", **PARAMS).fit(prepare(X), y - X["OT_now"])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["OT_now"].to_numpy() + self.model.predict(prepare(X))

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP 値（LightGBM 組込み）。変化量に対する各特徴の寄与。"""
        Xp = prepare(X)
        return pd.DataFrame(
            self.model.predict(Xp, pred_contrib=True)[:, :-1], index=X.index, columns=Xp.columns
        )


def fit_regressor(X: pd.DataFrame, y: pd.Series) -> DeltaRegressor:
    return DeltaRegressor().fit(X, y)


class ExceedanceClassifier:
    """閾値超過の確率を出す分類器。

    確率の補正（Platt scaling）も試したが採用しない: 学習データに夏が 1 回（2016 年）しか無く、
    補正用データに夏が含まれないと夏の確率を過小に潰す（24h の PR-AUC 0.75→0.35）。
    確率は「順位付けの良い目安」として使い、警報基準は用途別に置く（scripts/run_all.py の CUTOFF）。
    """

    def __init__(self, params: dict | None = None, use_prepare: bool = True):
        self.params = params or PARAMS
        self.use_prepare = use_prepare

    def _x(self, X):
        return prepare(X) if self.use_prepare else X

    def fit(self, X: pd.DataFrame, labels: pd.Series) -> "ExceedanceClassifier":
        labels = labels.astype(int)
        self.const = None if labels.nunique() == 2 else float(labels.iloc[0])
        if self.const is None:
            self.model = lgb.LGBMClassifier(**self.params).fit(self._x(X), labels)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.const is not None:
            return np.full(len(X), self.const)
        return self.model.predict_proba(self._x(X))[:, 1]
