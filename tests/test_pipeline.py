import numpy as np
import pandas as pd
import pytest

from ettpoc.data import LOAD_COLS, load_ett
from ettpoc.evaluate import alert_metrics, episode_recall, mae, rmse
from ettpoc.features import HORIZONS, make_features, make_target, make_xy
from ettpoc.models.baselines import seasonal_naive
from ettpoc.splits import rolling_folds, split


@pytest.fixture(scope="module")
def df():
    return load_ett("ETTh1").iloc[:3000]


def test_load_rejects_bad_data(tmp_path):
    raw = load_ett("ETTh1").iloc[:50].reset_index()
    raw.loc[10, "OT"] = np.nan
    raw.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="欠損"):
        load_ett("bad", data_dir=tmp_path)
    raw = load_ett("ETTh1").iloc[:50].reset_index().drop(index=20)
    raw.to_csv(tmp_path / "gap.csv", index=False)
    with pytest.raises(ValueError, match="等間隔"):
        load_ett("gap", data_dir=tmp_path)


@pytest.mark.parametrize("h", HORIZONS)
def test_features_do_not_use_future(df, h):
    """CRITICAL: t より未来の値を書き換えても、t までの特徴量は変わらない。"""
    t = 2000
    base = make_features(df, h).iloc[: t + 1]
    tampered = df.copy()
    tampered.iloc[t + 1 :, :] = 999.0
    after = make_features(tampered, h).iloc[: t + 1]
    pd.testing.assert_frame_equal(base, after)


@pytest.mark.parametrize("h", HORIZONS)
def test_target_alignment(df, h):
    """CRITICAL: 行 t の目的変数は OT[t+h]（off-by-one が無い）。"""
    y = make_target(df, h)
    assert y.iloc[100] == df["OT"].iloc[100 + h]


@pytest.mark.parametrize("h", HORIZONS)
def test_folds_are_ordered_and_gapped(h):
    """CRITICAL: 学習の目的変数の時刻がテスト開始より前に収まり、期間が重ならない。"""
    full = load_ett("ETTh1")
    X, y = make_xy(full, h)
    for fold in rolling_folds(X.index, h):
        Xtr, _ytr, Xte, _yte = split(X, y, fold)
        assert len(Xtr) > 0 and len(Xte) > 0
        assert Xtr.index.max() + pd.Timedelta(hours=h) < Xte.index.min()


def test_seasonal_naive_uses_past_only(df):
    X, _ = make_xy(df, 1)
    pred = seasonal_naive(df["OT"], X.index, 1)
    # 対象 t+1 の 24h 前 = t-23
    t = X.index[50]
    assert pred[50] == df["OT"].loc[t - pd.Timedelta(hours=23)]


def test_metrics_hand_computed():
    assert mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    m = alert_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["precision"], m["recall"]) == (0.5, 0.5)
    e = episode_recall([0, 1, 1, 0, 1, 0], [0, 1, 0, 0, 0, 0])
    assert (e["episodes"], e["warned"]) == (2, 1)


def test_load_columns(df):
    assert list(df.columns) == LOAD_COLS + ["OT"]


def test_artifact_days_excluded_from_targets():
    full = load_ett("ETTh1")
    for h in HORIZONS:
        _, y = make_xy(full, h)
        target_time = y.index + pd.Timedelta(hours=h)
        assert (target_time.day != 31).all()


def test_daily_target_and_no_leak():
    """翌日判定: 行 D 18:00 の目的変数は D+1 日に閾値超えがあるか。学習と評価が時間で重ならない。"""
    from ettpoc.daily import ISSUE_HOUR, MAX_LEAD_H, make_daily_xy

    full = load_ett("ETTh2")
    thr = 40.0
    X, y = make_daily_xy(full, thr)
    assert (X.index.hour == ISSUE_HOUR).all()
    t = X.index[200]
    nxt = full.loc[t.normalize() + pd.Timedelta(days=1) :].iloc[:24]
    assert y.loc[t] == int((nxt["OT"] > thr).any())
    for fold in rolling_folds(X.index, MAX_LEAD_H):
        Xtr, _, Xte, _ = split(X, y, fold)
        last_target_hour = Xtr.index.max() + pd.Timedelta(hours=MAX_LEAD_H)
        assert last_target_hour < Xte.index.min() + pd.Timedelta(hours=24 - ISSUE_HOUR)
