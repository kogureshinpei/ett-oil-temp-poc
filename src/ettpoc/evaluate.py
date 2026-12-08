"""評価指標。すべて元スケール（℃）で計算する。"""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def prob_metrics(y_true_bin, prob) -> dict:
    y = np.asarray(y_true_bin).astype(int)
    prob = np.asarray(prob, dtype=float)
    out = {"brier": float(brier_score_loss(y, prob)), "n_pos": int(y.sum())}
    out["pr_auc"] = float(average_precision_score(y, prob)) if y.sum() > 0 else float("nan")
    return out


def alert_metrics(y_true_bin, alert) -> dict:
    """1 時間単位の警報評価。precision = 警報が当たった割合、recall = 高温時間を事前に警報できた割合。"""
    y = np.asarray(y_true_bin).astype(bool)
    a = np.asarray(alert).astype(bool)
    tp, fp, fn = int((y & a).sum()), int((~y & a).sum()), int((y & ~a).sum())
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
    }


def episode_recall(y_true_bin, alert) -> dict:
    """高温「エピソード」（連続して閾値を超えた区間）単位で、開始時刻を事前に警報できた割合。

    運用上は「高温になり始める瞬間を前もって知れたか」が重要なため、時間単位とは別に見る。
    """
    y = np.asarray(y_true_bin).astype(bool)
    a = np.asarray(alert).astype(bool)
    starts = np.flatnonzero(y & ~np.r_[False, y[:-1]])
    hit = int(a[starts].sum())
    return {"episodes": len(starts), "warned": hit,
            "episode_recall": hit / len(starts) if len(starts) else float("nan")}


def calibration_table(y_true_bin, prob, bins=(0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001)):
    """「○○% と言ったとき、実際に何%超えたか」。"""
    import pandas as pd

    df = pd.DataFrame({"y": np.asarray(y_true_bin).astype(int), "p": prob})
    df["bin"] = pd.cut(df["p"], bins=list(bins), right=False)
    return df.groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"),
                                                observed=("y", "mean")).reset_index()
