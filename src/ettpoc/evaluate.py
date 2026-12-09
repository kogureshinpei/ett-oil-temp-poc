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
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
    }


def episode_recall(y_true_bin, alert) -> dict:
    """高温「エピソード」（連続して閾値を超えた区間）単位で、開始時刻を事前に警報できた割合。

    運用上は「高温になり始める瞬間を前もって知れたか」が重要なため、時間単位とは別に見る。
    """
    a = np.asarray(alert).astype(bool)
    starts = np.flatnonzero(episode_starts(y_true_bin))
    hit = int(a[starts].sum())
    return {
        "episodes": len(starts),
        "warned": hit,
        "episode_recall": hit / len(starts) if len(starts) else float("nan"),
    }


def calibration_table(y_true_bin, prob, bins=(0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001)):
    """「○○% と言ったとき、実際に何%超えたか」。"""
    import pandas as pd

    df = pd.DataFrame({"y": np.asarray(y_true_bin).astype(int), "p": prob})
    df["bin"] = pd.cut(df["p"], bins=list(bins), right=False)
    return (
        df.groupby("bin", observed=True)
        .agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
        .reset_index()
    )


def episode_starts(y_true_bin) -> np.ndarray:
    """連続して閾値を超えた区間の開始位置を True にした配列。"""
    y = np.asarray(y_true_bin).astype(bool)
    return y & ~np.r_[False, y[:-1]]


def block_bootstrap(block, num, den, n_boot=2000, seed=0, ci=0.95) -> dict:
    """まとまり（週など）単位で再抽出し、比率 sum(num)/sum(den) の推定値と区間を返す。

    高温は少数の熱波に固まるため、1時間・1日を独立に再抽出すると区間が狭くなりすぎる。
    差の区間が欲しいときは num にモデルと比較相手の差（num_a - num_b）を渡す（分母が共通のため）。
    """
    blocks, inv = np.unique(np.asarray(block), return_inverse=True)
    n_sum = np.bincount(inv, weights=np.asarray(num, dtype=float), minlength=len(blocks))
    d_sum = np.bincount(inv, weights=np.asarray(den, dtype=float), minlength=len(blocks))
    if d_sum.sum() == 0:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(blocks), size=(n_boot, len(blocks)))
    d = d_sum[idx].sum(axis=1)
    ratio = n_sum[idx].sum(axis=1)[d > 0] / d[d > 0]
    a = (1 - ci) / 2
    return {
        "est": n_sum.sum() / d_sum.sum(),
        "lo": float(np.quantile(ratio, a)),
        "hi": float(np.quantile(ratio, 1 - a)),
    }
