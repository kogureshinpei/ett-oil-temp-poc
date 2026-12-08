"""全実験を実行して outputs/ を再生成する。 uv run python scripts/run_all.py [--smoke]

    for 変圧器 in ETTh1, ETTh2:
      for h in 1, 24, 168:
        for fold in ローリング 6 期間（2 ヶ月ずつ）:
          回帰: LightGBM vs persistence / seasonal-naive  → MAE(℃)
          確率: LightGBM 分類 vs 現行閾値監視 / 気候値     → Brier, PR-AUC, 警報の適合率・再現率
    + SHAP（LightGBM の寄与度）/ 変圧器間の汎化（片方で学習→もう片方で評価）
"""

import argparse

import numpy as np
import pandas as pd

from ettpoc import evaluate as ev
from ettpoc.data import load_ett
from ettpoc.features import HORIZONS, make_xy
from ettpoc.models import baselines as bl
from ettpoc.models import lgbm
from ettpoc.plots import COLORS, plt, save, save_table
from ettpoc.splits import FIRST_YEAR_END, rolling_folds, split

ALERT_P = 0.5  # 確率がこれ以上なら警報

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true", help="1 fold・1 ホライズンで動作確認だけする")
args = parser.parse_args()
names = ["ETTh1", "ETTh2"]
horizons = [24] if args.smoke else HORIZONS

data = {n: load_ett(n) for n in names}
thr = {n: d.loc[:FIRST_YEAR_END, "OT"].quantile(0.95) for n, d in data.items()}

reg_rows, prob_rows, preds = [], [], []
for n in names:
    df = data[n]
    for h in horizons:
        X, y = make_xy(df, h)
        folds = rolling_folds(X.index, h)
        folds = folds[-1:] if args.smoke else folds
        for f in folds:
            Xtr, ytr, Xte, yte = split(X, y, f)
            reg = lgbm.fit_regressor(Xtr, ytr)
            p_reg = reg.predict(Xte)
            p_pers = bl.persistence(Xte)
            p_snaive = bl.seasonal_naive(df["OT"], Xte.index, h)
            for model, p in [("LightGBM", p_reg), ("persistence", p_pers),
                             ("seasonal_naive", p_snaive)]:
                reg_rows.append({"name": n, "h": h, "fold": f.name, "model": model,
                                 "mae": ev.mae(yte, p), "rmse": ev.rmse(yte, p)})

            ybin = (yte > thr[n]).to_numpy()
            clf = lgbm.fit_classifier(Xtr, ytr, thr[n])
            prob = {
                "LightGBM": lgbm.predict_proba(clf, Xte),
                "現行閾値監視": (Xte["OT_now"] > thr[n]).astype(float).to_numpy(),
                "気候値（月×時刻の過去頻度）": bl.climatology_prob(ytr, Xtr.index, Xte.index, h,
                                                     thr[n]),
            }
            for model, p in prob.items():
                row = {"name": n, "h": h, "fold": f.name, "model": model}
                row |= ev.prob_metrics(ybin, p)
                row |= ev.alert_metrics(ybin, p >= ALERT_P)
                row |= ev.episode_recall(ybin, p >= ALERT_P)
                prob_rows.append(row)
            preds.append(pd.DataFrame({"name": n, "h": h, "fold": f.name, "y": yte.to_numpy(),
                                       "pred": p_reg, "persistence": p_pers,
                                       "prob": prob["LightGBM"], "exceed": ybin},
                                      index=Xte.index))

reg = pd.DataFrame(reg_rows)
prob = pd.DataFrame(prob_rows)
pred = pd.concat(preds)
pred.index.name = "t"
save_table(reg, "reg_by_fold")
save_table(prob, "prob_by_fold")
save_table(pred[pred.h == 24], "pred_h24")

# --- 集計（全 fold をまとめた値）---
reg_sum = reg.groupby(["name", "h", "model"])["mae"].mean().unstack("model").round(2)
save_table(reg_sum, "summary_mae")
print("\n[MAE ℃（6 期間の平均）]\n", reg_sum)

pooled = []
for (n, h), g in pred.groupby(["name", "h"]):
    yb = g["exceed"].to_numpy()
    for model, p in [("LightGBM", g["prob"].to_numpy()),
                     ("現行閾値監視", (g["persistence"] > thr[n]).astype(float).to_numpy())]:
        pooled.append({"name": n, "h": h, "model": model, **ev.prob_metrics(yb, p),
                       **ev.alert_metrics(yb, p >= ALERT_P), **ev.episode_recall(yb, p >= ALERT_P)})
pooled = pd.DataFrame(pooled).set_index(["name", "h", "model"])
save_table(pooled.round(3), "summary_alert")
print("\n[警報（全期間まとめ, 確率>=0.5 で警報）]\n",
      pooled[["n_pos", "pr_auc", "brier", "precision", "recall", "episodes", "episode_recall"]]
      .round(2))

if args.smoke:
    raise SystemExit(0)

# --- 図: ホライズン別 MAE ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
for ax, n in zip(axes, names):
    s = reg_sum.loc[n]
    x = np.arange(len(s))
    for i, (m, c) in enumerate([("persistence", "#9AA5B1"), ("seasonal_naive", "#C9D1D9"),
                                ("LightGBM", COLORS["model"])]):
        ax.bar(x + (i - 1) * 0.27, s[m], width=0.27, color=c, label=m)
    ax.set(xticks=x, xticklabels=[f"{h}h先" for h in s.index], ylabel="MAE（℃）",
           title=f"{n}: 予測誤差（小さいほど良い）")
    ax.legend(fontsize=9)
save(fig, "model_01_mae_by_horizon")

# --- 図: 季節（fold）別 MAE, h=24 ---
fig, ax = plt.subplots(figsize=(10, 4))
for n in names:
    g = reg[(reg.name == n) & (reg.h == 24)].pivot(index="fold", columns="model", values="mae")
    ax.plot(g.index, g["LightGBM"], "o-", color=COLORS[n], label=f"{n} LightGBM")
    ax.plot(g.index, g["persistence"], "o--", color=COLORS[n], alpha=0.4,
            label=f"{n} persistence")
ax.set(title="24時間先予測の誤差：評価期間（開始月）別", ylabel="MAE（℃）", xlabel="評価期間の開始月")
ax.legend(fontsize=9)
save(fig, "model_02_mae_by_season")

# --- 図: 24h 先予測の実例（ETTh2 の夏） ---
g = pred[(pred.name == "ETTh2") & (pred.h == 24)].loc["2017-07-10":"2017-07-31"]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
idx = g.index + pd.Timedelta(hours=24)  # 予測対象の時刻で描く
a1.plot(idx, g["y"], color="black", lw=1, label="実測")
a1.plot(idx, g["pred"], color=COLORS["model"], lw=1, label="24時間前の予測（LightGBM）")
a1.axhline(thr["ETTh2"], color=COLORS["threshold"], ls="--", label="閾値")
a1.set(ylabel="℃", title="ETTh2: 24時間前に出した予測と実測（2017年7月）")
a1.legend(fontsize=9)
a2.fill_between(idx, g["prob"] * 100, color=COLORS["threshold"], alpha=0.4)
a2.axhline(ALERT_P * 100, color="gray", ls=":")
a2.set(ylabel="超過確率 %", ylim=(0, 100))
save(fig, "model_03_example_h24")

# --- 図: 確率の信頼性（言った確率 vs 実際） ---
fig, ax = plt.subplots(figsize=(5, 5))
for h, c in zip(HORIZONS, ["#2E5EAA", "#D9822B", "#6BAF5B"]):
    g = pred[(pred.name == "ETTh2") & (pred.h == h)]
    cal = ev.calibration_table(g["exceed"], g["prob"])
    save_table(cal, f"calibration_ETTh2_h{h}")
    ax.plot(cal["predicted"] * 100, cal["observed"] * 100, "o-", color=c, label=f"{h}h先")
ax.plot([0, 100], [0, 100], color="gray", ls=":")
ax.set(xlabel="モデルが出した超過確率 %", ylabel="実際に超えた割合 %",
       title="ETTh2: 「○○%」は信用できるか", xlim=(0, 100), ylim=(0, 100))
ax.legend()
save(fig, "model_04_calibration")

# --- 図: 警報の当たり方（適合率-再現率）。現行閾値監視は 1 点 ---
from sklearn.metrics import precision_recall_curve

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
op_rows = []
for ax, h in zip(axes, HORIZONS):
    g = pred[(pred.name == "ETTh2") & (pred.h == h)]
    prec, rec, cut = precision_recall_curve(g["exceed"], g["prob"])
    ax.plot(rec * 100, prec * 100, color=COLORS["model"], label="LightGBM（確率の閾値を変化）")
    base = ev.alert_metrics(g["exceed"], g["persistence"] > thr["ETTh2"])
    ax.scatter(base["recall"] * 100, base["precision"] * 100, s=80, color=COLORS["threshold"],
               zorder=3, label="現行閾値監視（今が閾値超え→警報）")
    # 同じ適合率（誤報の割合）で比べたときの再現率
    ok = prec[:-1] >= base["precision"]
    best = rec[:-1][ok].max() if ok.any() else float("nan")
    op_rows.append({"h": h, "base_precision": base["precision"], "base_recall": base["recall"],
                    "model_recall_at_same_precision": best})
    ax.set(xlabel="再現率 %（高温時間のうち事前に警報できた割合）",
           ylabel="適合率 %（警報のうち当たった割合）", title=f"ETTh2: {h}時間前の警報",
           xlim=(0, 100), ylim=(0, 100))
    ax.legend(fontsize=8, loc="lower left")
save(fig, "model_06_pr_curves")
op = pd.DataFrame(op_rows).set_index("h")
save_table(op.round(3), "alert_same_precision")
print("\n[同じ適合率での再現率比較 ETTh2]\n", op.round(2))

# --- SHAP（LightGBM 組込みの寄与度計算）: ETTh2, h=24, 最終 fold ---
shap_rows = []
for n in names:
    for h in HORIZONS:
        X, y = make_xy(data[n], h)
        f = rolling_folds(X.index, h)[-1]
        Xtr, ytr, Xte, _ = split(X, y, f)
        imp = lgbm.fit_regressor(Xtr, ytr).contributions(Xte).abs().mean()
        shap_rows.append(imp.rename(f"{n}_h{h}"))
shap_tab = pd.concat(shap_rows, axis=1)
save_table(shap_tab.round(3), "shap_importance")


def group(col: str) -> str:
    if col.startswith("OT"):
        return "過去のオイル温度"
    if col.startswith(("tgt_hour", "tgt_dow")):
        return "時刻・曜日"
    return "負荷"


grp = shap_tab.groupby(group).sum()
grp = grp / grp.sum()
save_table(grp.round(3), "shap_group_share")
print("\n[SHAP 寄与の割合]\n", grp.round(2))
fig, ax = plt.subplots(figsize=(10, 4))
(grp.T * 100).plot.barh(stacked=True, ax=ax,
                        color=["#2E5EAA", "#D9822B", "#6BAF5B"])
ax.set(xlabel="予測への寄与の割合 %（SHAP 絶対値の平均）", title="予測は何を手がかりにしているか")
ax.legend(fontsize=9, loc="lower right")
save(fig, "model_05_shap_groups")

# --- 変圧器間の汎化: 片方で学習 → もう片方で評価（最終 fold, MAE）---
gen_rows = []
for src in names:
    for tgt in names:
        for h in HORIZONS:
            Xs, ys = make_xy(data[src], h)
            Xt, yt = make_xy(data[tgt], h)
            f = rolling_folds(Xt.index, h)[-1]
            Xtr, ytr, _, _ = split(Xs, ys, f)
            _, _, Xte, yte = split(Xt, yt, f)
            p = lgbm.fit_regressor(Xtr, ytr).predict(Xte)
            gen_rows.append({"train": src, "test": tgt, "h": h, "mae": ev.mae(yte, p),
                             "persistence_mae": ev.mae(yte, bl.persistence(Xte))})
gen = pd.DataFrame(gen_rows)
save_table(gen.round(3), "generalization")
print("\n[変圧器間の汎化 MAE ℃（2018-05〜06 で評価）]\n",
      gen.pivot_table(index=["test", "h"], columns="train", values="mae").round(2))
print("\n閾値:", {k: round(v, 2) for k, v in thr.items()})
