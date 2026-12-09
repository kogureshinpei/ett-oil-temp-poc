"""全実験を実行して outputs/ を再生成する。 uv run python scripts/run_all.py [--smoke]

用途ごとに 2 つの警報を評価する（現場の対処が違うため）:
  [即時対応] 1 時間後の高温を予告  → 冷却の前倒し・負荷の切替・現場確認
  [翌日計画] 明日が高温日かを前日 18 時に判定 → 負荷配分計画・人員手配・作業延期
加えて 24 時間後の温度（1 時間単位）の予測精度も示す。

    for 変圧器 in ETTh1, ETTh2:
      for fold in ローリング 6 期間（2 ヶ月ずつ）:
        1h / 24h: 温度の回帰（LightGBM vs persistence 等） + 超過確率
        日単位  : 明日高温日かの確率 vs 「今日高温なら明日も」
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from ettpoc import evaluate as ev
from ettpoc.daily import MAX_LEAD_H, make_daily_xy
from ettpoc.data import load_ett
from ettpoc.features import HORIZONS, make_xy
from ettpoc.models import baselines as bl
from ettpoc.models import lgbm
from ettpoc.plots import COLORS, plt, save, save_table
from ettpoc.splits import FIRST_YEAR_END, rolling_folds, split

# 警報を出す確率の基準。見逃しと誤報の損失比から決める（仮定。CLAUDE.md §6）:
#   基準 = 誤報の損失 / (誤報の損失 + 見逃しの損失)
#   1h  : 見逃し 9 : 誤報 1（誤報してもファンを早く回す程度）→ 0.10
#   翌日: 見逃し 3 : 誤報 1（誤報すると人員・作業調整が無駄になる）→ 0.25
CUTOFF = {"1h": 0.10, "24h": 0.25, "翌日": 0.25}
RULE_MARGIN = 2.0  # 単純ルール②の「閾値の何℃手前で警報を出すか」
RULES = {"rule_trend": "単純ルール（上昇の延長）", "rule_2stage": "単純ルール（閾値−2℃かつ上昇中）"}
DAILY_PARAMS = lgbm.PARAMS | {"n_estimators": 300, "num_leaves": 7, "min_child_samples": 10}

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true", help="最終 fold のみで動作確認")
args = parser.parse_args()
names = ["ETTh1", "ETTh2"]
data = {n: load_ett(n) for n in names}
thr = {n: d.loc[:FIRST_YEAR_END, "OT"].quantile(0.95) for n, d in data.items()}


def pick(folds):
    return folds[-1:] if args.smoke else folds


# ================= 1 時間単位（1h / 24h） =================
reg_rows, preds = [], []
for n in names:
    df = data[n]
    for h in HORIZONS:
        X, y = make_xy(df, h)
        for f in pick(rolling_folds(X.index, h)):
            Xtr, ytr, Xte, yte = split(X, y, f)
            p_reg = lgbm.fit_regressor(Xtr, ytr).predict(Xte)
            p_pers = bl.persistence(Xte)
            p_snaive = bl.seasonal_naive(df["OT"], Xte.index, h)
            for model, p in [
                ("LightGBM", p_reg),
                ("persistence", p_pers),
                ("seasonal_naive", p_snaive),
            ]:
                reg_rows.append(
                    {
                        "name": n,
                        "h": h,
                        "fold": f.name,
                        "model": model,
                        "mae": ev.mae(yte, p),
                        "rmse": ev.rmse(yte, p),
                    }
                )
            clf = lgbm.ExceedanceClassifier().fit(Xtr, (ytr > thr[n]).astype(int))
            preds.append(
                pd.DataFrame(
                    {
                        "name": n,
                        "h": h,
                        "fold": f.name,
                        "y": yte.to_numpy(),
                        "pred": p_reg,
                        "persistence": p_pers,
                        "prob": clf.predict_proba(Xte),
                        "exceed": (yte > thr[n]).to_numpy(),
                        "base_alert": (Xte["OT_now"] > thr[n]).to_numpy(),
                        # 単純ルール①: 直近1時間の上昇がこのまま続くと仮定して閾値を超えるなら警報
                        "rule_trend": (Xte["OT_now"] + Xte["OT_diff1"] * h > thr[n]).to_numpy(),
                        # 単純ルール②: 閾値の2℃手前まで来ていて、かつ上昇中なら警報（2段階警報）
                        "rule_2stage": (
                            (Xte["OT_now"] >= thr[n] - RULE_MARGIN) & (Xte["OT_diff1"] > 0)
                        ).to_numpy(),
                    },
                    index=Xte.index,
                )
            )

reg = pd.DataFrame(reg_rows)
pred = pd.concat(preds)
pred.index.name = "t"
save_table(reg, "reg_by_fold")
save_table(pred[pred.h == 24], "pred_h24")
reg_sum = reg.groupby(["name", "h", "model"])["mae"].mean().unstack("model").round(2)
save_table(reg_sum, "summary_mae")
print("\n[温度予測の誤差 MAE ℃（6 期間の平均）]\n", reg_sum)

# ================= 日単位（明日は高温日か） =================
day_preds = []
for n in names:
    Xd, yd = make_daily_xy(data[n], thr[n])
    for f in pick(rolling_folds(Xd.index, MAX_LEAD_H)):
        Xtr, ytr, Xte, yte = split(Xd, yd, f)
        clf = lgbm.ExceedanceClassifier(DAILY_PARAMS, use_prepare=False).fit(Xtr, ytr)
        day_preds.append(
            pd.DataFrame(
                {
                    "name": n,
                    "fold": f.name,
                    "exceed": yte.to_numpy().astype(bool),
                    "prob": clf.predict_proba(Xte),
                    "base_alert": (Xte["OT_max24_abs"] > thr[n]).to_numpy(),  # 今日高温なら明日も
                },
                index=Xte.index.normalize() + pd.Timedelta(days=1),
            )
        )
dpred = pd.concat(day_preds)
dpred.index.name = "day"
save_table(dpred, "pred_daily")


# ================= 警報の評価（用途別） =================
def alert_rows(name, use, g, cutoff):
    yb = g["exceed"].to_numpy()
    out = []
    cands = [
        ("LightGBM", g["prob"], g["prob"] >= cutoff),
        ("現行の判断", g["base_alert"].astype(float), g["base_alert"]),
    ] + [(label, g[col].astype(float), g[col]) for col, label in RULES.items() if col in g]
    for model, score, alert in cands:
        row = {
            "name": name,
            "use": use,
            "model": model,
            "cutoff": cutoff if model == "LightGBM" else np.nan,
            **ev.prob_metrics(yb, score.to_numpy()),
            **ev.alert_metrics(yb, alert.to_numpy()),
        }
        if use != "翌日":
            row |= ev.episode_recall(yb, alert.to_numpy())
        out.append(row)
    return out


rows = []
for n in names:
    for h in HORIZONS:
        rows += alert_rows(n, f"{h}h", pred[(pred.name == n) & (pred.h == h)], CUTOFF[f"{h}h"])
    rows += alert_rows(n, "翌日", dpred[dpred.name == n], CUTOFF["翌日"])
alerts = pd.DataFrame(rows).set_index(["name", "use", "model"])
save_table(alerts.round(3), "summary_alert")
cols = ["n_pos", "tp", "fp", "fn", "precision", "recall", "pr_auc", "episodes", "episode_recall"]
print("\n[警報の評価（LightGBM は用途別の基準確率で警報）]\n", alerts[cols].round(2).to_string())


# 空振りを同じ数にそろえたときの比較（基準の確率を動かして、各ルールと空振り時間が同じ以下になる最も低い基準を選ぶ）
g1 = pred[(pred.name == "ETTh2") & (pred.h == 1)]
yb1 = g1["exceed"].to_numpy()
match_rows = []
for col, label in RULES.items():
    rule_fp = int((g1[col] & ~g1["exceed"]).sum())
    for c in np.round(np.arange(0.01, 1.0, 0.01), 2):
        a = (g1["prob"] >= c).to_numpy()
        if int((a & ~yb1).sum()) <= rule_fp:
            break
    for model, alert in [(f"LightGBM（基準{c:.0%}）", a), (label, g1[col].to_numpy())]:
        match_rows.append(
            {
                "比較相手": label,
                "model": model,
                **ev.alert_metrics(yb1, alert),
                **ev.episode_recall(yb1, alert),
            }
        )
matched = pd.DataFrame(match_rows)
save_table(matched.round(3), "matched_fp")
print("\n[空振りをそろえた比較（ETTh2 1時間前）]\n", matched.round(3).to_string())


# ================= 不確かさ（週単位のブロックブートストラップ） =================
def uncertainty_rows(name, use, g, cutoff):
    """予告率と「モデル − 比較相手」の差の 95% 区間。高温は熱波に固まるため週単位で再抽出する。"""
    week = g.index.to_period("W").astype(str)
    yb = g["exceed"].to_numpy()
    if use == "翌日":
        den, metric = yb, "高温日の予告率"
    else:
        den, metric = ev.episode_starts(yb), "高温の始まりの予告率"
    model = (g["prob"] >= cutoff).to_numpy() & den
    out = [
        {
            "name": name,
            "use": use,
            "metric": metric,
            "model": "LightGBM",
            **ev.block_bootstrap(week, model, den),
        }
    ]
    others = {"現行の判断": "base_alert"} | {v: k for k, v in RULES.items() if k in g}
    for label, col in others.items():
        base = g[col].to_numpy() & den
        out.append(
            {
                "name": name,
                "use": use,
                "metric": metric,
                "model": label,
                **ev.block_bootstrap(week, base, den),
            }
        )
        out.append(
            {
                "name": name,
                "use": use,
                "metric": metric + "の差",
                "model": f"LightGBM − {label}",
                **ev.block_bootstrap(week, model.astype(int) - base.astype(int), den),
            }
        )
    return out


unc = pd.DataFrame(
    uncertainty_rows("ETTh2", "1h", pred[(pred.name == "ETTh2") & (pred.h == 1)], CUTOFF["1h"])
    + uncertainty_rows("ETTh2", "翌日", dpred[dpred.name == "ETTh2"], CUTOFF["翌日"])
)
save_table(unc.round(3), "uncertainty")
print("\n[95% 区間（週単位ブロックブートストラップ）]\n", unc.round(3).to_string())

if args.smoke:
    raise SystemExit(0)

# ================= 図 =================
# 1) 温度予測の誤差
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, n in zip(axes, names, strict=True):
    s = reg_sum.loc[n]
    x = np.arange(len(s))
    for i, (m, c, lab) in enumerate(
        [
            ("persistence", "#9AA5B1", "今の温度が続くと仮定"),
            ("seasonal_naive", "#C9D1D9", "前日同時刻と同じと仮定"),
            ("LightGBM", COLORS["model"], "LightGBM"),
        ]
    ):
        ax.bar(x + (i - 1) * 0.27, s[m], width=0.27, color=c, label=lab)
    ax.set(
        xticks=x,
        xticklabels=[f"{h}時間後" for h in s.index],
        ylabel="平均誤差 MAE（℃）",
        title=f"{n}: 温度予測の誤差（小さいほど良い）",
    )
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="lower center",
    ncol=3,
    fontsize=10,
    bbox_to_anchor=(0.5, -0.08),
)
save(fig, "model_01_mae_by_horizon")

# 2) 評価期間別（24h）
fig, ax = plt.subplots(figsize=(10, 4))
for n in names:
    g = reg[(reg.name == n) & (reg.h == 24)].pivot(index="fold", columns="model", values="mae")
    ax.plot(g.index, g["LightGBM"], "o-", color=COLORS[n], label=f"{n} LightGBM")
    ax.plot(
        g.index,
        g["persistence"],
        "o--",
        color=COLORS[n],
        alpha=0.4,
        label=f"{n} 今の温度が続くと仮定",
    )
ax.set(
    title="24時間後の温度予測の誤差：評価期間（開始月）別",
    ylabel="MAE（℃）",
    xlabel="評価期間の開始月（各 2 ヶ月）",
)
ax.legend(fontsize=9)
save(fig, "model_02_mae_by_season")

# 3) 実例: 1h 前の超過確率（ETTh2 の夏）
g = pred[(pred.name == "ETTh2") & (pred.h == 1)].loc["2017-07-18":"2017-07-25"]
idx = g.index + pd.Timedelta(hours=1)
fig, (a1, a2) = plt.subplots(
    2, 1, figsize=(12, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
)
a1.plot(idx, g["y"], color="black", lw=1.2, label="実測")
a1.plot(idx, g["pred"], color=COLORS["model"], lw=1, label="1時間前の予測")
a1.axhline(thr["ETTh2"], color=COLORS["threshold"], ls="--", label="注意ライン（閾値）")
a1.set(ylabel="℃", title="ETTh2: 1時間前の予測と高温の予告（2017年7月）")
a1.legend(fontsize=9, loc="lower left")
a2.fill_between(idx, g["prob"] * 100, color=COLORS["threshold"], alpha=0.4)
a2.axhline(CUTOFF["1h"] * 100, color="gray", ls=":", label=f"警報基準 {CUTOFF['1h']:.0%}")
a2.set(ylabel="超過確率 %", ylim=(0, 100))
a2.legend(fontsize=9, loc="upper left")
save(fig, "model_03_example_h1")

# 4) 実例: 翌日判定（ETTh2 の 2017 年 5〜9 月）
g = dpred[dpred.name == "ETTh2"].loc["2017-05-01":"2017-09-30"]
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.bar(
    g.index, g["prob"] * 100, color=np.where(g["exceed"], COLORS["threshold"], "#9AA5B1"), width=0.9
)
ax.axhline(CUTOFF["翌日"] * 100, color="black", ls=":", label=f"警報基準 {CUTOFF['翌日']:.0%}")
ax.set(
    ylabel="前日18時に出した確率 %",
    ylim=(0, 100),
    title="ETTh2: 「明日は高温日か」の前日判定（赤 = 実際に高温日、灰 = 高温なし）",
)
ax.legend(fontsize=9)
save(fig, "model_04_example_daily")

# 5) 確率の信頼性
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
panels = [
    ("1時間後", pred[(pred.name == "ETTh2") & (pred.h == 1)]),
    ("24時間後", pred[(pred.name == "ETTh2") & (pred.h == 24)]),
    ("翌日（日単位）", dpred[dpred.name == "ETTh2"]),
]
for ax, (title, g) in zip(axes, panels, strict=True):
    cal = ev.calibration_table(g["exceed"], g["prob"])
    ax.plot(cal["predicted"] * 100, cal["observed"] * 100, "o-", color=COLORS["model"])
    for _, r in cal.iterrows():
        ax.annotate(
            f"n={r['n']}",
            (r["predicted"] * 100, r["observed"] * 100),
            fontsize=7,
            xytext=(4, -10),
            textcoords="offset points",
        )
    save_table(cal, f"calibration_ETTh2_{title}")
    ax.plot([0, 100], [0, 100], color="gray", ls=":")
    ax.set(
        xlabel="出した確率 %",
        ylabel="実際に超えた割合 %",
        title=f"ETTh2 {title}",
        xlim=(0, 100),
        ylim=(0, 100),
    )
fig.suptitle("「○○%」は信用できるか（対角線に近いほど良い）", y=1.04)
save(fig, "model_05_calibration")

# 6) 当たり方（適合率-再現率）と現行の判断・採用した基準
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
panels = [
    ("1h", pred[(pred.name == "ETTh2") & (pred.h == 1)]),
    ("24h", pred[(pred.name == "ETTh2") & (pred.h == 24)]),
    ("翌日", dpred[dpred.name == "ETTh2"]),
]
titles = {"1h": "1時間前の警報", "24h": "24時間前の警報（1時間単位）", "翌日": "前日の高温日判定"}
for ax, (use, g) in zip(axes, panels, strict=True):
    prec, rec, _ = precision_recall_curve(g["exceed"], g["prob"])
    ax.plot(rec * 100, prec * 100, color=COLORS["model"], label="LightGBM（基準を変えた場合）")
    a = alerts.loc[("ETTh2", use)]
    ax.scatter(
        a.loc["LightGBM", "recall"] * 100,
        a.loc["LightGBM", "precision"] * 100,
        s=90,
        color=COLORS["model"],
        edgecolor="black",
        zorder=3,
        label=f"LightGBM（採用基準 {CUTOFF[use]:.0%}）",
    )
    ax.scatter(
        a.loc["現行の判断", "recall"] * 100,
        a.loc["現行の判断", "precision"] * 100,
        s=90,
        color=COLORS["threshold"],
        zorder=3,
        label="現行の判断",
    )
    ax.set(
        xlabel="再現率 %（高温のうち事前に警報できた割合）",
        ylabel="適合率 %（警報のうち当たった割合）",
        title=titles[use],
        xlim=(0, 102),
        ylim=(0, 102),
    )
    ax.legend(fontsize=8, loc="lower left")
fig.suptitle("ETTh2: 警報の当たり方（右上ほど良い）", y=1.04)
save(fig, "model_06_pr_curves")


# ================= SHAP（最終 fold） =================
def group(col: str) -> str:
    if col.startswith("OT"):
        return "過去のオイル温度"
    if col.startswith(("tgt_hour", "tgt_dow")):
        return "時刻・曜日"
    return "負荷"


shap_rows = []
for n in names:
    for h in HORIZONS:
        X, y = make_xy(data[n], h)
        Xtr, ytr, Xte, _ = split(X, y, rolling_folds(X.index, h)[-1])
        imp = lgbm.fit_regressor(Xtr, ytr).contributions(Xte).abs().mean()
        shap_rows.append(imp.rename(f"{n} {h}時間後"))
shap_tab = pd.concat(shap_rows, axis=1)
save_table(shap_tab.round(3), "shap_importance")
grp = shap_tab.groupby(group).sum()
grp = grp / grp.sum()
save_table(grp.round(3), "shap_group_share")
print("\n[SHAP 寄与の割合]\n", grp.round(2))
fig, ax = plt.subplots(figsize=(10, 3.5))
(grp.T * 100).plot.barh(stacked=True, ax=ax, color=["#2E5EAA", "#D9822B", "#6BAF5B"])
ax.set(
    xlabel="予測への寄与の割合 %（SHAP 絶対値の平均）", title="温度予測は何を手がかりにしているか"
)
ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1))
save(fig, "model_07_shap_groups")

# ================= 変圧器間の汎化（最終 fold） =================
gen_rows = []
for src in names:
    for tgt in names:
        for h in HORIZONS:
            Xs, ys = make_xy(data[src], h)
            Xt, yt = make_xy(data[tgt], h)
            f = rolling_folds(Xt.index, h)[-1]
            Xtr, ytr, _, _ = split(Xs, ys, f)
            _, _, Xte, yte = split(Xt, yt, f)
            gen_rows.append(
                {
                    "train": src,
                    "test": tgt,
                    "h": h,
                    "mae": ev.mae(yte, lgbm.fit_regressor(Xtr, ytr).predict(Xte)),
                }
            )
gen = pd.DataFrame(gen_rows)
save_table(gen.round(3), "generalization")
print(
    "\n[変圧器間の汎化 MAE ℃（2018-05〜06 で評価）]\n",
    gen.pivot_table(index=["test", "h"], columns="train", values="mae").round(2),
)
print("\n閾値:", {k: round(float(v), 2) for k, v in thr.items()})
