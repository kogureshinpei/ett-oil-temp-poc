"""EDA: オイル温度（OT）は何に左右されるか。図表を outputs/ に出し、要点を標準出力に出す。"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ettpoc.data import LOAD_COLS, artifact_hours, load_ett
from ettpoc.plots import COLORS, plt, save, save_table
from ettpoc.splits import FIRST_YEAR_END

NAMES = ["ETTh1", "ETTh2"]
data = {n: load_ett(n) for n in NAMES}
thr = {n: d.loc[:FIRST_YEAR_END, "OT"].quantile(0.95) for n, d in data.items()}
summary = []

# 1. 全期間の推移（日平均）と閾値
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
for ax, n in zip(axes, NAMES):
    d = data[n]["OT"]
    ax.plot(d.index, d, color=COLORS[n], lw=0.3, alpha=0.5, label="1時間値")
    ax.plot(d.resample("D").mean(), color=COLORS[n], lw=1.5, label="日平均")
    ax.axhline(thr[n], color=COLORS["threshold"], ls="--", label=f"閾値 P95={thr[n]:.1f}℃")
    ax.set_title(f"{n}: オイル温度の推移")
    ax.set_ylabel("℃")
    ax.legend(loc="upper right", fontsize=9)
save(fig, "eda_01_timeseries")

# 2. 月別の平均と閾値超過率
rows = []
for n, d in data.items():
    g = d["OT"].groupby(d.index.month)
    rows.append(
        pd.DataFrame(
            {
                "name": n,
                "mean": g.mean(),
                "exceed_rate": g.apply(lambda s, t=thr[n]: (s > t).mean()),
            }
        )
    )
monthly = pd.concat(rows).rename_axis("month").reset_index()
save_table(monthly, "eda_02_monthly")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for n in NAMES:
    m = monthly[monthly.name == n]
    axes[0].plot(m.month, m["mean"], "o-", color=COLORS[n], label=n)
    axes[1].bar(
        m.month + (-0.2 if n == "ETTh1" else 0.2),
        m.exceed_rate * 100,
        width=0.4,
        color=COLORS[n],
        label=n,
    )
axes[0].set(title="月別の平均オイル温度", xlabel="月", ylabel="℃", xticks=range(1, 13))
axes[1].set(
    title="月別の閾値超過率（高温時間の割合）", xlabel="月", ylabel="%", xticks=range(1, 13)
)
axes[0].legend()
axes[1].legend()
save(fig, "eda_02_monthly")

# 3. 1 日の中の変化（季節別）
season = {
    12: "冬",
    1: "冬",
    2: "冬",
    3: "春",
    4: "春",
    5: "春",
    6: "夏",
    7: "夏",
    8: "夏",
    9: "秋",
    10: "秋",
    11: "秋",
}
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
daily_amp = {}
for ax, n in zip(axes, NAMES):
    d = data[n]
    # 日平均を引いて「1 日の中での上下」だけを見る
    dev = d["OT"] - d["OT"].groupby(d.index.date).transform("mean")
    for s, c in zip(["春", "夏", "秋", "冬"], ["#6BAF5B", "#C23B22", "#D9822B", "#2E5EAA"]):
        mask = d.index.month.map(season) == s
        prof = dev[mask].groupby(d.index[mask].hour).mean()
        ax.plot(prof.index, prof, color=c, label=s)
    ax.set(
        title=f"{n}: 1日の中の温度変化（日平均との差）",
        xlabel="時刻",
        ylabel="℃",
        xticks=range(0, 24, 3),
    )
    ax.legend()
    daily_amp[n] = d["OT"].groupby(d.index.date).agg(lambda s: s.max() - s.min()).median()
save(fig, "eda_03_daily_profile")


# 4. 何で説明できるか: 説明力（R²）の積み上げ
def r2(X, y):
    return LinearRegression().fit(X, y).score(X, y)


rows = []
for n, d in data.items():
    cal_m = pd.get_dummies(d.index.month, prefix="m").set_index(d.index).astype(float)
    cal_h = pd.get_dummies(d.index.hour, prefix="h").set_index(d.index).astype(float)
    y = d["OT"]
    rows.append(
        {
            "name": n,
            "負荷のみ": r2(d[LOAD_COLS], y),
            "月（季節）のみ": r2(cal_m, y),
            "月+時刻": r2(pd.concat([cal_m, cal_h], axis=1), y),
            "月+時刻+負荷": r2(pd.concat([cal_m, cal_h, d[LOAD_COLS]], axis=1), y),
            "24時間前の温度のみ": r2(y.shift(24).bfill().to_frame(), y),
            "1時間前の温度のみ": r2(y.shift(1).bfill().to_frame(), y),
        }
    )
r2tab = pd.DataFrame(rows).set_index("name")
save_table(r2tab.round(3), "eda_04_r2")
fig, ax = plt.subplots(figsize=(10, 4))
r2tab.T.plot.barh(ax=ax, color=[COLORS[n] for n in NAMES])
ax.set(
    title="オイル温度のばらつきを何で説明できるか（線形回帰の R²）",
    xlabel="R²（1=完全に説明）",
    xlim=(0, 1),
)
ax.invert_yaxis()
save(fig, "eda_04_r2")

# 5. 負荷と温度の相関（同時刻・季節を除いた後）
rows = []
for n, d in data.items():
    resid = d["OT"] - d["OT"].groupby([d.index.year, d.index.month]).transform("mean")
    for c in LOAD_COLS:
        rows.append(
            {
                "name": n,
                "load": c,
                "corr_raw": d[c].corr(d["OT"]),
                "corr_deseason": d[c].corr(resid),
                "best_lag_h": int(np.argmax([abs(d[c].shift(k).corr(resid)) for k in range(25)])),
            }
        )
corr = pd.DataFrame(rows)
save_table(corr.round(3), "eda_05_load_corr")

# 6. 高温エピソード: 件数・長さ・直前の上がり方
rows = []
for n, d in data.items():
    hot = (d["OT"] > thr[n]) & ~artifact_hours(d)  # 埋め値の日は高温判定から除く
    ep_id = (hot & ~hot.shift(fill_value=False)).cumsum()[hot]
    for idx in ep_id.groupby(ep_id).groups.values():
        start = idx[0]
        before24 = d["OT"].get(start - pd.Timedelta(hours=24), np.nan)
        rows.append(
            {
                "name": n,
                "start": start,
                "hours": len(idx),
                "month": start.month,
                "hour": start.hour,
                "rise_24h": d["OT"][start] - before24,
                "peak": d["OT"][idx].max(),
            }
        )
eps = pd.DataFrame(rows)
save_table(eps, "eda_06_episodes")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for n in NAMES:
    e = eps[eps.name == n]
    axes[0].hist(e.hour, bins=range(25), alpha=0.6, color=COLORS[n], label=n)
    axes[1].hist(e.hours.clip(upper=48), bins=range(0, 50, 2), alpha=0.6, color=COLORS[n], label=n)
axes[0].set(title="高温が始まる時刻", xlabel="時刻", ylabel="件数")
axes[1].set(title="高温の継続時間（48h 以上はまとめて表示）", xlabel="時間", ylabel="件数")
axes[0].legend()
axes[1].legend()
save(fig, "eda_06_episodes")

# 7. 自己相関（過去の温度がどれだけ先まで手がかりになるか）
acf = pd.DataFrame(
    {n: [d["OT"].autocorr(k) for k in [1, 6, 24, 48, 168, 336]] for n, d in data.items()},
    index=[1, 6, 24, 48, 168, 336],
)
acf.index.name = "lag_h"
save_table(acf.round(3), "eda_07_acf")

# 8. 年による違い（同じ月の 2016 と 2017 で比較）
yoy = pd.concat(
    {n: d["OT"].groupby([d.index.year, d.index.month]).mean().unstack(0) for n, d in data.items()}
)
save_table(yoy.round(2), "eda_08_year_over_year")

# --- 要点 ---
print("閾値(P95, 最初の1年):", {n: round(v, 2) for n, v in thr.items()})
print("\n[月別]\n", monthly.pivot(index="month", columns="name").round(2))
print("\n日内の振れ幅(中央値, ℃):", {n: round(v, 2) for n, v in daily_amp.items()})
print("\n[R²]\n", r2tab.round(3).T)
print("\n[負荷と温度の相関]\n", corr.round(2))
print("\n[高温エピソード]")
print(
    eps.groupby("name").agg(
        件数=("hours", "size"),
        継続中央値h=("hours", "median"),
        継続最大h=("hours", "max"),
        直前24h上昇中央値=("rise_24h", "median"),
    )
)
print(eps.groupby(["name", "month"]).size().unstack(0).fillna(0).astype(int).T)
print("\n[自己相関]\n", acf.round(3))
print("\n[年比較 月平均]\n", yoy.round(1))
