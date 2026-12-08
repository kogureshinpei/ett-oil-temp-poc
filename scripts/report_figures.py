"""スライド用のまとめ図。run_all.py / ablation_target.py の出力表から作る（再学習しない）。"""

import pandas as pd

from ettpoc.plots import COLORS, TABLE_DIR, plt, save

# 1) 警報の比較（ETTh2）: 用途ごとに「事前に知らせられた割合」と「空振りの割合」
a = pd.read_csv(TABLE_DIR / "summary_alert.csv").query("name == 'ETTh2'")
items = [
    ("1h", "episode_recall", "1時間前の警報\n高温の始まりを予告できた割合"),
    ("1h", "precision", "1時間前の警報\n警報が当たった割合"),
    ("翌日", "recall", "前日の高温日判定\n高温日を前日に予告できた割合"),
    ("翌日", "precision", "前日の高温日判定\n予告が当たった割合"),
]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
for ax, (use, col, title) in zip(axes, items, strict=True):
    g = a[a.use == use].set_index("model")[col] * 100
    vals = [g.get("現行の判断", float("nan")), g["LightGBM"]]
    bars = ax.bar(["現行の判断", "予測モデル"], vals, color=[COLORS["base"], COLORS["model"]])
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontsize=12)
    ax.set(title=title, ylim=(0, 110), yticks=[])
    ax.grid(False)
fig.suptitle("ETTh2（2017年7月〜2018年6月）: 現行の判断と予測モデルの比較", y=1.13)
save(fig, "report_01_alert_summary")

# 2) 設計判断の根拠: 「温度そのもの」か「今からの変化量」か（ETTh1 は年で水準が変わる）
ab = pd.read_csv(TABLE_DIR / "ablation_target.csv").query("h in [1, 24]")
labels = {"A_水準を予測": "温度そのものを予測", "D_変化量+相対特徴+季節なし": "変化量を予測（採用）",
          "persistence": "今の温度が続くと仮定"}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, n in zip(axes, ["ETTh1", "ETTh2"], strict=True):
    g = ab[ab.name == n].set_index("h")[list(labels)]
    g.columns = list(labels.values())
    g.index = [f"{h}時間後" for h in g.index]
    g.plot.bar(ax=ax, rot=0, color=["#C9D1D9", COLORS["model"], "#9AA5B1"])
    ax.set(title=f"{n}: 予測誤差 MAE（℃）", ylabel="℃")
    ax.legend(fontsize=8)
fig.suptitle("年によって温度水準が変わるため、「今からの変化量」を予測する設計にした", y=1.03)
save(fig, "report_02_design_ablation")
print("ok")
