"""報告資料（スライド・資料骨子）の数字が outputs/tables/ の結果と一致するかを確かめる。

スライドの文章は scripts/report_content.py と scripts/build_slides.py に手で書いているため、
run_all.py を再実行して結果が変わったときに、ここで食い違いを検知する。
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ettpoc import evaluate as ev

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
REPORT = (ROOT / "scripts" / "report_content.py").read_text() + (
    ROOT / "scripts" / "build_slides.py"
).read_text()

pytestmark = pytest.mark.skipif(
    not (TABLES / "summary_alert.csv").exists(), reason="run_all.py の出力が無い"
)


def pct(x: float) -> str:
    return f"{round(x * 100)}%"


def alert(model: str, use: str) -> pd.Series:
    a = pd.read_csv(TABLES / "summary_alert.csv")
    return a[(a.name == "ETTh2") & (a.use == use) & (a.model == model)].iloc[0]


def unc(model: str, use: str) -> pd.Series:
    u = pd.read_csv(TABLES / "uncertainty.csv")
    return u[(u.use == use) & (u.model == model)].iloc[0]


def test_1h_alert_numbers():
    m, base = alert("LightGBM", "1h"), alert("現行の判断", "1h")
    trend = alert("単純ルール（上昇の延長）", "1h")
    two = alert("単純ルール（閾値−2℃かつ上昇中）", "1h")
    assert f"{int(m.warned)}回（{pct(m.episode_recall)}）" in REPORT
    assert f"{int(trend.warned)}回（{pct(trend.episode_recall)}）" in REPORT
    assert f"{int(two.warned)}回（{pct(two.episode_recall)}）" in REPORT
    assert f"{int(m.episodes)}回中" in REPORT
    assert f'"**{int(m.fp)}**"' in REPORT and f'"{int(base.fp)}※"' in REPORT
    assert f"{pct(trend.episode_recall)}**を予告" in REPORT


def test_matched_false_alarm_numbers():
    mt = pd.read_csv(TABLES / "matched_fp.csv")
    rows = mt[mt["比較相手"] == "単純ルール（上昇の延長）"]
    ml, rule = rows.iloc[0], rows.iloc[1]
    assert ml.warned == rule.warned  # 同じ予告数での比較になっている
    assert f"{int(rule.fp)}→{int(ml.fp)}時間" in REPORT
    assert f"**{int(ml.fp)}**" in REPORT


def test_daily_numbers_and_intervals():
    m, base = alert("LightGBM", "翌日"), alert("現行の判断", "翌日")
    assert f"{int(m.tp)} / {int(m.n_pos)}日（{pct(m.recall)}）" in REPORT
    assert f"{int(base.tp)}日（{pct(base.recall)}）" in REPORT
    assert f"{int(m.fp)}日" in REPORT and f"{int(base.fp)}日" in REPORT
    u = unc("LightGBM", "翌日")
    assert f"{round(u.lo * 100)}〜{round(u.hi * 100)}%" in REPORT
    d = unc("LightGBM − 現行の判断", "翌日")
    assert d.lo < 0 < d.hi, "差の区間が0をまたがないなら「未確定」の記述を直す"
    assert f"−{round(-d.lo * 100)}〜+{round(d.hi * 100)}%" in REPORT


def test_1h_intervals():
    for model in ["LightGBM", "単純ルール（上昇の延長）"]:
        u = unc(model, "1h")
        assert f"{round(u.lo * 100)}〜{round(u.hi * 100)}%" in REPORT


def test_mae_numbers():
    s = pd.read_csv(TABLES / "summary_mae.csv")
    for name in ["ETTh1", "ETTh2"]:
        r = s[(s.name == name) & (s.h == 24)].iloc[0]
        assert f"{r.LightGBM:.2f}℃" in REPORT and f"{r.persistence:.2f}℃" in REPORT
    r = s[(s.name == "ETTh2") & (s.h == 1)].iloc[0]
    assert f"±{r.LightGBM:.2f}℃" in REPORT


def test_ablation_and_generalization_numbers():
    ab = pd.read_csv(TABLES / "ablation_target.csv")
    r = ab[(ab.name == "ETTh1") & (ab.h == 24)].iloc[0]
    assert f"{r['A_水準を予測']:.2f}℃から{r['D_変化量+相対特徴+季節なし']:.2f}℃" in REPORT
    g = pd.read_csv(TABLES / "generalization.csv")
    for _, row in g.iterrows():
        assert f"{row.mae:.2f}℃" in REPORT


def test_fermi_arithmetic():
    """試算表の掛け算と回収年数が合っていること。"""
    failures = 4200 * 0.005
    avoided = failures * 0.10 * 0.20
    loss = 1.5e8 + 10_000 * 3050
    benefit = avoided * loss / 1e4  # 万円
    assert round(failures) == 21 and round(avoided, 2) == 0.42
    assert round(benefit, -2) == 7600
    invest, running = 900 + 1800 + 2700 + 1800, 2500
    assert invest == 7200
    assert round(invest / (7600 - running), 1) == 1.4
    assert round(invest / (7600 / 2 - running), 1) == 5.5


def test_block_bootstrap_matches_plain_ratio():
    block = np.repeat(np.arange(10), 7)
    num = np.tile([1, 0, 0, 1, 0, 0, 0], 10)
    den = np.ones(70)
    r = ev.block_bootstrap(block, num, den, n_boot=500)
    assert r["est"] == pytest.approx(20 / 70)
    assert r["lo"] <= r["est"] <= r["hi"]
    # 全ブロックが同じ比率なら区間の幅は0
    assert r["lo"] == pytest.approx(r["hi"])


def test_block_bootstrap_empty_denominator():
    r = ev.block_bootstrap([0, 0, 1], [0, 0, 0], [0, 0, 0])
    assert np.isnan(r["est"])


def test_episode_starts():
    y = np.array([0, 1, 1, 0, 1, 0, 0, 1])
    assert ev.episode_starts(y).tolist() == [False, True, False, False, True, False, False, True]
