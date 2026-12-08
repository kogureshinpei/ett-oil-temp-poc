"""報告スライド（PPTX）を生成する。Google ドライブで Google スライドに変換して PDF を書き出す。

    uv run python scripts/build_slides.py  → report/poc_report.pptx

形式は「メッセージ & ボディ構成」: タイトル欄 = そのスライドの結論 1 文、本文 = 根拠。
数値は outputs/tables/ の値（report/slides_draft.md に出典を記載）。
"""

from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
OUT = ROOT / "report" / "poc_report.pptx"

FONT = "Noto Sans JP"
NAVY = RGBColor(0x1F, 0x2A, 0x44)
BLUE = RGBColor(0x2E, 0x5E, 0xAA)
RED = RGBColor(0xC2, 0x3B, 0x22)
GRAY = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0xF1, 0xF4, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

W, H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.6)
BODY_TOP = Inches(1.75)
BODY_W = W - 2 * MARGIN

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]
page = 0


# ---------------- 部品 ----------------
def _font(run, size, bold=False, color=NAVY):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = FONT
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rpr, qn(tag))
        el.set("typeface", FONT)


def _rich(paragraph, text, size, color=NAVY, bold=False):
    """**太字** を解釈して段落に書く。"""
    for i, part in enumerate(text.split("**")):
        if part:
            _font(paragraph.add_run(), size, bold=bold or i % 2 == 1, color=color)
            paragraph.runs[-1].text = part


def text(slide, x, y, w, h, lines, size=16, color=NAVY, bullet=True, spacing=6, align=None):
    """lines: 文字列 or (レベル, 文字列)。"""
    tf = slide.shapes.add_textbox(x, y, w, h).text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        level, s = line if isinstance(line, tuple) else (0, line)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(spacing)
        if align:
            p.alignment = align
        prefix = ("・" if level == 0 else "　– ") if bullet else ""
        _rich(p, prefix + s, size - 2 * level, color=color if level == 0 else GRAY)
    return tf


def picture(slide, name, x, y, w, h):
    """枠 (w, h) に収まるよう縦横比を保って中央に配置。"""
    path = FIG / f"{name}.png"
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = int(iw * scale), int(ih * scale)
    slide.shapes.add_picture(str(path), x + (w - pw) // 2, y + (h - ph) // 2, pw, ph)


def table(slide, x, y, w, rows, col_w=None, size=13, row_h=None, highlight_col=None):
    row_h = row_h or Inches(0.42)
    nr, nc = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nr, nc, x, y, w, row_h * nr)
    tbl = shape.table
    tbl.first_row = True
    if col_w:
        total = sum(col_w)
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = int(w * cw / total)
    for r in range(nr):
        tbl.rows[r].height = Inches(0.45) if r == 0 else row_h
        for c in range(nc):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight_col is not None and c == highlight_col:
                cell.fill.fore_color.rgb = RGBColor(0xE3, 0xEC, 0xF8)
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 else LIGHT
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            p = cell.text_frame.paragraphs[0]
            cell.text_frame.word_wrap = True
            _rich(p, str(rows[r][c]), size, color=WHITE if r == 0 else NAVY, bold=r == 0)
    return shape


def box(slide, x, y, w, h, label, fill=BLUE, color=WHITE, size=15, shape=MSO_SHAPE.RECTANGLE,
        tight=False):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    tf = s.text_frame
    tf.word_wrap = not tight
    if tight:
        tf.margin_left = tf.margin_right = 0
    for i, line in enumerate(label.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        _rich(p, line, size if i == 0 else size - 3, color=color, bold=i == 0)
    return s


def new_slide(section, message, source=None):
    """section: 左上の小見出し / message: タイトル欄の結論 1 文。"""
    global page
    page += 1
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), Inches(1.45))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    text(s, MARGIN, Inches(0.25), BODY_W, Inches(0.35), [section], size=12, color=BLUE,
         bullet=False)
    text(s, MARGIN, Inches(0.55), BODY_W, Inches(1.0), [message], size=22, bullet=False)
    line = s.shapes.add_connector(1, MARGIN, Inches(1.55), W - MARGIN, Inches(1.55))
    line.line.color.rgb = RGBColor(0xD0, 0xD5, 0xDD)
    footer = [f"出典: {source}"] if source else [""]
    text(s, MARGIN, H - Inches(0.45), Inches(10), Inches(0.3), footer, size=9, color=GRAY,
         bullet=False)
    text(s, W - MARGIN - Inches(1), H - Inches(0.45), Inches(1), Inches(0.3), [str(page)],
         size=9, color=GRAY, bullet=False, align=PP_ALIGN.RIGHT)
    return s


# ---------------- スライド ----------------
# 1. 表紙
page += 1
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
text(s, Inches(0.9), Inches(2.3), Inches(11.5), Inches(1.6),
     ["変圧器オイル温度の予測による", "「先回り保全」の実現可能性"], size=36, color=WHITE,
     bullet=False, spacing=2)
text(s, Inches(0.9), Inches(4.1), Inches(11.5), Inches(0.6),
     ["PoC（技術検証）報告 — ETT データセットを用いた検証"], size=18,
     color=RGBColor(0xC9, 0xD6, 0xEA), bullet=False)
text(s, Inches(0.9), Inches(6.3), Inches(11.5), Inches(0.5), ["2026年12月"], size=14,
     color=RGBColor(0xC9, 0xD6, 0xEA), bullet=False)

# 2. サマリー
s = new_slide("エグゼクティブサマリー",
              "予測による先回りは「1時間前の警報」と「前日の高温日予告」で現行の判断を上回った。"
              "翌日以降の精度向上の鍵は外気温データ", "outputs/tables/summary_alert.csv")
text(s, MARGIN, BODY_TOP, BODY_W, Inches(2.3), [
    ("**1時間前の警報**: 高温の始まりの **67%（51回中34回）** を事前に予告（現行の閾値監視は 0%）。"
     "警報の的中率も 87% → **96%**"),
    "**前日の高温日予告**（前日18時に判定）: 高温日50日のうち **39日（78%）** を予告（現行の判断は 70%）",
    "**24時間後の温度そのもの**は「今の温度が続く」と同程度。翌日の温度はデータに無い要因（天気など）で決まる",
    "**提案**: ① 1時間前警報の試験運用　② 気象予報データの追加　③ 夏のデータ蓄積による確率の補正",
], size=15)
picture(s, "report_01_alert_summary", MARGIN, Inches(4.1), BODY_W, Inches(2.85))

# 3. 背景と問い
s = new_slide("背景と検証の問い",
              "現行の閾値監視は「超えてから」気づく運用。予測で「超える前に」備えられるかを検証した")
text(s, MARGIN, BODY_TOP, Inches(6.3), Inches(4.8), [
    "オイル温度は変圧器の「体温」。高温は絶縁材の劣化を早め、故障・停電リスクにつながる",
    "現状は経験則による閾値監視 → 超えた時点で対応する**事後対応**",
    "負荷変動や外部要因で温度の動きが複雑化し、経験では先を読みにくい",
    "検証の問い: **予測すると、運用・保全判断がどれだけ良くなるか**",
    ("評価の物差しは精度（±何℃）だけでなく、**何時間前に・どれだけ当たって・どれだけ空振るか**を"
     "現行の判断と比べる"),
], size=15, spacing=10)
bx, bw = Inches(7.4), Inches(5.3)
box(s, bx, Inches(1.95), bw, Inches(1.2), "現状: 閾値監視\n超えてから気づく → 慌てて対処", fill=GRAY)
box(s, bx + bw // 2 - Inches(0.3), Inches(3.25), Inches(0.6), Inches(0.45), "",
    fill=RGBColor(0xD0, 0xD5, 0xDD), shape=MSO_SHAPE.DOWN_ARROW)
box(s, bx, Inches(3.8), bw, Inches(1.2), "本 PoC: 予測で先回り\n超える前に知らせる → 準備して対処")
box(s, bx + bw // 2 - Inches(0.3), Inches(5.1), Inches(0.6), Inches(0.45), "",
    fill=RGBColor(0xD0, 0xD5, 0xDD), shape=MSO_SHAPE.DOWN_ARROW)
box(s, bx, Inches(5.65), bw, Inches(1.1), "評価: 現行の判断と比べて\n何時間前に・どれだけ当たり・どれだけ空振るか",
    fill=LIGHT, color=NAVY)

# 4. 前提と仮定
s = new_slide("前提と仮定",
              "実際の閾値と運用手順は非公開のため、以下の仮定を置いて評価した")
table(s, MARGIN, BODY_TOP, BODY_W, [
    ["#", "仮定", "理由"],
    ["1", "閾値 = 最初の1年の上位5%（ETTh1 35.2℃ / ETTh2 46.4℃）。**危険ラインではなく「いつもより熱い」注意ライン**",
     "実際の閾値が非公開。データ最高は約59℃で、一般的な油温の危険域（90〜100℃前後）より低い"],
    ["2", "警報後の対処: 1時間前 = 冷却の前倒し・負荷の切替・現場確認／前日 = 負荷配分の計画・人員手配・作業の延期",
     "一般的な変圧器運用から想定"],
    ["3", "前日の判定は **18時** に出す", "夏の日最高温度は15〜17時に集中。当日のピーク後で、翌日計画に間に合う"],
    ["4", "見逃し:空振りの損失比 = 1時間前 9:1、前日 3:1 → 警報を出す確率の基準を **10% / 25%** に設定",
     "1時間前の空振りは冷却を早めに回す程度、前日の空振りは人員・作業調整が無駄になる"],
    ["5", "予測に使うのは予測時点までに観測済みの値だけ（未来の負荷は未知）", "実運用で得られる情報に揃える"],
], col_w=[0.4, 6, 5], size=12, row_h=Inches(0.8))

# 5. EDA①
s = new_slide("EDA ① 季節と1日のリズム",
              "オイル温度は季節で大きく上下し、閾値を超える高温は7〜8月に集中する",
              "outputs/tables/eda_02_monthly.csv")
picture(s, "eda_02_monthly", MARGIN, BODY_TOP, BODY_W, Inches(3.6))
text(s, MARGIN, Inches(5.5), BODY_W, Inches(1.4), [
    "月平均は冬と夏で ETTh1 約22℃、ETTh2 約30℃ の差。高温時間は7〜8月に集中（ETTh2 は4〜9月に分布）",
    "1日の中でも上下する（振れ幅の中央値 ETTh1 約5℃、ETTh2 約11℃）。夏の日最高は **15〜17時**",
], size=15)

# 6. EDA②
s = new_slide("EDA ② 温度は何で決まるか",
              "負荷だけでは温度を説明しきれない。直前の温度が最大の手がかりで、残りはデータに無い外部要因とみられる",
              "outputs/tables/eda_04_r2.csv, eda_05_load_corr.csv")
picture(s, "eda_04_r2", MARGIN, BODY_TOP, Inches(7.2), Inches(4.9))
text(s, Inches(8.1), BODY_TOP + Inches(0.1), Inches(4.7), Inches(4.9), [
    "温度のばらつきを説明できる割合（R²）",
    (1, "負荷のみ: ETTh1 **0.06** / ETTh2 **0.37**"),
    (1, "月（季節）のみ: 0.61 / 0.74"),
    (1, "1時間前の温度のみ: **0.99** / 0.99"),
    "**示唆1**: 1時間先は直前の温度の動きから高精度に読める",
    "**示唆2**: 翌日以降は負荷以外の要因（外気温など）が効いている → 予測の上限は「持っているデータ」で決まる",
], size=15, spacing=10)

# 7. EDA③
s = new_slide("EDA ③ データの注意点",
              "ETTh1 は2017年から温度水準が約10℃下がり高温が消えた。毎月31日のデータは埋め値だった",
              "outputs/tables/eda_08_year_over_year.csv, src/ettpoc/data.py")
picture(s, "eda_01_timeseries", MARGIN, BODY_TOP, Inches(7.4), Inches(5.0))
text(s, Inches(8.3), BODY_TOP + Inches(0.1), Inches(4.5), Inches(5.0), [
    "**ETTh1 の水準変化**: 7月平均 2016年 33.8℃ → 2017年 21.0℃。主な負荷も低下（11.9 → 7.4）→ 運用の変化とみられる",
    (1, "2017年7月以降は閾値超えなし → **警報の評価は ETTh2 で実施**"),
    (1, "温度の「水準」を覚えるモデルは外れる → 設計に反映（p.10）"),
    "**毎月31日（両変圧器・全14日）は全項目が1日中同じ値** → 欠測の埋め値と判断し、学習・評価の目的変数から除外",
], size=14, spacing=10)

# 8. アプローチ
s = new_slide("アプローチ",
              "現場の対処に合わせて2種類の警報を設計し、それぞれ現行の判断と比較した")
table(s, MARGIN, BODY_TOP, BODY_W, [
    ["", "1時間前の警報（即時対応）", "前日の高温日判定（翌日計画）"],
    ["出すもの", "1時間後に閾値を超える確率", "明日、閾値を超える時間帯があるかの確率"],
    ["想定する対処", "冷却の前倒し・負荷の切替・現場確認", "負荷配分の計画・人員手配・作業の延期"],
    ["比べる相手（現行の判断）", "今、閾値を超えていれば警報", "今日高温なら明日も高温と判断"],
    ["警報の基準", "見逃しを減らす（確率10%以上）", "空振りも抑える（確率25%以上）"],
], col_w=[2.2, 4.5, 4.5], size=14, row_h=Inches(0.55))
text(s, MARGIN, Inches(4.75), BODY_W, Inches(2.2), [
    "モデル: **LightGBM**（勾配ブースティング木）。表形式の特徴量に強く少量データでも安定、予測の根拠（SHAP）も示せる",
    "入力: 過去の温度・負荷（直近1時間〜1週間の値と統計量）、予測する時刻・曜日",
    "比較相手: 「今の温度が続く」「前日の同時刻と同じ」「現行の判断」を常に並べ、**モデルの上積みだけ**を評価",
], size=15)

# 9. 工夫①
s = new_slide("工夫した点 ① 検証の設計",
              "季節の偏りと未来情報の混入を防ぐ検証にした")
text(s, MARGIN, BODY_TOP, Inches(5.8), Inches(5), [
    "**2か月 × 6期間のローリング検証**: 評価期間より前のデータだけで学習し、2017年7月〜2018年6月を順に評価",
    (1, "一般的な分け方（学習12か月 / 検証4か月 / テスト4か月）ではテストが冬だけになり、高温0件で評価できない"),
    "**未来の情報が混ざらないことを自動テストで保証**（予測時点より後を書き換えても入力が変わらない、など12件）",
    "**比較相手を必ず置く**: 単純な予測や現行の判断を超えた分だけを価値とみなす",
], size=15, spacing=10)
months = ["17/07", "17/09", "17/11", "18/01", "18/03", "18/05"]
gx, gy, gw = Inches(6.8), Inches(2.0), Inches(5.9)
unit = gw / 24  # 2016-07 〜 2018-06 の 24 か月
for m_idx, lab in [(0, "2016/07"), (12, "2017/07"), (24, "2018/07")]:
    text(s, gx + int(unit * m_idx) - Inches(0.4), gy - Inches(0.35), Inches(0.8), Inches(0.3),
         [lab], size=10, color=GRAY, bullet=False, align=PP_ALIGN.CENTER)
for i, m in enumerate(months):
    y = gy + i * Inches(0.62)
    train_m = 12 + 2 * i
    box(s, gx, y, int(unit * train_m), Inches(0.45), "学習", fill=RGBColor(0xC9, 0xD1, 0xD9),
        color=NAVY, size=11)
    box(s, gx + int(unit * train_m), y, int(unit * 2), Inches(0.45), "評価", fill=BLUE, size=10,
        tight=True)
    text(s, gx - Inches(0.75), y + Inches(0.05), Inches(0.7), Inches(0.35), [f"評価 {m}"],
         size=9, color=GRAY, bullet=False)
text(s, gx, gy + Inches(3.8), gw, Inches(0.8),
     ["評価期間に夏（7〜8月）と翌年の春〜初夏（5〜6月）が入り、季節ごとの当たり方も確認できる"],
     size=12, color=GRAY, bullet=False)

# 10. 工夫②
s = new_slide("工夫した点 ② 予測対象の設計",
              "年によって温度水準が変わるため、温度そのものではなく「今からの変化量」を予測する設計にした",
              "outputs/tables/ablation_target.csv")
picture(s, "report_02_design_ablation", MARGIN, BODY_TOP, Inches(7.6), Inches(4.0))
text(s, Inches(8.4), BODY_TOP + Inches(0.1), Inches(4.4), Inches(5), [
    "温度そのものを予測すると、過去の水準（2016年の暑い夏）に引きずられる",
    "変化量を予測し、過去の温度も「今との差」で入力 → 水準の変化に強くなった",
    (1, "ETTh1 24時間後: 2.45℃ → **1.85℃**"),
    (1, "ETTh2 1時間後: 0.53℃ → **0.39℃**"),
    "季節の特徴量はあえて使わない（年で水準が変わると逆効果）",
    "設定は1つに統一（ケースごとに良い方を選ぶと、評価データを見て選ぶことになり結果が甘くなる）",
], size=14, spacing=8)

# 11. 結果① 1h
s = new_slide("結果 ① 1時間前の警報",
              "1時間前の警報で、高温の始まりの3回に2回を先回りできる。的中率も現行より高い",
              "outputs/tables/summary_alert.csv, summary_mae.csv（ETTh2, 2017/07〜2018/06）")
table(s, MARGIN, BODY_TOP, Inches(5.6), [
    ["", "予測モデル", "現行の閾値監視"],
    ["高温の始まりを事前に予告", "**34 / 51回（67%）**", "0回"],
    ["高温の時間を警報できた割合", "**92%**", "87%"],
    ["警報が当たった割合", "**96%**", "87%"],
    ["空振り（時間）", "**15**", "51"],
    ["温度予測の誤差", "**±0.39℃**", "—"],
], col_w=[2.3, 2.0, 1.4], size=13, row_h=Inches(0.5), highlight_col=1)
text(s, MARGIN, Inches(5.0), Inches(5.6), Inches(1.9), [
    "冷却の前倒しや負荷の切替を「超える前に」終えられる",
    "現行の閾値監視は超えてから気づくため、始まりの予告は原理的に0",
], size=14)
picture(s, "model_03_example_h1", Inches(6.5), BODY_TOP, Inches(6.3), Inches(5.1))

# 12. 結果② 翌日
s = new_slide("結果 ② 前日の高温日判定",
              "前日18時の判定で高温日の78%を予告できた。基準を変えれば空振りとの兼ね合いを調整できる",
              "outputs/tables/summary_alert.csv, pred_daily.csv（ETTh2, 2017/07〜2018/06）")
picture(s, "model_04_example_daily", MARGIN, BODY_TOP, BODY_W, Inches(2.6))
table(s, MARGIN, Inches(4.5), Inches(6.6), [
    ["", "予測モデル（基準25%）", "現行の判断"],
    ["高温日を予告できた", "**39 / 50日（78%）**", "35日（70%）"],
    ["空振り", "22日", "16日"],
    ["確率の順位付け（PR-AUC）", "**0.83**", "0.52"],
], col_w=[2.4, 2.2, 2], size=13, row_h=Inches(0.48), highlight_col=1)
text(s, Inches(7.5), Inches(4.5), Inches(5.3), Inches(2.4), [
    "基準を50%に上げると: 予告34日・空振り12日（現行とほぼ同じ予告数で、空振りが少ない）",
    "**どちらに寄せるかは運用側の損失比で選べる**（付録 A1 の曲線上の点を選ぶ）",
], size=14, spacing=10)

# 13. 結果③ 24h 温度
s = new_slide("結果 ③ 24時間後の温度そのもの",
              "24時間後の「何時に何℃」は、今の温度が続くと考えた場合と同程度。翌日の温度はデータに無い要因で決まる",
              "outputs/tables/summary_mae.csv, shap_group_share.csv")
picture(s, "model_01_mae_by_horizon", MARGIN, BODY_TOP, Inches(7.4), Inches(5.1))
text(s, Inches(8.2), BODY_TOP + Inches(0.1), Inches(4.6), Inches(5), [
    "24時間後の誤差: ETTh1 1.85℃ / ETTh2 3.23℃（「今の温度が続く」は 1.76℃ / 3.16℃）",
    "1日の上下の波は捉えるが、「昨日より暑い日か」は読み切れない",
    "予測の根拠（SHAP）: 24時間後は負荷が手がかりの約4割。ただし使えるのは「今の負荷」だけ（付録 A3）",
    "→ 時刻単位の温度ではなく **日単位の判定（結果②）として使う**のが現実的",
], size=14, spacing=10)

# 14. 結果④ 汎化
s = new_slide("結果 ④ 他の変圧器への展開",
              "1時間後の予測は他の変圧器のモデルを流用できるが、24時間後は変圧器ごとの学習が必要",
              "outputs/tables/generalization.csv（2018/05〜06 で評価）")
table(s, MARGIN, BODY_TOP, Inches(7.2), [
    ["予測する変圧器", "予測の先", "自分のデータで学習", "他方のデータで学習"],
    ["ETTh1", "1時間後", "0.41℃", "0.50℃"],
    ["ETTh1", "24時間後", "1.63℃", "**2.67℃**"],
    ["ETTh2", "1時間後", "0.43℃", "0.77℃"],
    ["ETTh2", "24時間後", "3.50℃", "**4.29℃**"],
], col_w=[2, 1.6, 2, 2], size=14, row_h=Inches(0.55))
text(s, Inches(8.2), BODY_TOP + Inches(0.1), Inches(4.6), Inches(5), [
    "短期の温度の動き方は変圧器間で共通",
    "翌日の動きは機器・設置環境ごとに違う",
    "横展開は「**1時間前警報は共通モデルで早く始め、翌日判定は各機器のデータが溜まってから**」が現実的",
], size=15, spacing=12)

# 15. 限界
s = new_slide("現時点の限界",
              "結果は「夏1回分の学習・1台分の評価」に基づく。確率の扱いと閾値の妥当性は確認が必要",
              "outputs/figures/model_05_calibration.png")
text(s, MARGIN, BODY_TOP, BODY_W, Inches(5.2), [
    "**学習データに夏が1回（2016年）しかない**",
    (1, "確率の補正を試みたが、夏の確率を過小に潰したため不採用（付録 A2）"),
    (1, "翌日判定の確率はおおむね実際の割合と一致。1時間・24時間の確率は実際より控えめに出る（「20%」でも実際は5割前後超える）"),
    "**警報の評価は ETTh2 の1台分**（ETTh1 は2017年以降に高温なし）。高温日50日・高温の始まり51回と件数も限られる",
    "**閾値・対処内容・損失比は仮定**。実際の閾値（注意・危険）と運用手順で再評価が必要",
    "**外気温などの外部データが無い**ため、翌日以降の精度に上限がある",
    "毎月31日の埋め値のようなデータ品質の問題が、他にも残っている可能性がある",
], size=15, spacing=10)

# 16. 今後
s = new_slide("今後の改善方針",
              "次の段階では「1時間前警報の試験運用」と「気象データの追加」を並行して進めることを提案する")
table(s, MARGIN, BODY_TOP, BODY_W, [
    ["優先", "施策", "期待する効果"],
    ["1", "**1時間前警報の試験運用**（現行監視と並走し、警報と実際の対処を記録）",
     "実運用での的中率・対処の効果・現場の受け入れやすさを確認"],
    ["2", "**気象データ（外気温の実測・予報）の追加**", "翌日の温度・高温日判定の改善。負荷で説明できない部分の解消"],
    ["3", "**夏のデータの蓄積と確率の補正**", "「○○%」をそのまま判断に使える状態にする"],
    ["4", "実際の閾値・損失比の確認と再評価", "警報の基準を実務に合わせる"],
    ["5", "変圧器ごとの学習と監視（精度劣化の検知・再学習）", "複数台への展開"],
], col_w=[0.7, 6, 5], size=14, row_h=Inches(0.75))

# 付録
s = new_slide("付録 A1 警報の当たり方",
              "基準（確率）を動かしたときの的中率と予告率。現行の判断の点との位置関係でモデルの上積みが分かる",
              "outputs/figures/model_06_pr_curves.png（ETTh2）")
picture(s, "model_06_pr_curves", MARGIN, BODY_TOP, BODY_W, Inches(4.6))
text(s, MARGIN, Inches(6.45), BODY_W, Inches(0.5),
     ["24時間前（1時間単位）は現行の判断（赤点）が曲線の外にあり、時刻単位の警報としては現行を超えない → 日単位の判定を採用"],
     size=13, color=GRAY, bullet=False)

s = new_slide("付録 A2 確率の信頼性",
              "翌日判定の確率はおおむね信頼できるが、1時間・24時間の確率は実際より控えめに出る",
              "outputs/tables/calibration_ETTh2_*.csv")
picture(s, "model_05_calibration", MARGIN, BODY_TOP, BODY_W, Inches(4.6))
text(s, MARGIN, Inches(6.45), BODY_W, Inches(0.5),
     ["対角線より上 = 実際の方が多く超えている（確率が控えめ）。補正には夏のデータを複数年分ためる必要がある"],
     size=13, color=GRAY, bullet=False)

s = new_slide("付録 A3 予測の根拠（SHAP）",
              "24時間後の予測は両変圧器とも負荷が約4割を占める。ETTh2 の1時間後は直前の温度が中心",
              "outputs/tables/shap_group_share.csv（各変圧器の最終評価期間 2018/05〜06）")
picture(s, "model_07_shap_groups", MARGIN, BODY_TOP, BODY_W, Inches(3.6))
text(s, MARGIN, Inches(5.6), BODY_W, Inches(1.3), [
    "24時間後は負荷の寄与が約4割に増えるが、モデルが使えるのは「今の負荷」だけ。明日の負荷や天気が分かれば改善の余地がある",
], size=14)

s = new_slide("付録 A4 指標の定義・再現方法", "用語と再現手順")
text(s, MARGIN, BODY_TOP, BODY_W, Inches(5), [
    "**再現率（予告できた割合）**: 実際の高温（時間・日）のうち、事前に警報できた割合",
    "**適合率（的中率）**: 出した警報のうち、実際に高温だった割合",
    "**高温の始まりの予告**: 閾値を連続して超えた区間の最初の時刻を、1時間前に警報できたか",
    "**PR-AUC**: 基準を動かしたときの再現率-適合率曲線の下の面積（1が最高。確率の順位付けの良さ）",
    "**MAE**: 予測と実測の差の絶対値の平均（℃）",
    "**再現方法**: GitHub リポジトリの README（uv sync → uv run python scripts/run_all.py）。図表はすべてコードから生成",
    "**データ出典**: ETDataset（Zhou et al., AAAI 2021）https://github.com/zhouhaoyi/ETDataset（CC BY-ND 4.0）",
], size=15, spacing=10)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"saved {OUT} ({page} slides)")
