"""報告スライド（PPTX）を生成する。Google ドライブで Google スライドに変換して PDF を書き出す。

    uv run python scripts/build_slides.py  → report/poc_report.pptx

形式: 1 スライド 1 メッセージ。左上に見出し、その下にリード文（キーメッセージ 1〜2 文）、
ボディはリード文を補完する図表。フォントは Arial、全ページにスライド番号と出典。
見出し・リード文・出典は scripts/report_content.py（資料骨子の正本）から読む。
"""

import sys
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_content as rc

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
OUT = ROOT / "report" / "poc_report.pptx"

FONT = "Arial"
NAVY = RGBColor(0x0B, 0x24, 0x4D)
BLUE = RGBColor(0x1F, 0x5F, 0xAD)
RED = RGBColor(0xC2, 0x3B, 0x22)
GRAY = RGBColor(0x6B, 0x72, 0x80)
LINE = RGBColor(0xC9, 0xD1, 0xD9)
LIGHT = RGBColor(0xF1, 0xF4, 0xF8)
PALE = RGBColor(0xE3, 0xEC, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

W, H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.5)
BODY_TOP = Inches(1.9)
BODY_BOTTOM = Inches(6.45)
BODY_H = BODY_BOTTOM - BODY_TOP
BODY_W = W - 2 * MARGIN

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]
page = 0
SLIDE = {s["id"]: s for s in rc.SLIDES}
REF_NO = {k: i + 1 for i, k in enumerate(rc.REFS)}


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


def text(
    slide, x, y, w, h, lines, size=15, color=NAVY, bullet=True, spacing=6, align=None, anchor=None
):
    """lines: 文字列 or (レベル, 文字列)。"""
    tf = slide.shapes.add_textbox(x, y, w, h).text_frame
    tf.word_wrap = True
    if anchor:
        tf.vertical_anchor = anchor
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


def table(
    slide, x, y, w, rows, col_w=None, size=12, row_h=None, highlight_col=None, center_cols=()
):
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
        tbl.rows[r].height = Inches(0.4) if r == 0 else row_h
        for c in range(nc):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight_col is not None and c == highlight_col:
                cell.fill.fore_color.rgb = PALE
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 else LIGHT
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            cell.text_frame.word_wrap = True
            if c in center_cols or r == 0:
                p.alignment = PP_ALIGN.CENTER
            _rich(p, str(rows[r][c]), size, color=WHITE if r == 0 else NAVY, bold=r == 0)
    return shape


def box(
    slide,
    x,
    y,
    w,
    h,
    label,
    fill=BLUE,
    color=WHITE,
    size=14,
    shape=MSO_SHAPE.RECTANGLE,
    tight=False,
    align=PP_ALIGN.CENTER,
    line=None,
):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
    tf = s.text_frame
    tf.word_wrap = not tight
    if tight:
        tf.margin_left = tf.margin_right = 0
    for i, ln in enumerate(label.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _rich(p, ln, size if i == 0 else size - 2, color=color, bold=i == 0)
    return s


def hline(slide, y, color=LINE, x0=MARGIN, x1=None, width=1.0):
    ln = slide.shapes.add_connector(1, x0, y, x1 or W - MARGIN, y)
    ln.line.color.rgb = color
    ln.line.width = Pt(width)


def ref_line(ids):
    return "　".join(f"[{REF_NO[i]}] {rc.REFS_SHORT[i]}" for i in ids)


def new_slide(sid):
    """見出し・リード文・出典を report_content から読み、共通の枠を描く。"""
    global page
    page += 1
    spec = SLIDE[sid]
    s = prs.slides.add_slide(BLANK)
    text(
        s,
        MARGIN,
        Inches(0.22),
        BODY_W,
        Inches(0.5),
        [spec["section"]],
        size=22,
        bullet=False,
        color=NAVY,
    ).paragraphs[0].runs[0].font.bold = True
    hline(s, Inches(0.8), color=NAVY, width=1.5)
    text(
        s,
        MARGIN,
        Inches(0.9),
        BODY_W,
        Inches(0.9),
        [spec["lead"]],
        size=17,
        bullet=False,
        color=NAVY,
        anchor=MSO_ANCHOR.TOP,
    )
    refs = spec.get("refs")
    if refs:
        text(
            s,
            MARGIN,
            Inches(6.5),
            BODY_W,
            Inches(0.5),
            ["出典: " + ref_line(refs) + f"（詳細は p.{len(rc.SLIDES)}）"],
            size=8,
            color=GRAY,
            bullet=False,
            spacing=0,
        )
    hline(s, Inches(7.05))
    text(
        s,
        W - MARGIN - Inches(1),
        Inches(7.08),
        Inches(1),
        Inches(0.3),
        [str(page)],
        size=10,
        color=GRAY,
        bullet=False,
        align=PP_ALIGN.RIGHT,
    )
    return s


def section_box(s, x, y, w, h, title, lines, size=13, title_fill=BLUE):
    box(s, x, y, w, Inches(0.45), title, fill=title_fill, size=14)
    b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y + Inches(0.45), w, h - Inches(0.45))
    b.fill.solid()
    b.fill.fore_color.rgb = LIGHT
    b.line.fill.background()
    text(
        s,
        x + Inches(0.08),
        y + Inches(0.55),
        w - Inches(0.16),
        h - Inches(0.6),
        lines,
        size=size,
        spacing=5,
    )


# ---------------- 表紙 ----------------
page += 1
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
text(
    s,
    Inches(0.8),
    Inches(0.5),
    Inches(8),
    Inches(0.5),
    [rc.COVER["client"]],
    size=16,
    color=WHITE,
    bullet=False,
).paragraphs[0].runs[0].font.bold = True
text(
    s,
    Inches(0.8),
    Inches(2.6),
    Inches(11.7),
    Inches(1.6),
    rc.COVER["title"],
    size=34,
    color=WHITE,
    bullet=False,
    spacing=2,
)
hline(s, Inches(4.35), color=WHITE, x0=Inches(0.8), x1=Inches(12.5))
text(
    s,
    Inches(0.8),
    Inches(4.45),
    Inches(7),
    Inches(0.5),
    [rc.COVER["subtitle"]],
    size=16,
    color=RGBColor(0xC9, 0xD6, 0xEA),
    bullet=False,
)
text(
    s,
    Inches(8.5),
    Inches(4.45),
    Inches(4),
    Inches(0.5),
    [rc.COVER["date"]],
    size=16,
    color=RGBColor(0xC9, 0xD6, 0xEA),
    bullet=False,
    align=PP_ALIGN.RIGHT,
)
text(
    s,
    W - MARGIN - Inches(1),
    Inches(7.08),
    Inches(1),
    Inches(0.3),
    ["1"],
    size=10,
    color=RGBColor(0xC9, 0xD6, 0xEA),
    bullet=False,
    align=PP_ALIGN.RIGHT,
)

# ---------------- 前提 ----------------
s = new_slide("premise")
table(
    s,
    MARGIN,
    BODY_TOP,
    BODY_W,
    [["#", "仮定", "理由"]] + [[str(i + 1), a, b] for i, (a, b) in enumerate(rc.PREMISES)],
    col_w=[0.35, 6.2, 5],
    size=11,
    row_h=Inches(0.6),
    center_cols=(0,),
)

# ---------------- サマリー ----------------
s = new_slide("summary")
box(s, MARGIN, BODY_TOP, BODY_W, Inches(0.75), rc.SUMMARY["top"], fill=NAVY, size=15)
cw = (BODY_W - Inches(0.3)) // 4
for i, (title, lines) in enumerate(rc.SUMMARY["cols"]):
    section_box(
        s,
        MARGIN + i * (cw + Inches(0.1)),
        BODY_TOP + Inches(0.9),
        cw,
        Inches(3.65),
        title,
        lines,
        size=12,
    )

# ---------------- 背景 ----------------
s = new_slide("background")
text(
    s,
    MARGIN,
    BODY_TOP,
    Inches(6.4),
    BODY_H,
    [
        f"オイル温度は変圧器の「体温」。絶縁紙の劣化速度は温度で決まり、巻線の最も熱い部分が約6℃上がるごとに2倍になる {rc.c('aging')}",
        "現状は経験則による閾値監視で、**超えた時点で対応する事後対応**",
        "負荷変動や外部要因で温度の動きが複雑化し、経験では先を読みにくい",
        f"設備の高経年化が進み、対策しない場合の設備リスク量は5年で約500億円増える見込み {rc.c('tepco')}",
        "評価の物差し：精度（±何℃）だけでなく、**何時間前に・どれだけ当たり・どれだけ空振るか**を現行の判断と比べる",
    ],
    size=14,
    spacing=10,
)
bx, bw = Inches(7.3), Inches(5.5)
box(s, bx, BODY_TOP, bw, Inches(1.1), "現状：閾値監視\n超えてから気づく → 慌てて対処", fill=GRAY)
box(
    s,
    bx + bw // 2 - Inches(0.3),
    BODY_TOP + Inches(1.2),
    Inches(0.6),
    Inches(0.4),
    "",
    fill=LINE,
    shape=MSO_SHAPE.DOWN_ARROW,
)
box(
    s,
    bx,
    BODY_TOP + Inches(1.7),
    bw,
    Inches(1.1),
    "本PoC：予測で先回り\n超える前に知らせる → 準備して対処",
)
box(
    s,
    bx + bw // 2 - Inches(0.3),
    BODY_TOP + Inches(2.9),
    Inches(0.6),
    Inches(0.4),
    "",
    fill=LINE,
    shape=MSO_SHAPE.DOWN_ARROW,
)
box(
    s,
    bx,
    BODY_TOP + Inches(3.4),
    bw,
    Inches(1.1),
    "評価：現行の判断と比べて\n何時間前に・どれだけ当たり・どれだけ空振るか",
    fill=LIGHT,
    color=NAVY,
)

# ---------------- イシューツリー ----------------
s = new_slide("issue_tree")
box(s, MARGIN, BODY_TOP, BODY_W, Inches(0.5), "CQ：" + rc.ISSUE_TREE_CQ, fill=NAVY, size=13)
rows = [["判断の時間軸", "施策（イシュー）", *rc.ISSUE_EVAL_COLS, "採否", "根拠"]]
spans = []
for axis, items in rc.ISSUE_TREE:
    spans.append((len(rows), len(items)))
    for i, (q, ev, dec, why) in enumerate(items):
        rows.append([axis if i == 0 else "", q, *ev, dec, why])
shape = table(
    s,
    MARGIN,
    BODY_TOP + Inches(0.6),
    BODY_W,
    rows,
    col_w=[1.6, 4.9, 0.95, 0.6, 0.65, 0.7, 0.75, 2.9],
    size=10,
    row_h=Inches(0.47),
    center_cols=(2, 3, 4, 5, 6),
)
tbl = shape.table
for r0, n in spans:
    if n > 1:
        tbl.cell(r0, 0).merge(tbl.cell(r0 + n - 1, 0))
    tbl.cell(r0, 0).fill.fore_color.rgb = PALE
for r in range(1, len(rows)):
    if rows[r][6].startswith("採用"):
        for c in (1, 6):
            tbl.cell(r, c).fill.fore_color.rgb = PALE
            for run in tbl.cell(r, c).text_frame.paragraphs[0].runs:
                run.font.bold = True
text(
    s,
    MARGIN,
    Inches(6.15),
    BODY_W,
    Inches(0.3),
    ["◎ 十分 ○ 可 △ 条件付き × 不可。予測できるかは本PoCの検証結果（1週間先は事前検証）にもとづく"],
    size=9,
    color=GRAY,
    bullet=False,
)

# ---------------- EDA ----------------
s = new_slide("eda1")
picture(s, "eda_02_monthly", MARGIN, BODY_TOP, BODY_W, Inches(3.3))
text(
    s,
    MARGIN,
    BODY_TOP + Inches(3.4),
    BODY_W,
    Inches(1.1),
    [
        "月平均は冬と夏で ETTh1 約22℃、ETTh2 約30℃ の差。高温時間は7〜8月に集中（ETTh2 は4〜9月に分布）",
        "1日の振れ幅の中央値は ETTh1 約5℃、ETTh2 約11℃。夏の日最高は **15〜17時**",
    ],
    size=14,
)

s = new_slide("eda2")
picture(s, "eda_04_r2", MARGIN, BODY_TOP, Inches(7.0), BODY_H)
text(
    s,
    Inches(7.9),
    BODY_TOP,
    Inches(4.9),
    BODY_H,
    [
        "温度のばらつきを説明できる割合（R²）",
        (1, "負荷のみ：ETTh1 **0.06** ／ ETTh2 **0.37**"),
        (1, "月（季節）のみ：0.61 ／ 0.74"),
        (1, "1時間前の温度のみ：**0.99** ／ 0.99"),
        "**示唆1**：1時間先は直前の温度の動きから高い精度で読める",
        "**示唆2**：翌日以降は負荷以外の要因（外気温など）が効いている → 予測の上限は「持っているデータ」で決まる",
    ],
    size=14,
    spacing=10,
)

s = new_slide("eda3")
picture(s, "eda_01_timeseries", MARGIN, BODY_TOP, Inches(7.2), BODY_H)
text(
    s,
    Inches(8.0),
    BODY_TOP,
    Inches(4.8),
    BODY_H,
    [
        "**ETTh1 の水準変化**：7月平均 2016年 33.8℃ → 2017年 21.0℃。主な負荷も低下（11.9 → 7.4）→ 運用の変化とみられる",
        (1, "2017年7月以降は閾値超えなし → **警報の評価は ETTh2 で実施**"),
        (1, "温度の「水準」を覚えるモデルは外れる → 予測対象の設計に反映"),
        "**毎月31日（両変圧器・全14日）は全項目が1日中同じ値** → 欠測の埋め値と判断し、目的変数から除外",
    ],
    size=13,
    spacing=10,
)

# ---------------- アプローチ ----------------
s = new_slide("approach")
table(
    s,
    MARGIN,
    BODY_TOP,
    BODY_W,
    [
        ["", "1時間前の警報（即時対応）", "前日の高温日判定（翌日計画）"],
        ["出すもの", "1時間後に閾値を超える確率", "明日、閾値を超える時間帯があるかの確率"],
        [
            "想定する対処",
            "冷却の前倒し・負荷の切替・現場確認",
            "負荷配分の計画・人員手配・作業の延期",
        ],
        [
            "比べる相手",
            "現行（今超えていれば警報）＋単純ルール2種",
            "現行（今日高温なら明日も高温）",
        ],
        ["警報の基準", "見逃しを重く見る（確率10%以上）", "空振りも抑える（確率25%以上）"],
    ],
    col_w=[2.2, 4.5, 4.5],
    size=12,
    row_h=Inches(0.46),
)
text(
    s,
    MARGIN,
    BODY_TOP + Inches(2.5),
    BODY_W,
    Inches(2.1),
    [
        f"モデル：**LightGBM**（勾配ブースティング木 {rc.c('lgbm')}）。表形式の特徴量に強く、1.7万行規模でも安定。**SHAP {rc.c('shap')}** で予測の根拠を示せる",
        f"先行研究でも、データ駆動モデルは物理式（IEC）より油温の誤差が小さい（MAE 5.5℃ → 1.5℃）{rc.c('tembo')}",
        f"深層学習（Transformer 系 {rc.c('ett')}）は採用せず：単純な線形モデルに劣る例が報告されており {rc.c('dlinear')}、データ規模にも見合わない",
        "比較相手：「今の温度が続く」「前日の同時刻と同じ」「現行の判断」を常に並べ、**モデルの上積みだけ**を評価",
    ],
    size=13,
    spacing=8,
)

# ---------------- 工夫 ----------------
s = new_slide("design1")
text(
    s,
    MARGIN,
    BODY_TOP,
    Inches(5.8),
    BODY_H,
    [
        "**2か月 × 6期間のローリング検証**：評価期間より前のデータだけで学習し、2017年7月〜2018年6月を順に評価",
        (
            1,
            "一般的な分け方（学習12か月／検証4か月／テスト4か月）ではテストが冬だけになり、高温0件で評価できない",
        ),
        "**未来の情報が混ざらないことを自動テストで保証**（予測時点より後を書き換えても入力が変わらない、など12件）",
        "**比較相手を必ず置く**：単純な予測や現行の判断を超えた分だけを価値とみなす",
    ],
    size=14,
    spacing=10,
)
months = ["17/07", "17/09", "17/11", "18/01", "18/03", "18/05"]
gx, gy, gw = Inches(6.9), BODY_TOP + Inches(0.4), Inches(5.9)
unit = gw / 24  # 2016-07 〜 2018-06 の 24 か月
for m_idx, lab in [(0, "2016/07"), (12, "2017/07"), (24, "2018/07")]:
    text(
        s,
        gx + int(unit * m_idx) - Inches(0.4),
        gy - Inches(0.35),
        Inches(0.8),
        Inches(0.3),
        [lab],
        size=10,
        color=GRAY,
        bullet=False,
        align=PP_ALIGN.CENTER,
    )
for i, m in enumerate(months):
    y = gy + i * Inches(0.58)
    train_m = 12 + 2 * i
    box(s, gx, y, int(unit * train_m), Inches(0.42), "学習", fill=LINE, color=NAVY, size=11)
    box(
        s,
        gx + int(unit * train_m),
        y,
        int(unit * 2),
        Inches(0.42),
        "評価",
        fill=BLUE,
        size=10,
        tight=True,
    )
    text(
        s,
        gx - Inches(0.75),
        y + Inches(0.05),
        Inches(0.7),
        Inches(0.35),
        [f"評価 {m}"],
        size=9,
        color=GRAY,
        bullet=False,
    )
text(
    s,
    gx,
    gy + Inches(3.55),
    gw,
    Inches(0.6),
    ["評価期間に夏（7〜8月）と翌年の春〜初夏（5〜6月）が入り、季節ごとの当たり方も確認できる"],
    size=11,
    color=GRAY,
    bullet=False,
)

s = new_slide("design2")
picture(s, "report_02_design_ablation", MARGIN, BODY_TOP, Inches(7.6), BODY_H)
text(
    s,
    Inches(8.4),
    BODY_TOP,
    Inches(4.4),
    BODY_H,
    [
        "温度そのものを予測すると、過去の水準（2016年の暑い夏）に引きずられる",
        "変化量を予測し、過去の温度も「今との差」で入力 → 水準の変化に強くなった",
        (1, "ETTh1 24時間後：2.45℃ → **1.85℃**"),
        (1, "ETTh2 1時間後：0.53℃ → **0.39℃**"),
        "季節の特徴量はあえて使わない（年で水準が変わると逆効果）",
        "設定は1つに統一（ケースごとに良い方を選ぶと評価データを見て選ぶことになり、結果が甘くなる）",
    ],
    size=13,
    spacing=8,
)

# ---------------- 結果 ----------------
s = new_slide("result1")
table(
    s,
    MARGIN,
    BODY_TOP,
    BODY_W,
    [
        ["", "高温の始まりを予告（51回中）", "高温時間の警報率", "警報の的中率", "空振り（時間）"],
        ["予測モデル（基準10%）", "34回（67%）", "92%", "96%", "**15**"],
        ["予測モデル（基準1%）", "**39回（76%）**", "94%", "94%", "**25**"],
        ["単純ルール：上昇の延長", "39回（76%）", "95%", "91%", "36"],
        ["単純ルール：閾値−2℃かつ上昇中", "43回（84%）", "60%", "87%", "33"],
        ["現行の閾値監視", "0回", "87%", "87%", "51※"],
    ],
    col_w=[2.9, 2.6, 1.8, 1.6, 1.6],
    size=12,
    row_h=Inches(0.42),
    center_cols=(1, 2, 3, 4),
)
shape_rows = s.shapes[-1].table
for c in range(5):
    shape_rows.cell(2, c).fill.fore_color.rgb = PALE
text(
    s,
    MARGIN,
    BODY_TOP + Inches(2.65),
    BODY_W,
    Inches(1.9),
    [
        "上昇を延長する単純ルールでも始まりの**76%**を予告できる → **1時間前の予告はルールで今すぐ始められる**",
        "機械学習は同じ予告数（39回）で空振りを **36→25時間（約3割減）**。温度そのもの（±0.39℃）も示せる",
        "始まりの予告率の95%区間：予測モデル（基準10%）50〜81%、上昇の延長 65〜89%（週単位のブロックブートストラップ）",
        "※現行の空振りは高温が終わる直前の1時間で、運用上の空振りではない。ETTh2、2017年7月〜2018年6月で評価",
    ],
    size=12,
    spacing=6,
)

s = new_slide("result2")
picture(s, "model_04_example_daily", MARGIN, BODY_TOP, BODY_W, Inches(2.45))
table(
    s,
    MARGIN,
    BODY_TOP + Inches(2.55),
    Inches(6.8),
    [
        ["", "予測モデル（基準25%）", "現行の判断"],
        ["高温日を予告できた", "**39 / 50日（78%）**", "35日（70%）"],
        ["95%区間", "57〜92%", "50〜83%"],
        ["空振り", "22日", "16日"],
    ],
    col_w=[2.2, 2.6, 2.0],
    size=12,
    row_h=Inches(0.42),
    highlight_col=1,
    center_cols=(1, 2),
)
text(
    s,
    Inches(7.6),
    BODY_TOP + Inches(2.55),
    Inches(5.2),
    Inches(2.0),
    [
        "予告率の差は +8%、95%区間は **−4〜+22%** で0をまたぐ（週単位のブロックブートストラップ）",
        "基準を50%に上げると予告34日・空振り12日",
        "→ 気象予報を加え、試験運用で「確かに上回るか」を確かめる",
    ],
    size=12,
    spacing=8,
)

s = new_slide("result3")
picture(s, "model_01_mae_by_horizon", MARGIN, BODY_TOP, Inches(6.3), BODY_H)
text(
    s,
    Inches(7.1),
    BODY_TOP,
    Inches(5.7),
    Inches(1.9),
    [
        "24時間後の誤差：ETTh1 1.85℃／ETTh2 3.23℃（「今の温度が続く」は **1.76℃／3.16℃**）",
        "24時間前の始まりの予告：予測モデル 22%、現行の判断 **39%**",
        "→ 翌日は「何時に何℃」ではなく「明日は高温日か」の日単位で使う",
    ],
    size=12,
    spacing=8,
)
table(
    s,
    Inches(7.1),
    BODY_TOP + Inches(2.1),
    Inches(5.7),
    [
        ["参考：変圧器", "予測の先", "自分のデータで学習", "他方のデータで学習"],
        ["ETTh1", "1時間後", "0.41℃", "0.50℃"],
        ["ETTh1", "24時間後", "1.63℃", "2.67℃"],
        ["ETTh2", "1時間後", "0.42℃", "0.77℃"],
        ["ETTh2", "24時間後", "3.50℃", "4.29℃"],
    ],
    col_w=[1.3, 1.2, 1.6, 1.6],
    size=11,
    row_h=Inches(0.36),
    center_cols=(0, 1, 2, 3),
)
text(
    s,
    Inches(7.1),
    BODY_TOP + Inches(4.05),
    Inches(5.7),
    Inches(0.5),
    [
        "変圧器間の流用は2018年5〜6月で評価（他の結果と期間が異なる）。他方で学習すると誤差が増えるため、変圧器ごとに学習する"
    ],
    size=10,
    color=GRAY,
    bullet=False,
)

# ---------------- ビジネス ----------------
s = new_slide("bizmodel")
cw = (BODY_W - Inches(0.3)) // 3
for i, (title, lines) in enumerate(rc.BIZ_MODEL["cols"]):
    section_box(
        s, MARGIN + i * (cw + Inches(0.15)), BODY_TOP, cw, Inches(3.3), title, lines, size=12
    )
box(
    s,
    MARGIN,
    BODY_TOP + Inches(3.45),
    BODY_W,
    Inches(1.05),
    rc.BIZ_MODEL["flow"],
    fill=PALE,
    color=NAVY,
    size=13,
    align=PP_ALIGN.LEFT,
)

s = new_slide("fermi")
table(
    s,
    MARGIN,
    BODY_TOP,
    Inches(8.1),
    [["項目", "値", "根拠・前提"]] + rc.FERMI["rows"],
    col_w=[2.6, 1.4, 4.1],
    size=10,
    row_h=Inches(0.37),
    center_cols=(1,),
)
section_box(
    s,
    Inches(8.85),
    BODY_TOP,
    Inches(3.98),
    BODY_H,
    "試算の結果",
    rc.FERMI["result"],
    size=12,
    title_fill=NAVY,
)

s = new_slide("plan")
phases = rc.PLAN["phases"]
total_m = rc.PLAN["months"]
gx, gy, gw = MARGIN + Inches(2.6), BODY_TOP + Inches(0.35), Inches(5.0)
unit = gw / total_m
for m in range(0, total_m + 1, 3):
    text(
        s,
        gx + int(unit * m) - Inches(0.3),
        BODY_TOP,
        Inches(0.6),
        Inches(0.3),
        [f"{m}か月"],
        size=9,
        color=GRAY,
        bullet=False,
        align=PP_ALIGN.CENTER,
    )
for i, (name, start, dur, _) in enumerate(phases):
    y = gy + i * Inches(0.62)
    text(s, MARGIN, y, Inches(2.55), Inches(0.5), [name], size=11, bullet=False)
    box(s, gx + int(unit * start), y + Inches(0.05), int(unit * dur), Inches(0.4), "", fill=BLUE)
text(
    s,
    MARGIN,
    gy + len(phases) * Inches(0.62) + Inches(0.05),
    Inches(7.6),
    Inches(1.6),
    [f"**{n}**：{c}" for n, _, _, c in phases] + [f"**{rc.PLAN['gate']}**"],
    size=10,
    spacing=3,
)
table(
    s,
    Inches(8.35),
    BODY_TOP,
    Inches(4.48),
    [["項目", "金額", "算定"]] + rc.PLAN["cost"],
    col_w=[1.6, 1.0, 1.9],
    size=10,
    row_h=Inches(0.42),
    center_cols=(1,),
)

# ---------------- 限界 ----------------
s = new_slide("limits")
text(s, MARGIN, BODY_TOP, BODY_W, BODY_H, rc.SLIDE_LIMITS_BODY, size=14, spacing=10)

# ---------------- 付録 ----------------
for sid, fig, note in [
    (
        "appx_pr",
        "model_06_pr_curves",
        "24時間前（1時間単位）は現行の判断（赤点）が曲線の外にあり、時刻単位の警報としては現行を超えない → 日単位の判定を採用",
    ),
    (
        "appx_calib",
        "model_05_calibration",
        "対角線より上＝実際の方が多く超えている（確率が控えめ）。補正には夏のデータを複数年分ためる必要がある",
    ),
    (
        "appx_shap",
        "model_07_shap_groups",
        "24時間後は負荷の寄与が約4割に増えるが、モデルが使えるのは「今の負荷」だけ。明日の負荷や天気が分かれば改善の余地がある",
    ),
]:
    s = new_slide(sid)
    picture(s, fig, MARGIN, BODY_TOP, BODY_W, Inches(3.9))
    text(
        s,
        MARGIN,
        BODY_TOP + Inches(4.0),
        BODY_W,
        Inches(0.5),
        [note],
        size=12,
        color=GRAY,
        bullet=False,
    )

s = new_slide("references")
text(
    s,
    MARGIN,
    BODY_TOP,
    BODY_W,
    BODY_H,
    [f"[{REF_NO[k]}] {v}" for k, v in rc.REFS.items()],
    size=10,
    bullet=False,
    spacing=5,
)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"saved {OUT} ({page} slides)")
