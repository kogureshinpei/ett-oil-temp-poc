"""資料骨子（Word）を生成する。スライドと同じ scripts/report_content.py から作るので内容がずれない。

    uv run python scripts/build_outline.py  → report/outline.docx

構成: 目的 → イシューツリー → ストーリーライン → スライドごとの骨子（リード文・構成・中身）→ エビデンス
"""

import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_content as rc

OUT = Path(__file__).resolve().parents[1] / "report" / "outline.docx"
FONT = "Arial"
NAVY = RGBColor(0x0B, 0x24, 0x4D)

doc = Document()
for name in (
    "Normal",
    "Heading 1",
    "Heading 2",
    "Heading 3",
    "Title",
    "List Bullet",
    "List Bullet 2",
    "List Bullet 3",
    "List Number",
):
    st = doc.styles[name]
    st.font.name = FONT
    st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
    if name.startswith("Heading") or name == "Title":
        st.font.color.rgb = NAVY
doc.styles["Normal"].font.size = Pt(10.5)


def bullet(text, level=0):
    style = ["List Bullet", "List Bullet 2", "List Bullet 3"][level]
    p = doc.add_paragraph(style=style)
    for i, part in enumerate(text.split("**")):
        if part:
            p.add_run(part).bold = i % 2 == 1
    return p


def labeled(label, text, level=1):
    p = doc.add_paragraph(style=["List Bullet", "List Bullet 2", "List Bullet 3"][level - 1])
    p.add_run(f"{label}：").bold = True
    p.add_run(text.replace("**", ""))


slides = [s for s in rc.SLIDES]
ref_no = {k: i + 1 for i, k in enumerate(rc.REFS)}

doc.add_heading("資料骨子：" + rc.COVER["title"][0] + rc.COVER["title"][1], level=0)
doc.add_paragraph(f"{rc.COVER['client']}　／　{rc.COVER['date']}")

doc.add_heading("1. 資料の目的", level=1)
for line in rc.PURPOSE:
    bullet(line)

doc.add_heading("2. イシューツリー", level=1)
labeled("CQ（主論点）", rc.ISSUE_TREE_CQ)
labeled("結論", rc.ISSUE_TREE_ANSWER)
doc.add_paragraph(
    "サブ論点は「予測を使う判断の時間軸」（即時／翌日／中期／長期）で MECE に分け、"
    "各施策を 予測できるか・効果・コスト・即効性 で評価した。"
)
for axis, items in rc.ISSUE_TREE:
    bullet(f"**{axis}**：この時間軸の判断に予測を使うべきか？")
    for q, ev, dec, why in items:
        bullet(f"{q}　→ **{dec}**", 1)
        bullet(
            "／".join(f"{c}{e}" for c, e in zip(rc.ISSUE_EVAL_COLS, ev, strict=True))
            + f"（{why}）",
            2,
        )
for axis, items in rc.ISSUE_TREE_BIZ:
    bullet(f"**{axis}**")
    for q, a in items:
        bullet(q, 1)
        bullet(a, 2)

doc.add_heading("3. ストーリーライン（リード文の流れ）", level=1)
for i, s in enumerate(slides, 1):
    doc.add_paragraph(f"p.{i} {s['section']}：{s['lead']}", style="List Number")

doc.add_heading("4. スライドごとの骨子", level=1)
for i, s in enumerate(slides, 1):
    doc.add_heading(f"p.{i} {s['section']}", level=2)
    labeled("リード文", s["lead"])
    labeled("構成", s["kousei"])
    if s["nakami"]:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run("中身：").bold = True
        for line in s["nakami"]:
            bullet(line, 1)
    if s.get("refs"):
        labeled("出典", "、".join(f"[{ref_no[r]}]" for r in s["refs"]))

doc.add_heading("5. エビデンス（リサーチした出典）", level=1)
for k, v in rc.REFS.items():
    doc.add_paragraph(f"[{ref_no[k]}] {v}")

for t in doc.tables:
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(f"saved {OUT}")
