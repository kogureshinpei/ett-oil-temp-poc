# 変圧器オイル温度予測 PoC

変圧器のオイル温度（OT）を予測して、**閾値を超える前に知らせる**ことが、運用・保全判断にどの程度役立つかを検証する PoC です。
公開データセット ETT（Electricity Transformer Temperature）を使っています。

- 報告スライド: `report/poc_report.pdf`（`scripts/build_slides.py` で生成）
- 資料骨子（イシューツリー・リード文・構成・中身・出典）: `report/outline.docx`（`scripts/build_outline.py` で生成）
- スライドと骨子の中身は `scripts/report_content.py` が正本です（同じ定義から両方を作るので食い違いません）

## 結論（ETTh2、2017年7月〜2018年6月で評価）

| 用途 | 予測モデル | 比較相手 |
|---|---|---|
| **1時間前の警報** | 高温の始まり51回のうち 34回（基準10%）〜39回（基準1%）を予告、空振り 15〜25時間 | 上昇を延長する単純ルール：39回・空振り36時間／閾値−2℃かつ上昇中：43回だが高温時間の40%を見逃す／現行の閾値監視：0回 |
| **前日の高温日判定**（18時に判定） | 高温日50日のうち 39日（78%、95%区間 57〜92%） | 今日高温なら明日も：35日（70%）。差の95%区間は −4〜+22% で未確定 |
| 24時間後の温度そのもの | 誤差 ±3.23℃ | 「今の温度が続く」±3.16℃ に及ばない |

- **1時間前の予告は単純ルールでも大半が取れる**。機械学習の上積みは、同じ予告数で空振りを約3割減らすこと（36→25時間）が中心です。
- そのため報告では「ルール予告を即日導入し、機械学習は3か月の試験運用で上積みを実測してから投資する」という条件付きの提案にしています。
- 負荷だけでは温度を説明しきれません（R² は ETTh1 0.06、ETTh2 0.37）。翌日以降の精度を上げる鍵は外気温などの外部データです。
- 区間は週単位のブロックブートストラップ（高温は熱波に固まるため）。閾値・警報後の対処・損失比は仮定です（スライドの「前提」）。

## 再現手順

```bash
uv sync                                  # Python 3.12 + 依存関係（uv.lock で固定）
uv run pytest                            # リーク防止などのテスト
uv run python scripts/eda.py             # EDA の図表
uv run python scripts/ablation_target.py # 設計判断の比較（約5分）
uv run python scripts/run_all.py         # 本実験（約5分）。--smoke で動作確認のみ
uv run python scripts/report_figures.py  # スライド用まとめ図
uv run python scripts/build_slides.py    # スライド（PPTX）
uv run python scripts/build_outline.py   # 資料骨子（Word）
```

図は `outputs/figures/`、数値は `outputs/tables/` に出力されます。スライドの数値はすべてここから取っています。

## 構成

```
data/                 ETT データ（改変なし）
src/ettpoc/
  data.py             読み込み・検証、埋め値の日（毎月31日）の検出
  features.py         特徴量（予測時点までの情報のみ）と目的変数
  splits.py           ローリング検証（2か月 × 6期間）
  daily.py            「明日は高温日か」の日単位データ（前日18時に判定）
  evaluate.py         誤差・警報の適合率/再現率・高温の始まりの予告率
  models/             ベースライン、LightGBM（変化量の回帰・超過確率の分類）
scripts/              eda / ablation_target / run_all / report_figures
tests/                未来の情報の混入、目的変数のずれ、分割の重なりなどのテスト
report/               スライド（PPTX / PDF）と資料骨子（Word）
```

## 主な設計判断

- **時系列のローリング検証**: よく使われる 12/4/4 か月の分け方ではテストが冬だけになり、高温を評価できないためです。
- **「今からの変化量」を予測**: ETTh1 は年によって温度水準が約10℃変わるため、水準を覚えるモデルは外れます（`outputs/tables/ablation_target.csv`）。
- **用途別の警報基準**: 1時間前は見逃しを重視して基準10%、前日判定は空振りも考慮して基準25%。確率は補正していないため、損失比を目安にした運用点です。
- **単純ルールとも比べる**: 「今超えていれば警報」だけでは始まりの予告が原理的に0%になるため、上昇の延長・2段階警報のルールを比較相手に加えています。
- **確率の補正は不採用**: 学習データに夏が1回しかなく、補正すると夏の確率を過小に見積もったためです。
- **毎月31日を目的変数から除外**: 両変圧器とも全項目が1日中同じ値で、欠測を埋めた値と判断しました。

## データ

`data/` の ETTh1 / ETTh2 / ETTm1 / ETTm2 は ETDataset を改変せずに同梱しています（本 PoC で使うのは ETTh1 / ETTh2）。

- 出典: https://github.com/zhouhaoyi/ETDataset （CC BY-ND 4.0）
- Zhou, H. et al. "Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting." AAAI 2021.
