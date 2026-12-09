# 変圧器オイル温度予測 PoC

変圧器のオイル温度（OT）を予測して、**閾値を超える前に知らせる**ことが、運用・保全判断にどの程度役立つかを検証する PoC です。
公開データセット ETT（Electricity Transformer Temperature）を使っています。

- 報告スライド: `report/poc_report.pdf`（`scripts/build_slides.py` で生成）
- 資料骨子（イシューツリー・リード文・構成・中身・出典）: `report/outline.docx`（`scripts/build_outline.py` で生成）
- スライドと骨子の中身は `scripts/report_content.py` が正本です（同じ定義から両方を作るので食い違いません）

## 結論（ETTh2、2017年7月〜2018年6月で評価）

| 用途 | 予測モデル | 現行の判断 |
|---|---|---|
| **1時間前の警報**（冷却の前倒し・負荷の切替） | 高温の始まりの **67%** を事前に予告、警報の的中率 **96%** | 0%（超えてから気づく）、的中率 87% |
| **前日の高温日判定**（翌日の負荷配分・人員手配） | 高温日の **78%** を前日18時に予告（PR-AUC 0.83） | 70%（今日高温なら明日も、PR-AUC 0.52） |
| 24時間後の温度そのもの | 誤差 ±3.2℃ | 「今の温度が続く」で ±3.2℃（同程度） |

- 負荷だけでは温度を説明しきれません（R² は ETTh1 0.06、ETTh2 0.37）。翌日以降の精度を上げる鍵は外気温などの外部データです。
- 閾値（最初の1年の上位5%）、警報後の対処、見逃しと誤報の損失比は仮定です。詳細はスライドの「前提と仮定」を参照してください。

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
- **用途別の警報基準**: 1時間前は見逃しを重視して基準10%、前日判定は空振りも考慮して基準25%にしています。
- **確率の補正は不採用**: 学習データに夏が1回しかなく、補正すると夏の確率を過小に見積もったためです。
- **毎月31日を目的変数から除外**: 両変圧器とも全項目が1日中同じ値で、欠測を埋めた値と判断しました。

## データ

`data/` の ETTh1 / ETTh2 / ETTm1 / ETTm2 は ETDataset を改変せずに同梱しています（本 PoC で使うのは ETTh1 / ETTh2）。

- 出典: https://github.com/zhouhaoyi/ETDataset （CC BY-ND 4.0）
- Zhou, H. et al. "Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting." AAAI 2021.
