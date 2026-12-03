# setup: 結果

- uv で pandas / scikit-learn / lightgbm / statsmodels / torch / shap 等を導入し import 確認済み。
- データ確認: 4 ファイルとも欠損 0・重複 0・等間隔（h=1時間 / m=15分）、期間 2016-07-01〜2018-06-26。
  OT と負荷系列の相関は弱い（ETTh1 で最大 r=0.22、ETTh2 で最大 r=0.49）。
- 決定事項: SELECTIVE / アプローチB / ホライズン 1h・24h・168h / 追加: ローリング検証・SHAP・汎化検証。
- `git check-ignore` で docs/assignment/assignment.pdf が除外されることを確認。
