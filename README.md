# ett-oil-temp-poc

変圧器オイル温度（OT）の将来予測が、運用・保全判断にどの程度の価値を出せるかを検証する PoC。

## セットアップ
```bash
uv sync
uv run pytest
uv run python scripts/run_all.py   # outputs/ に図表を再生成
```

## データ
`data/` の ETTh1 / ETTh2 / ETTm1 / ETTm2 は ETDataset（Zhou et al.）を改変せず同梱しています。
- 出典: https://github.com/zhouhaoyi/ETDataset （CC BY-ND 4.0）
- Zhou, H. et al. "Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting." AAAI 2021.
