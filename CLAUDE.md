# CLAUDE.md — ett-oil-temp-poc

変圧器オイル温度（OT）予測 PoC。ML エンジニア選考課題として「クライアントから PoC を受託した」想定で取り組む。
このファイルが**実装方針の正本**。gstack の `/plan-ceo-review`（SELECTIVE モード）と `/plan-eng-review` を適用した結果をまとめている。

> ⚠️ **機密**: 課題資料 PDF は「許諾なく第三者開示禁止」。`docs/assignment/` に置き `.gitignore` 済み。
> 中身をコード・README・スライド・コミットメッセージに転記しない。リポジトリは提出時に Public 化するため、**履歴にも残さない**。

---

## 1. 問い（PoC のゴール）

クライアント（電力会社想定）の問い:

> オイル温度を将来予測することで、実際の運用・保全判断にどの程度価値を出せそうか？

現状は経験則による**単純な閾値監視**（事後対応型）。これを**予測に基づく予防保全**へ移行したい。
課題: 負荷変動・外部要因で温度変動が複雑化している。

### 提出物
1. 実装コード（この GitHub リポジトリ、提出時 Public）
2. クライアント向け PoC 報告スライド（PDF）— **「メッセージ & ボディ構成」**（各スライド＝結論1行＋根拠）。読み手は ML の知識あり、専門用語可

### 報告で必ず答える 5 点（スライドの骨格）
1. EDA から得た示唆
2. それを踏まえて妥当と考えたアプローチ
3. モデルを構築して分かったこと
4. 工夫した点・設計上の意思決定
5. 現時点の限界・課題と今後の改善方針

不明点は質問不可。**合理的な仮定を置き、仮定を明記する**（§6 仮定台帳）。

---

## 2. CEO レビュー結果（plan-ceo-review）

### 0A 前提の問い直し
- 本当の成果物は「精度の高いモデル」ではなく **「予測で何の判断がどれだけ良くなるか」の定量的な答え**。
  MAE が下がっても運用判断に結びつかなければ PoC として失敗。→ 評価を**判断単位（警報）**まで落とす。
- 何もしない場合 = 現行の閾値監視。これを**ベースラインの一つとして明示的に比較**する（「現行運用比で何時間早く気づけるか」）。

### 0C 理想状態
```
現状                          このPoC                               12ヶ月後の理想
閾値を超えてから対応  --->  1h/24h/168h 先の OT 予測 +        --->  外気温など追加データ込みで
（事後対応）                 「閾値超過の事前警報」の価値を定量化        複数変圧器に展開、警報を運用に組込み
                             変圧器間の汎化可否を検証                   （モニタリング・再学習込み）
```

### 0C-bis 採用アプローチ: **B（ビジネス起点）** ✅ ユーザー承認済み
| 案 | 内容 | 工数 | 完全性 |
|---|---|---|---|
| A 最小 | ベースライン + LightGBM、MAE/RMSE のみ | S | 6/10 |
| **B 採用** | ベースライン + LightGBM（direct 多ホライズン）+ 軽量 DL（DLinear）1 つ。予測を**閾値超過の事前警報**に変換し、リードタイム・誤報率で評価。分位点予測で区間を出す | M | 9/10 |
| C 理想 | B + 外部気象データ + SOTA DL 複数 + Streamlit デモ | L〜XL | 10/10 |

### 0F モード: **SELECTIVE** ✅ ／ ホライズン: **1h / 24h / 168h** ✅
- 1h = 即時対応、24h = 翌日の運用計画（負荷融通）、168h = 保全計画。ホライズンごとに「どこまで使えるか」の境界を示す。

### チェリーピック結果
| # | 提案 | 工数 | 判定 | 理由 |
|---|---|---|---|---|
| 1 | ローリング検証（複数時点・季節別の精度） | S | **ACCEPTED** | 単一分割だと季節の偏りで結論が揺らぐ |
| 2 | 説明性（SHAP） | S | **ACCEPTED** | 現場の納得感・物理的妥当性の確認 |
| 3 | 変圧器間の汎化（ETTh1⇄ETTh2） | S〜M | **ACCEPTED** | 横展開できるかが事業価値の核心 |
| 4 | 追加データ提案（説明できない誤差の定量化→次フェーズで集めるデータ） | S | DEFERRED → `TODOS.md` | |

---

## 3. アーキテクチャ（eng レビュー Section 1）

```
data/ETTh{1,2}.csv
      │  load_ett()            ← 型・欠損・重複・等間隔チェック（失敗時は例外で止める）
      ▼
  DataFrame (date index, 7 cols)
      │  make_features()       ← ラグ / 移動統計 / カレンダー（時・曜日・年内日の sin/cos）
      │                           ※ 未来情報を使わない。t 時点で既知の値のみ
      ▼
  splits.py                     ← (a) 標準分割 12/4/4 ヶ月（先行研究と比較可能）
      │                            (b) ローリングオリジン（季節別の精度）
      │                            スケーラは各 fold の train のみで fit
      ▼
  models/                       ← naive(persistence) / seasonal-naive(24h,168h) /
      │                            LightGBM(direct, ホライズン別, 分位点 0.1/0.5/0.9) / DLinear
      ▼
  evaluate.py                   ← 点予測: MAE・RMSE（°C, 元スケール）＋ 正規化 MSE/MAE（文献比較用）
      │                            区間: PICP（被覆率）・幅
      │                            警報: alerts.py で閾値超過イベント化 → 適合率・再現率・リードタイム
      ▼
  explain.py (SHAP)  /  plots.py
      ▼
outputs/figures/*.png, outputs/tables/*.csv   →  report/（スライド）が参照
```

### ディレクトリ
```
src/ettpoc/        data.py features.py splits.py alerts.py evaluate.py explain.py plots.py
src/ettpoc/models/ baselines.py lgbm.py dlinear.py
scripts/run_all.py   ← 1 コマンドで全実験 → outputs/ を再生成
notebooks/01_eda.ipynb  ← EDA（図は plots.py の関数を使い、スライドと同じ図を出す）
tests/             report/             tasks/<task>/{todo,review}.md   tasks/lessons.md
```

### 設計上の意思決定（スライド「工夫した点」の素材）
- **主データは ETTh1/ETTh2（1 時間粒度）**。1h/24h/168h = 1/24/168 ステップ。ETTm は 15 分粒度で同一期間・同一変圧器のため追加情報が少なく対象外。
- **direct 戦略（ホライズン別モデル）**: 再帰予測の誤差累積を避ける。LightGBM はホライズン 3 本 × 分位点 3 本。
- **LightGBM を主軸、DLinear を対照**: 1.7 万行規模では GBDT が強く、説明性（SHAP）も取れる。DL は「深層モデルで上積みがあるか」の確認役（innovation token を使いすぎない）。
- **評価は °C の元スケールが主**: クライアントが読めるのは「平均 ±何℃」。正規化指標は文献比較用の付録。
- **警報評価**: 予測を「ホライズン先で閾値超過するか」の判定に変換。現行の閾値監視（＝超えてから気づく）とのリードタイム差を示す。

---

## 4. 品質・テスト（eng レビュー Section 2–3）

### 最重要リスク: サイレントにスコアを盛る不具合
時系列 PoC で最悪なのは「エラーにならず、見かけの精度だけ良くなる」こと。以下は**テスト必須（CRITICAL）**。

### テスト計画（pytest、`uv run pytest`）
| 対象 | テスト | 種別 |
|---|---|---|
| data.load_ett | 列・型、欠損/重複/非等間隔で例外 | unit |
| features | **t 時点の特徴量が t より未来の値に依存しない**（未来値を書き換えても特徴量が不変） | unit ★CRITICAL |
| features | ラグ・ホライズンの off-by-one（target[t] = OT[t+h]） | unit ★CRITICAL |
| splits | train/val/test が時間順で重ならない、ギャップ（最大ラグ+ホライズン）を確保 | unit ★CRITICAL |
| splits | スケーラが train のみで fit される | unit ★CRITICAL |
| evaluate | MAE/RMSE/PICP を手計算値と照合、逆正規化後の値で計算 | unit |
| alerts | 既知の系列で適合率・再現率・リードタイムが期待値になる | unit |
| baselines | persistence が 1 ステップずらしと一致 | unit |
| run_all | データ先頭 2000 行・1 fold・少イテレーションで最後まで走り、成果物が出る | smoke |
| 結果 | 全モデルが naive 以上か / seed を変えても結論が変わらない（DLinear は 3 seed の平均±標準偏差） | 再現性チェック |

### 失敗モード台帳
| コードパス | 失敗 | 検知 | テスト | 見え方 |
|---|---|---|---|---|
| features | 未来リーク | 不変性テスト | あり | 放置すると**スライドに盛った数値**（CRITICAL） |
| splits | スケーラを全期間で fit | テスト | あり | 同上（CRITICAL） |
| evaluate | 正規化スケールのまま °C と表記 | テスト + 図の軸ラベル | あり | クライアントに誤った誤差を報告 |
| load_ett | CSV 差し替え・欠損 | 例外 | あり | 実行が止まる（明示的） |
| DLinear | 学習発散 / NaN loss | NaN 検知で例外 | smoke | 明示的に止まる |
| run_all | 乱数で結果が揺れる | seed 固定・seed 間ばらつきを表に記載 | 再現性チェック | 表に明記 |

---

## 5. 性能・再現性（eng Section 4 / CEO Section 7–9 の読み替え）
- 規模は小さい（1.7 万行 × 2）。CPU で全実験 数分〜十数分が目標。GPU 前提にしない。
- 再現性 = 運用時の「デプロイ」に相当: `uv.lock` 固定、seed 固定、`uv run python scripts/run_all.py` 一発で図表を再生成。
- スライドの数値・図は**すべて `outputs/` 由来**。手で数値を書き写さない（書き写すときは出典ファイル名を併記）。
- データライセンス: ETDataset は CC BY-ND 4.0（提出前に原リポジトリで再確認）。改変せず同梱し、README に出典を明記。

---

## 6. 仮定台帳（スライドの「前提」ページに載せる）
| # | 仮定 | 理由 |
|---|---|---|
| H1 | 予防保全の判断単位は「OT が閾値を超えるかどうか」 | 現行運用が閾値監視であるため |
| H2 | 閾値は実閾値が不明のため **学習期間の OT 上位 5%（P95）** を「高温イベント」と定義（感度分析で P90/P99 も併記） | ETT は匿名化され実閾値・機器仕様が非公開 |
| H3 | 予測時点で過去の負荷・OT はすべて観測済み。未来の負荷は未知 | 運用時に得られる情報だけで評価するため |
| H4 | ETTh1 と ETTh2 は別の変圧器（別地点） | 公開元の説明に基づく |

---

## 7. 対象外（NOT in scope）
- 外部気象データの取得（設置地点が非公開のため不可能。→ 追加データ提案として TODOS）
- ETTm1/ETTm2 の本格利用（同期間・同機器の高頻度版で追加情報が少ない）
- SOTA DL モデル群（Informer / PatchTST / iTransformer 等）の網羅比較 — 規模に対して過剰。DLinear で「DL の上積み有無」だけ確認
- Streamlit 等のデモ UI、本番運用（モニタリング・再学習パイプライン）→ スライドの「今後」で設計案として言及
- ハイパーパラメータの大規模探索（Optuna 等）— 小規模なグリッドに留める

## 8. 既存資産（What already exists）
- ETT の標準分割・評価設定（Informer 論文 / ETDataset リポジトリ）→ 標準分割として踏襲し、文献値と比較可能にする
- DLinear の公式実装は参照のみ。モデルは小さいため `models/dlinear.py` に自前実装（依存を増やさない）

---

## 9. 実装タスク（優先度 P1 = 提出に必須）
- [ ] T1 (P1) data/features/splits + CRITICAL テスト一式
- [ ] T2 (P1) EDA notebook（季節性・負荷との相関・ETTh1/h2 の差・自己相関）→ 示唆 3〜5 個に言語化
- [ ] T3 (P1) baselines（persistence / seasonal-naive / 現行閾値監視）
- [ ] T4 (P1) LightGBM direct × 3 ホライズン × 分位点
- [ ] T5 (P1) evaluate + alerts（点・区間・警報）
- [ ] T6 (P1) ローリング検証（季節別）
- [ ] T7 (P2) DLinear（3 seed）
- [ ] T8 (P2) SHAP
- [ ] T9 (P2) 汎化検証 ETTh1⇄ETTh2
- [ ] T10 (P1) `scripts/run_all.py` + smoke テスト
- [ ] T11 (P1) README（再現手順・データ出典・ライセンス）
- [ ] T12 (P1) 報告スライド PDF（メッセージ & ボディ構成）
- [ ] T13 (P1) 提出前チェック: 履歴に `docs/assignment/` が無いこと → Public 化 → URL 提出

並列化: T1 完了後、{T3–T6} / {T7} / {T2} は独立レーン（同一ファイルを触らないこと）。T8・T9 は T4 後。T12 は最後。

---

## 開発ルール
- Python 3.12 / uv。実行は `uv run ...`、依存追加は `uv add`。
- コマンド: `uv run pytest` / `uv run ruff check . && uv run ruff format .` / `uv run python scripts/run_all.py`
- 完了の定義: テスト緑 + `run_all.py` が通り図表が再生成されること。
- タスクごとに `tasks/<task>/todo.md`（着手前）と `review.md`（結果・検証）を残す。指摘は `tasks/lessons.md`。
- ユーザーへの確認（AskUserQuestion 等）は日本語で書く。

---

## 未決事項（実装中に判断が必要）
1. ~~提出期限~~ → **2026-12-09（水）提出** で確定
2. ~~スライドの作成手段~~ → **Google スライドで作成し、PDF で書き出して提出** で確定。図は `outputs/figures` から貼る
3. H2 の閾値定義（P95）でよいか — ユーザーが全体の流れを把握してから進め方とあわせて決める（保留中）

## GSTACK REVIEW REPORT
| Review | Runs | Status | Findings |
|---|---|---|---|
| plan-ceo-review (SELECTIVE) | 1 | DONE | アプローチB採用、追加3件採用・1件延期 |
| plan-eng-review | 1 | DONE | CRITICAL 4件（リーク・off-by-one・分割・スケーラ）→ テスト計画に反映 |

VERDICT: 実装着手可（T1 から）。outside voice（独立レビュー）は未実施。
未決: 閾値定義（暫定 P95）と進め方（ユーザーが流れを把握してから決定）
