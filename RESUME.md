# ICCV 推進計畫：執行交接（Step-0/1 完成，暫停點）

> 對應完整研究計畫 `local://structure-outlier-plan.md`（agent 本地，不在版控內）。
> 目標假說：**一致錯配把正解擠出候選池；讓支持錯解的點去找另一個實體，把正解找回來**。

- 倉庫：`1122-gggggg/structure_outlier`，本分支基於 `8e3c1ee`（未動任何凍結檔）。
- 另一台電腦（建議 Linux + NVIDIA GPU）照 §1 重建環境後，從 §3 繼續。

## 1．環境重建（另一台電腦）

```bash
git clone https://github.com/1122-gggggg/structure_outlier.git
cd structure_outlier
git checkout resume/step1-handoff   # 本文件所在分支
# Python 3.12 + CUDA torch（Windows 實測可用；Linux 同理）
uv python install 3.12
uv venv --python 3.12 ../venv312
uv pip install --python ../venv312/bin/python \
  numpy scipy scikit-learn matplotlib networkx
uv pip install --python ../venv312/bin/python \
  "https://download-r2.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl"
# Linux 改用對應的 cu128 manylinux wheel（同目錄索引頁找 cp312 版本）
# 公開資料（約 400MB）+ 雜湊自檢
../venv312/bin/python audit/get_lomatch.py
../venv312/bin/python audit/get_3dmatch.py
../venv312/bin/python -m pytest -q audit/test_audit.py audit/test_revised.py
../venv312/bin/python audit/indoor_tables.py projective --check-first
```

注意：

- Windows 簽出若 `core.autocrlf=true` 會把 LF 轉 CRLF，導致
  `audit/out/indoor_protocol.sha256` 五檔雜湊全錯。先
  `git config core.autocrlf false` 再簽出；Linux 預設即 LF，不受影響。
- `audit/indoor.py:prepare` 寫死 `device="cuda"`；本分支新腳本
  `audit/step1_top1.py:prepare` 已改為 device 參數（CPU/GPU 自適應）。
  凍結檔一律不動。
- `audit/out/indoor_protocol.sha256` 通過才可混用新舊結果；不過就停。

## 2．已完成（本機實測，RTX 3050 Ti + torch 2.11.0+cu128）

- [x] 基準核算：`1725 888 87 120 630 1028 159 106`，與計畫預期完全一致。
- [x] 凍結檢查：`pytest audit/test_audit.py audit/test_revised.py` → 23 passed, 1 skipped；
  `--check-first` 通過。
- [x] Step-1 oracle（CPU 即可，`audit/step1_pool_compare.py`）：
  A=`snapped[keep]`、B=`independent_bank`、AB 交錯後
  `choose(rot=3.0, trans=0.20)` 取 K=1/5/10/20，主看 K=20。

  | split | K=20 A | K=20 B | K=20 AB |
  |---|---:|---:|---:|
  | 3DLoMatch (n=1725) | 0.5652 | 0.5959 | **0.6284** |
  | 3DMatch (n=1279) | 0.9015 | 0.9085 | **0.9210** |

  low 的 B-vs-A rescue=159 / lost=106，與計畫中的 159/106 吻合；
  AB-vs-A rescue=131 / lost=22。K=1 時 AB==A（交錯首位即 A1，符合預期）。
- [x] 40 對抽樣（`audit/step1_sample40.py`，seed 20261214，最大餘數法按場景分配
  kitchen 8 / home1 3 / study 3 / hotel1 3 / home2 1 / hotel2 1 / hotel3 1 / lab 0；
  同場景最接近對稱 GT-overlap 配對、無重複使用）：overlap gap 中位數 0.0019、最大 0.0275。
- [x] 20 對誤差側寫（`audit/step1_error_profile.py`，只用姿態+GT）：
  **19/20 的 A 靜態勝者遠離真值（≥15° 或 ≥0.30m）且支持數 ≥ 0.5× GT**，
  勝者支持數常為 GT 的 10 倍（GT 支持僅 12–50）。屬高支持錯位，非垃圾候選。
- [x] Top-1 GPU 路徑 smoke（`--scene 0 --max-pairs 3`）通過；**全量 Top-1 已啟動後應要求暫停，
  無部分輸出，需重跑**（約 2 小時，見 §3）。

## 3．暫停後第一件事（約 2 小時 GPU）

```bash
../venv312/bin/python audit/step1_top1.py projective   # A/B/AB@20 verify + static_rarity Top-1
```

輸出 `audit/out/step1_top1.json`（彙總）+ `step1_top1_pairs.json`（逐對）。
判讀：AB 的 Top-1 是否 > A；救回/弄丟是否集中在抽樣確認的錯位型。
之後才做 40 對盲審圖包（`audit/step1_review_pack.py` 尚未寫，見 §4），
並發出雙人盲審（外部人力，數天）。

## 4．後續路徑（按原計畫順序，不跳步）

1. 盲審圖包：40 對匿名 `src.ply/tgt.ply`＋真值/勝者疊圖＋評分表，key 封存；
   人力判讀「離散重複 / 平面退化 / 未見重複 / 不確定」。**無清楚離散錯位就先停，不進大規模開發。**
2. Step-2 原型（獨立新檔，不動凍結版）：質心中心化→Top-1 對應→兩輪
   `extract_submodular_modes`（60/40 種子、top-10、refine budget 10），
   第二輪遮住 T₀ 周圍 4τ、只取 T₀ 內點同批來源點的重配對；τ=0.10m、評分體素 0.075m。
   對照：描述子第二近鄰、移除 T₀ 內點、全部 x 空間排除、SC² 原順序前 10、propose(many)。
   先決關卡：3DLoMatch 最高對照為固定對手，Oracle@20 與 Top-1 同增、留一場景仍為正。
3. Step-3 外部驗證：NSS `same_stage=true` 六棟、每棟 overlap [0.1,0.3)/[0.3,1] 各 16 對
   （SHA-256 排序，seed 350000/710000 規則），雙人盲審；不足 30 確認對或不足四棟只作先導。
4. Step-4：`controlled.py` sign_free 新版錨點/盲塔、生成器×選擇器交叉、RAM 轉移、信心診斷。
5. Step-5 決策門：外部確認重複組 Oracle@20 與 Top-1 同增、Top-1 留一棟仍正、
   錯實體比例降、配對普通組增益較小、3DMatch 退步 ≤1 個百分點。

## 5．本分支檔案

新增（可審）：`audit/step1_pool_compare.py`、`audit/step1_sample40.py`、
`audit/step1_error_profile.py`、`audit/step1_top1.py`、
`audit/out/step1_pool_compare.json`、`audit/out/step1_sample40.json`、
本文件。未提交：`audit/out/*_pairs.json`（大、可重算）、`data/`（ignore）、
`audit/out/step1_top1_smoke_s0.json`（smoke 殘留，已知，可刪）。
工作區另有 93 個僅換行/模式差異的 M 檔（內容與 HEAD 一致），**未提交、勿動**。
