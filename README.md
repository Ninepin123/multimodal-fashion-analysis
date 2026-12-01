# Multimodal Fashion Analysis 多模態時尚商品分析

> *One repo, three modalities: CLIP image/text embeddings, tabular attributes, and what each one is worth.*

[![CI](https://github.com/Ninepin123/multimodal-fashion-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Ninepin123/multimodal-fashion-analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## 重點成果

| | |
|---|---|
| 資料 | 44,072 件時尚商品，每件同時有**圖片、文字標題、表格屬性** |
| 零樣本分類 | CLIP 不看任何訓練資料，20 類商品類型分類準確率 **81.9%** |
| 模態消融 | 「用途」分類 macro-F1：只看圖片 0.804 → 只看文字 0.864 → **三模態晚期融合 0.914** |
| 資料洞察 | 量化出 **29.9%** 的商品標題直接寫出類別名稱，解釋了文字模態分數偏高的原因 |
| 檢索與分群 | 文字找圖 FAISS 檢索、UMAP 嵌入地圖、HDBSCAN 無監督分群（與細分類 NMI 0.70） |
| 硬體 | 純 CPU 約 40 分鐘跑完 44k 件全量分析；有 GPU 時影像嵌入只需幾分鐘 |

**我做了什麼**：設計完整的多模態分析管線（EDA → CLIP 共用嵌入 → 零樣本 → 模態消融 → 跨模態檢索 → 分群 → 報告），自寫帶「整個模態 dropout」的晚期融合 MLP，用驗證集選模型、測試集只做最終評估，並做了一個可以文字搜圖的 Streamlit 儀表板。

## 專案目標

對一個同時具有**商品圖片、文字標題與表格屬性**（gender、baseColour、season、year 等）的時尚型錄資料集，做一套完整的多模態資料分析專案：

1. **探索式資料分析（EDA）**：類別分布、年度趨勢、標題長度、屬性間的關聯與樣本圖片網格。
2. **共用嵌入空間**：用 CLIP（或 SigLIP）把每張圖片與每筆標題投影到同一個向量空間。
3. **零樣本分類**：不用任何訓練資料，直接用提示詞（prompt）做 articleType 分類。
4. **模態消融實驗（modality ablation）**：在 image / text / tabular / image+text / all 五種特徵組合上，比較羅吉斯回歸與晚期融合 MLP（late-fusion MLP）的分類表現，並量化「標題洩漏標籤」的程度。
5. **跨模態檢索**：文字找圖、圖找文字（Recall@k、MRR），以及自由文字查詢的檢索結果視覺化。
6. **分群與視覺化**：UMAP 二維投影、KMeans 與 HDBSCAN 分群，以 NMI / ARI 對照型錄標籤。
7. **互動式儀表板**：Streamlit 呈現所有圖表、嵌入空間地圖與文字搜圖。

整條管線的設計原則：**在 4 GB 顯卡的筆電上就能完整跑完**（只做推論與小型分類頭），往上可在 Kaggle / Colab T4（16 GB）換用更大的 CLIP-L/14。

## 架構

```mermaid
flowchart LR
    A["HF 資料集<br/>ashraq/fashion-product-images-small<br/>（圖片 + 標題 + 表格屬性）"] --> B["data<br/>清理、遺漏值處理、<br/>全體分層切分 7/1/2"]
    B --> C["eda<br/>分布圖、熱圖、樣本圖格"]
    B --> D["embed<br/>CLIP 影像/文字編碼器<br/>（bf16/fp16 推論）"]
    D --> E["image emb"]
    D --> F["text emb"]
    B --> G["tabular<br/>one-hot + 標準化"]
    E --> H["zero_shot<br/>提示詞分類"]
    E --> I["retrieval<br/>FAISS IndexFlatIP<br/>文字↔圖片檢索"]
    E --> J["cluster<br/>UMAP / KMeans / HDBSCAN"]
    E & F & G --> K["classify<br/>模態消融：LogisticRegression<br/>+ 晚期融合 MLP"]
    C & H & I & J & K --> L["report<br/>results.md + JSON 指標"]
    L --> M["app/dashboard.py<br/>Streamlit 儀表板"]
```

## 資料集

- [`ashraq/fashion-product-images-small`](https://huggingface.co/datasets/ashraq/fashion-product-images-small)（Hugging Face，split `train`，約 44,000 筆）。
- 欄位：`id`、`gender`、`masterCategory`、`subCategory`、`articleType`、`baseColour`、`season`、`year`、`usage`、`productDisplayName`、`image`（PIL）。
- 前處理：丟棄關鍵欄位有遺漏值的列、`year` 轉 int、保留 `row_idx`（指向 HF 資料集的位置，需要時才取圖）。
- **一份全域分層切分**（以 `masterCategory` 分層；train/val/test = 0.7/0.1/0.2，固定種子），兩個分類任務共用：
  - `articleType`：取前 `top_k` 個最頻繁類別（預設 20）。
  - `usage`：保留樣本數 ≥ `min_count` 的類別（預設 200）。

## 方法

| 步驟 | 做什麼 | 產出 |
|---|---|---|
| `eda` | 類別長條圖、年份/標題長度直方圖、gender×masterCategory 熱圖、樣本圖格 | `reports/<run>/figures/*.png`、`eda_summary.json` |
| `embed` | CLIP 影像與文字編碼器批次推論（CUDA 上 bf16/fp16、CPU 上 float32），L2 正規化後存 float16 | `data/embeddings/<model_slug>/{image,text,ids}.npy` |
| `zero_shot` | 提示詞 `a photo of a {label}, a type of fashion product.` 的零樣本 articleType 分類 | `zero_shot.json` |
| `classify` | 五種特徵組合 × 羅吉斯回歸 + 晚期融合 MLP（各模態線性投影 → 串接 → MLP，模態 dropout 0.1，以驗證集 macro-F1 早停） | `classification.json`、消融長條圖、混淆矩陣 |
| `retrieval` | 測試集上文字↔圖片互相檢索（Recall@1/5/10、MRR、中位排名）；對全部影像嵌入建 FAISS `IndexFlatIP` | `retrieval.json`、`data/index/<model_slug>.faiss`、`free_text_queries.png` |
| `cluster` | UMAP 二維投影（cosine）、KMeans 與 HDBSCAN，NMI/ARI 對照 masterCategory 與 articleType | `cluster_metrics.json`、`embedding_map.png/.html`、`umap_2d.csv` |
| `report` | 彙整所有 JSON 指標與圖表 | `results.md` |

所有結果的挑選（best model）都只看**驗證集** macro-F1，測試集只做最終評估。

## 儲存庫結構

```
multimodal-fashion-analysis/
├── app/
│   └── dashboard.py          # Streamlit 儀表板（EDA / 嵌入地圖 / 文字搜圖 / 結果表）
├── configs/
│   ├── smoke.yaml            # 冒煙測試：600 筆樣本，幾分鐘跑完
│   ├── local.yaml            # 本機完整跑（全部 44k 件；4 GB 顯卡或純 CPU 皆可）
│   └── kaggle.yaml           # Kaggle T4 16 GB，CLIP-L/14
├── notebooks/
│   └── kaggle_runner.ipynb   # Kaggle 一鍵執行筆記本
├── src/mmfashion/
│   ├── config.py             # dataclass + YAML 載入（未知鍵會報錯）
│   ├── data.py               # 載入、清理、分層切分、任務框
│   ├── eda.py                # 探索式分析圖表
│   ├── embed.py              # CLIP/SigLIP 批次嵌入
│   ├── zero_shot.py          # 零樣本分類
│   ├── features.py           # image/text/tabular/融合特徵矩陣
│   ├── classify.py           # 模態消融（LogisticRegression + 融合 MLP）
│   ├── metrics.py            # 純 numpy 的 Recall@k / MRR / 排名
│   ├── retrieval.py          # 跨模態檢索 + FAISS 索引
│   ├── cluster.py            # UMAP / KMeans / HDBSCAN
│   ├── report.py             # results.md 產生器
│   └── pipeline.py           # 端到端 orchestrator
├── tests/                    # pytest（離線、CPU、< 60 秒）
├── .github/workflows/ci.yml  # ruff + pytest
├── pyproject.toml
└── README.md
```

大型產物（`data/`、`outputs/`）不進版控；小型可提交的結果放在 `reports/<run_name>/`。

## 如何執行

### 事前需求

- Python ≥ 3.10（開發時使用 3.12）
- 有 CUDA 的 GPU 為選配：程式會自動偵測（CUDA 上自動選 bf16 / fp16，CPU 用 float32）
- 首次執行會從 Hugging Face 下載資料集與 CLIP 權重

### Windows（PowerShell + venv）

```powershell
git clone https://github.com/Ninepin123/multimodal-fashion-analysis.git
cd multimodal-fashion-analysis

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128   # 有 NVIDIA GPU 時；無 GPU 可省略
pip install -e ".[dev,app]"

# 快速冒煙測試（600 筆，幾分鐘）
python -m mmfashion.pipeline --config configs/smoke.yaml

# 本機完整跑（全部 44k 件；CPU 約 40 分鐘，有 GPU 更快）
python -m mmfashion.pipeline --config configs/local.yaml

# 也可以只跑其中幾步 / 強制重跑
python -m mmfashion.pipeline --config configs/smoke.yaml --steps data,eda,embed
python -m mmfashion.pipeline --config configs/local.yaml --force

# 測試與 lint
ruff check .
pytest -q

# 互動式儀表板
streamlit run app/dashboard.py
```

> 已安裝過套件時 `python -m mmfashion.pipeline ...` 可直接使用；若不想安裝，也可以用
> `$env:PYTHONPATH="src"; python -m mmfashion.pipeline --config configs/smoke.yaml`。

### Kaggle

1. 開一個新的 Kaggle Notebook，**啟用 GPU（T4 x2 或 P100）**。
2. 逐格執行 `notebooks/kaggle_runner.ipynb` 的內容（或直接上傳該筆記本）。
3. 跑完後 `reports/kaggle-clip-l14/results.md` 會顯示所有指標與圖表連結。

## 實驗結果

以下數字全部來自 `configs/local.yaml` 的實際執行（44,072 件商品、CLIP ViT-B/32、seed 42），完整報告見
[`reports/local-clip-b32/results.md`](reports/local-clip-b32/results.md)。整條管線在 20 執行緒 CPU 上跑完約 38 分鐘（其中 33 分鐘是影像嵌入；有 GPU 時這一步只要幾分鐘）。

### 重點發現

1. **融合確實有用，而且在「難」的任務上最明顯。** `usage`（Casual / Formal / Sports / Ethnic）只看圖片 macro-F1 0.804，只看標題 0.864，三種模態晚期融合後達 **0.914**。
2. **`articleType` 的文字分數偏高是有原因的。** 有 **29.9%** 的商品標題直接寫出類別名稱（例如 “Men Navy Blue *Shirt*”），文字模態等於部分在「讀答案」。專案把這個洩漏比例量化寫進報告，而不是只報一個漂亮的準確率。
3. **CLIP 零樣本就很強。** 不看任何訓練資料，只靠提示詞就在 20 類 articleType 上拿到 **81.9%** 準確率。
4. **純表格屬性（性別、顏色、季節、年份）幾乎無法判斷用途**（usage macro-F1 0.302），說明這個任務的資訊主要在影像與文字裡。

### 零樣本分類（CLIP，20 類 articleType，測試集 6,623 件）

| accuracy | macro-F1 |
|---:|---:|
| 0.8193 | 0.8248 |

### 模態消融（測試集）

**articleType**（20 類；train 23,155 / val 3,312 / test 6,623）

| 特徵組合 | 模型 | accuracy | macro-F1 |
|---|---|---:|---:|
| image | Logistic Regression | 0.9289 | 0.9293 |
| text | Logistic Regression | 0.9775 | 0.9764 |
| tabular | Logistic Regression | 0.4492 | 0.3379 |
| image + text | Logistic Regression | 0.9826 | 0.9817 |
| all | Logistic Regression | 0.9816 | 0.9806 |
| **all** | **Late-fusion MLP** | **0.9849** | **0.9840** |

**usage**（4 類；train 30,762 / val 4,395 / test 8,792）

| 特徵組合 | 模型 | accuracy | macro-F1 |
|---|---|---:|---:|
| image | Logistic Regression | 0.9056 | 0.8037 |
| text | Logistic Regression | 0.9326 | 0.8637 |
| tabular | Logistic Regression | 0.7880 | 0.3017 |
| image + text | Logistic Regression | 0.9436 | 0.8894 |
| all | Logistic Regression | 0.9455 | 0.8929 |
| **all** | **Late-fusion MLP** | **0.9540** | **0.9142** |

兩個任務的最佳模型都是以**驗證集** macro-F1 選出（晚期融合 MLP，約 24 萬參數，CPU 上一分鐘內訓練完成）。

![usage 模態消融](reports/local-clip-b32/figures/ablation_usage.png)

### 跨模態檢索（測試集 8,815 件，找回「同一件商品」）

| 方向 | Recall@1 | Recall@5 | Recall@10 | MRR | 中位排名 |
|---|---:|---:|---:|---:|---:|
| 文字 → 圖片 | 0.0746 | 0.2187 | 0.3158 | 0.1556 | 27 |
| 圖片 → 文字 | 0.0768 | 0.2152 | 0.3082 | 0.1547 | 28 |

這是很嚴格的設定：8,815 件商品裡有大量外觀幾乎一樣的同類商品（例如上百條藍色牛仔褲），只有找回**完全同一件**才算對。中位排名 27 代表正確商品通常排在前 0.3%。用自由文字查詢時，檢索結果在語意上相當準確：

![自由文字查詢](reports/local-clip-b32/figures/free_text_queries.png)

### 嵌入空間與分群（8,000 件抽樣，UMAP cosine）

![UMAP 嵌入地圖](reports/local-clip-b32/figures/embedding_map.png)

| 嵌入 | 方法 | NMI masterCategory | ARI masterCategory | NMI articleType | ARI articleType |
|---|---|---:|---:|---:|---:|
| image | KMeans (k=7) | 0.6215 | 0.4098 | 0.5482 | 0.2581 |
| image | HDBSCAN (21 群) | 0.6010 | 0.3713 | 0.6975 | 0.3753 |
| text | KMeans (k=7) | 0.5172 | 0.3417 | 0.5577 | 0.3402 |
| text | HDBSCAN (16 群) | 0.6369 | 0.7244 | 0.5632 | 0.1922 |
| image + text | KMeans (k=7) | 0.6282 | 0.4559 | 0.6180 | 0.3518 |
| image + text | HDBSCAN (22 群) | 0.6076 | 0.4958 | 0.6964 | 0.3220 |

在沒有任何標籤的情況下，影像嵌入自然分出鞋類、服飾、配件、個人保養等大類；HDBSCAN 自動找出的 21 群與細分類 articleType 的 NMI 達 0.70。互動版地圖（滑鼠停留可看商品標題）在
[`reports/local-clip-b32/embedding_map.html`](reports/local-clip-b32/embedding_map.html)。
