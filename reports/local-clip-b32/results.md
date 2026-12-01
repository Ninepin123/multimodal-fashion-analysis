# Multimodal fashion analysis — run `local-clip-b32`

Embedding model: `openai/clip-vit-base-patch32` · seed 42

## Dataset

- source: `ashraq/fashion-product-images-small` (split `train`)
- rows used: **44,072** of 44,072 raw (after dropping rows with missing key values and any `max_samples` sub-sampling)
- rows per split: `train` 30,849, `test` 8,815, `val` 4,408
- classes: `masterCategory` 7, `subCategory` 45, `articleType` 141, `baseColour` 46, `season` 4, `usage` 8, `gender` 5
- year range: 2007–2019
- median title length: 6.0 words

| column | missing (raw) | missing (after cleaning) |
|---|---:|---:|
| id | 0 | 0 |
| gender | 0 | 0 |
| masterCategory | 0 | 0 |
| subCategory | 0 | 0 |
| articleType | 0 | 0 |
| baseColour | 0 | 0 |
| season | 0 | 0 |
| usage | 0 | 0 |
| productDisplayName | 0 | 0 |

## Zero-shot classification (CLIP)

Prompting `openai/clip-vit-base-patch32` with `a photo of a {}, a type of fashion product.` over the 20 articleType classes, evaluated on the test split (6,623 rows).

| accuracy | macro-F1 |
|---:|---:|
| 0.8193 | 0.8248 |

## Classification — modality ablation

### articleType (20 classes; train 23,155 / val 3,312 / test 6,623)

| feature set | model | test accuracy | test macro-F1 |
|---|---|---:|---:|
| image | logistic_regression | 0.9289 | 0.9293 |
| text | logistic_regression | 0.9775 | 0.9764 |
| tabular | logistic_regression | 0.4492 | 0.3379 |
| image+text | logistic_regression | 0.9826 | 0.9817 |
| all | logistic_regression | 0.9816 | 0.9806 |
| all+fusion_mlp | late_fusion_mlp | 0.9849 | 0.9840 |

Best by validation macro-F1: **all+fusion_mlp**.

**Title-label leakage:** 29.9% of titles literally contain the label words (30.2% on the test split) — the text modality is partly reading the answer off the title.

### usage (4 classes; train 30,762 / val 4,395 / test 8,792)

| feature set | model | test accuracy | test macro-F1 |
|---|---|---:|---:|
| image | logistic_regression | 0.9056 | 0.8037 |
| text | logistic_regression | 0.9326 | 0.8637 |
| tabular | logistic_regression | 0.7880 | 0.3017 |
| image+text | logistic_regression | 0.9436 | 0.8894 |
| all | logistic_regression | 0.9455 | 0.8929 |
| all+fusion_mlp | late_fusion_mlp | 0.9540 | 0.9142 |

Best by validation macro-F1: **all+fusion_mlp**.

## Cross-modal retrieval

Same-item retrieval on the test split (8,815 rows) with `openai/clip-vit-base-patch32` embeddings.

| direction | Recall@1 | Recall@5 | Recall@10 | MRR | median rank |
|---|---:|---:|---:|---:|---:|
| text → image | 0.0746 | 0.2187 | 0.3158 | 0.1556 | 27.0 |
| image → text | 0.0768 | 0.2152 | 0.3082 | 0.1547 | 28.0 |

## Clustering (NMI / ARI vs catalogue labels)

Computed on a seeded subsample of 8,000 products (UMAP cosine, n_neighbors=15, min_dist=0.1).

| embedding | method | NMI masterCategory | ARI masterCategory | NMI articleType | ARI articleType |
|---|---|---:|---:|---:|---:|
| image | kmeans (k=7) | 0.6215 | 0.4098 | 0.5482 | 0.2581 |
| image | hdbscan (n_clusters=21) | 0.6011 | 0.3712 | 0.6979 | 0.3754 |
| text | kmeans (k=7) | 0.5172 | 0.3417 | 0.5577 | 0.3402 |
| text | hdbscan (n_clusters=17) | 0.6039 | 0.6326 | 0.5912 | 0.2279 |
| image+text | kmeans (k=7) | 0.6282 | 0.4559 | 0.6180 | 0.3518 |
| image+text | hdbscan (n_clusters=22) | 0.6076 | 0.4958 | 0.6964 | 0.3220 |

## Figures
- [masterCategory](figures/masterCategory.png)
- [articleType](figures/articleType.png)
- [gender](figures/gender.png)
- [season](figures/season.png)
- [usage](figures/usage.png)
- [baseColour](figures/baseColour.png)
- [year hist](figures/year_hist.png)
- [title length hist](figures/title_length_hist.png)
- [gender mastercategory heatmap](figures/gender_mastercategory_heatmap.png)
- [image grid](figures/image_grid.png)
- [ablation articleType](figures/ablation_articleType.png)
- [ablation usage](figures/ablation_usage.png)
- [fusion training articleType](figures/fusion_training_articleType.png)
- [fusion training usage](figures/fusion_training_usage.png)
- [confusion usage](figures/confusion_usage.png)
- [embedding map](figures/embedding_map.png)
- [free text queries](figures/free_text_queries.png)
- [interactive embedding map](embedding_map.html)
