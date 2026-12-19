# Transformer Experiment Summary

All runs were compared strictly using **validation macro-F1** (`eval_macro_f1`). Test metrics are intentionally excluded from model selection.

| Rank | Run Name | Model | LR | Epochs | Batch Size | Best Val Macro-F1 | Best Val Acc | Train Time (s) | Hardware |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `distilbert_lr5e5_ep5_bs32` | `distilbert-base-uncased` | 5e-05 | 5 | 32 | **0.9192** | 0.9211 | 132.54 | Tesla T4 |
| 2 | `distilbert_lr5e5_ep4_bs16` | `distilbert-base-uncased` | 5e-05 | 4 | 16 | **0.9159** | 0.9191 | 146.00 | Tesla T4 |
| 3 | `distilbert_lr3e5_ep5_bs16` | `distilbert-base-uncased` | 3e-05 | 5 | 16 | **0.9079** | 0.9101 | 265.51 | Tesla T4 |
| 4 | `distilbert_lr5e5_ep3_bs32` | `distilbert-base-uncased` | 5e-05 | 3 | 32 | **0.8922** | 0.9031 | 71.29 | Tesla T4 |
| 5 | `bert_base_lr3e5_ep4_bs32` | `bert-base-uncased` | 3e-05 | 4 | 32 | **0.8833** | 0.8941 | 177.44 | Tesla T4 |
| 6 | `distilbert_lr2e5_ep5_bs32` | `distilbert-base-uncased` | 2e-05 | 5 | 32 | **0.8523** | 0.8741 | 112.00 | Tesla T4 |
| 7 | `distilbert_lr2e5_ep3_bs32` | `distilbert-base-uncased` | 2e-05 | 3 | 32 | **0.7129** | 0.7682 | 78.17 | Tesla T4 |

## Selected Best Model
- **Winner:** `distilbert_lr5e5_ep5_bs32` (`distilbert-base-uncased`)
- **Selection Criterion:** Highest validation macro-F1 = **0.9192**
- **Artifact Copied To:** `models/best_transformer/`
