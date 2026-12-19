# Baseline vs Fine-Tuned Transformer (Held-Out Test Set)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Train Time (s) | Latency (ms/sample) | Disk Size (MB) |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + logistic_regression (`C=10.0`) | 0.8899 | 0.8903 | 0.8903 | 14.41 | 0.0331 | 6.00 |
| distilbert-base-uncased (`distilbert_lr5e5_ep5_bs32`) | 0.9208 | 0.9208 | 0.9208 | 132.54 | 1.3362 | 256.56 |
