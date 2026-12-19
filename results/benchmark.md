# CPU Inference Benchmark (PyTorch FP32 vs ONNX FP32 vs ONNX INT8)

- **CPU:** `Intel64 Family 6 Model 154 Stepping 4, GenuineIntel`
- **Threads:** `4` | **Warmup:** `50` | **Timed Batch-1 Runs:** `300`

| Variant | Size (MB) | Batch-1 p50 (ms) | Batch-1 p95 (ms) | Batch-1 Mean (ms) | Batch-32 (samples/s) | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pytorch_fp32` | 256.56 | 25.17 | 31.18 | 26.08 | 64.9 | 0.9208 | 0.9208 |
| `onnx_fp32` | 255.76 | 11.41 | 12.81 | 11.52 | 67.2 | 0.9208 | 0.9208 |
| `onnx_int8` | 64.32 | 4.96 | 6.00 | 5.01 | 182.2 | 0.9201 | 0.9202 |

- **INT8 Macro-F1 Drop vs ONNX FP32:** `0.060` percentage points
- **Recommended Serving Default:** `onnx_int8`
