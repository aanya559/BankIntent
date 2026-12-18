"""Export best Transformer checkpoint to ONNX FP32 and apply dynamic INT8 quantization."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

from onnxruntime.quantization import QuantType, quantize_dynamic
from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer

from banking77.config import MODELS_DIR
from banking77.utils import get_logger, save_json

logger = get_logger(__name__)


def export_to_onnx_and_quantize(
    model_dir: Path = MODELS_DIR / "best_transformer",
    output_dir: Path = MODELS_DIR / "onnx",
) -> dict[str, Any]:
    """Export PyTorch Transformer to ONNX FP32 and create an INT8 dynamically quantized model."""
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Source checkpoint not found at {model_dir}. Complete Phase 4 first."
        )

    fp32_dir = output_dir / "fp32"
    int8_dir = output_dir / "int8"

    for d in (fp32_dir, int8_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    logger.info("Exporting %s to ONNX FP32 at %s...", model_dir, fp32_dir)
    ort_model = ORTModelForSequenceClassification.from_pretrained(model_dir, export=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    ort_model.save_pretrained(fp32_dir)
    tokenizer.save_pretrained(fp32_dir)

    # Copy config & tokenizer files to INT8 folder, then quantize model.onnx
    for item in fp32_dir.iterdir():
        if item.is_file() and item.suffix != ".onnx":
            shutil.copy2(item, int8_dir / item.name)

    fp32_onnx_path = fp32_dir / "model.onnx"
    int8_onnx_path = int8_dir / "model_quantized.onnx"
    logger.info("Applying dynamic INT8 quantization -> %s...", int8_onnx_path)
    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_onnx_path),
        weight_type=QuantType.QInt8,
    )

    fp32_size_mb = round(fp32_onnx_path.stat().st_size / (1024 * 1024), 3)
    int8_size_mb = round(int8_onnx_path.stat().st_size / (1024 * 1024), 3)

    manifest = {
        "source_model_dir": str(model_dir),
        "fp32_dir": str(fp32_dir),
        "fp32_onnx_file": str(fp32_onnx_path),
        "fp32_size_mb": fp32_size_mb,
        "int8_dir": str(int8_dir),
        "int8_onnx_file": str(int8_onnx_path),
        "int8_size_mb": int8_size_mb,
    }
    save_json(manifest, output_dir / "export_manifest.json")
    logger.info(
        "Export complete: FP32=%.2f MB, INT8=%.2f MB (%.1f%% reduction)",
        fp32_size_mb,
        int8_size_mb,
        (1.0 - int8_size_mb / max(fp32_size_mb, 1e-6)) * 100.0,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Transformer to ONNX FP32 and INT8.")
    parser.add_argument("--model-dir", default=str(MODELS_DIR / "best_transformer"))
    parser.add_argument("--output-dir", default=str(MODELS_DIR / "onnx"))
    args = parser.parse_args()
    export_to_onnx_and_quantize(Path(args.model_dir), Path(args.output_dir))


if __name__ == "__main__":
    main()
