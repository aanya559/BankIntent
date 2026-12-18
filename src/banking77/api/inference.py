"""ONNX Runtime inference engine with startup caching and leave-one-word-out explanation."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from banking77.utils import get_logger

logger = get_logger(__name__)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class IntentPredictor:
    """Loads ONNX model, tokenizer, and label map once and serves low-latency predictions."""

    def __init__(
        self,
        session: ort.InferenceSession,
        tokenizer: Any,
        id2label: dict[int, str],
        model_dir: str,
        max_len: int = 64,
    ) -> None:
        self.session = session
        self.tokenizer = tokenizer
        self.id2label = id2label
        self.model_dir = model_dir
        self.max_len = max_len
        self.input_names = {inp.name for inp in session.get_inputs()}

    @classmethod
    def from_model_dir(cls, model_dir: str | Path, max_len: int = 64) -> IntentPredictor:
        """Load ONNX session + tokenizer + config label mapping from disk."""
        path = Path(model_dir)
        if not path.exists():
            raise FileNotFoundError(f"MODEL_DIR does not exist: {path}")

        onnx_candidates = [
            path / "model.onnx",
            path / "model_quantized.onnx",
            path / "fp32" / "model.onnx",
            path / "int8" / "model_quantized.onnx",
        ]
        onnx_file = next((p for p in onnx_candidates if p.exists()), None)
        if onnx_file is None:
            raise FileNotFoundError(f"No .onnx file found inside {path}")

        asset_dir = onnx_file.parent
        config_path = asset_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"config.json missing in {asset_dir}")

        with config_path.open("r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        raw_id2label = cfg.get("id2label", {})
        id2label = {int(k): str(v) for k, v in raw_id2label.items()}

        tokenizer = AutoTokenizer.from_pretrained(asset_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("ORT_THREADS", "2"))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])

        logger.info("Loaded ONNX model from %s (%d labels)", onnx_file, len(id2label))
        return cls(
            session=session,
            tokenizer=tokenizer,
            id2label=id2label,
            model_dir=str(asset_dir),
            max_len=max_len,
        )

    def _predict_probs(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="np",
        )
        feed = {k: v.astype(np.int64) for k, v in enc.items() if k in self.input_names}
        logits = self.session.run(None, feed)[0]
        return _softmax(logits)

    def predict(self, texts: list[str]) -> list[dict[str, Any]]:
        """Predict top intent + top-3 probabilities + per-call latency for a batch of texts."""
        t0 = time.perf_counter()
        probs = self._predict_probs(texts)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        results: list[dict[str, Any]] = []
        for row in probs:
            top3_idx = np.argsort(row)[::-1][:3]
            top3 = [
                {
                    "label": self.id2label.get(int(idx), str(idx)),
                    "confidence": round(float(row[idx]), 4),
                }
                for idx in top3_idx
            ]
            results.append(
                {
                    "label": top3[0]["label"],
                    "confidence": top3[0]["confidence"],
                    "top_3": top3,
                    "latency_ms": elapsed_ms,
                }
            )
        return results

    def explain(self, text: str, top_k: int = 5) -> dict[str, Any]:
        """Leave-one-word-out occlusion explanation returning top-k contributing words."""
        t0 = time.perf_counter()
        base_probs = self._predict_probs([text])[0]
        pred_idx = int(np.argmax(base_probs))
        base_conf = float(base_probs[pred_idx])
        pred_label = self.id2label.get(pred_idx, str(pred_idx))

        words = text.split()
        contributions: list[dict[str, Any]] = []
        if len(words) > 1:
            occluded_texts = [" ".join(words[:i] + words[i + 1 :]) for i in range(len(words))]
            occluded_probs = self._predict_probs(occluded_texts)
            for i, word in enumerate(words):
                drop = base_conf - float(occluded_probs[i, pred_idx])
                contributions.append({"word": word, "importance": round(drop, 4)})
        elif len(words) == 1:
            contributions.append({"word": words[0], "importance": round(base_conf, 4)})

        contributions.sort(key=lambda item: abs(item["importance"]), reverse=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "label": pred_label,
            "confidence": round(base_conf, 4),
            "top_words": contributions[:top_k],
            "latency_ms": elapsed_ms,
        }
