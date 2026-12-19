"""FastAPI unit and integration tests using a lightweight mock ONNX predictor (CI-safe)."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from banking77.api.inference import IntentPredictor
from banking77.api.main import _ensure_model_present, create_app


class _DummySession:
    """Minimal mock mimicking onnxruntime.InferenceSession for offline CI tests."""

    def get_inputs(self) -> list[object]:
        class _Inp:
            def __init__(self, name: str) -> None:
                self.name = name

        return [_Inp("input_ids"), _Inp("attention_mask")]

    def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        batch_size = feed["input_ids"].shape[0]
        logits = np.zeros((batch_size, 4), dtype=np.float32)
        for i in range(batch_size):
            # Deterministic logits driven by token count so occlusion produces non-zero deltas
            seq_sum = int(feed["input_ids"][i].sum())
            logits[i, seq_sum % 4] = 4.0
            logits[i, (seq_sum + 1) % 4] = 1.5
        return [logits]


class _DummyTokenizer:
    """Simple whitespace-length deterministic tokenizer for CI tests."""

    def __call__(
        self,
        texts: list[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 64,
        return_tensors: str = "np",
    ) -> dict[str, np.ndarray]:
        rows = []
        for t in texts:
            words = t.strip().split()[:max_length]
            # Map each word to deterministic positive integer
            ids = [sum(ord(ch) for ch in w) % 100 + 1 for w in words] or [1]
            rows.append(ids)
        width = max(len(r) for r in rows)
        input_ids = np.zeros((len(rows), width), dtype=np.int64)
        attention_mask = np.zeros((len(rows), width), dtype=np.int64)
        for i, r in enumerate(rows):
            input_ids[i, : len(r)] = r
            attention_mask[i, : len(r)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _build_test_client() -> TestClient:
    id2label = {
        0: "card_arrival",
        1: "lost_or_stolen_card",
        2: "exchange_rate",
        3: "activate_my_card",
    }
    predictor = IntentPredictor(
        session=_DummySession(),  # type: ignore[arg-type]
        tokenizer=_DummyTokenizer(),
        id2label=id2label,
        model_dir="mock://onnx",
    )
    app = create_app(predictor=predictor)
    return TestClient(app)


def test_health_and_labels() -> None:
    client = _build_test_client()
    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["num_labels"] == 4

    lbls = client.get("/labels")
    assert lbls.status_code == 200
    assert len(lbls.json()["labels"]) == 4


def test_predict_determinism_and_schema() -> None:
    client = _build_test_client()
    r1 = client.post("/predict", json={"text": "Where is my new debit card?"})
    r2 = client.post("/predict", json={"text": "Where is my new debit card?"})

    assert r1.status_code == 200
    assert r1.json()["label"] == r2.json()["label"]
    assert r1.json()["confidence"] == r2.json()["confidence"]
    assert len(r1.json()["top_3"]) == 3
    assert "latency_ms" in r1.json()


def test_validation_errors_and_batch_limits() -> None:
    client = _build_test_client()

    # Empty string -> 422
    assert client.post("/predict", json={"text": ""}).status_code == 422
    # Over 500 chars -> 422
    assert client.post("/predict", json={"text": "a" * 501}).status_code == 422
    # Batch > 32 -> 422
    assert client.post("/predict/batch", json={"texts": ["hello"] * 33}).status_code == 422

    # Valid batch
    batch_res = client.post("/predict/batch", json={"texts": ["lost my card", "check exchange rate"]})
    assert batch_res.status_code == 200
    assert len(batch_res.json()["predictions"]) == 2


def test_explain_endpoint_and_missing_model_503() -> None:
    client = _build_test_client()
    exp = client.post("/explain", json={"text": "I lost my debit card yesterday"})
    assert exp.status_code == 200
    data = exp.json()
    assert len(data["top_words"]) == 5
    assert "importance" in data["top_words"][0]

    # Missing model returns 503 Service Unavailable
    unloaded_app = create_app(predictor=None)
    unloaded_app.state.predictor = None
    unloaded_app.state.model_dir = "missing"
    with TestClient(unloaded_app) as unloaded_client:
        unloaded_client.app.state.predictor = None
        assert unloaded_client.post("/predict", json={"text": "hello"}).status_code == 503


def test_ensure_model_present_download_skip_and_zip_slip(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("model_quantized.onnx", b"fake-onnx")
        zf.writestr("config.json", b"{}")

    def _fake_download(_url: str, dest: str | Path) -> tuple[str, None]:
        shutil.copyfile(good_zip, dest)
        return (str(dest), None)

    with patch("banking77.api.main.urllib.request.urlretrieve", side_effect=_fake_download) as mock_dl:
        _ensure_model_present(str(model_dir), model_url="https://example.com/model.zip")
        assert mock_dl.call_count == 1
        assert (model_dir / "model_quantized.onnx").is_file()
        assert (model_dir / "config.json").is_file()

        # Second call sees existing .onnx and skips downloading
        _ensure_model_present(str(model_dir), model_url="https://example.com/model.zip")
        assert mock_dl.call_count == 1

    # Reject zip-slip traversal entries
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", b"boom")

    def _fake_bad_download(_url: str, dest: str | Path) -> tuple[str, None]:
        shutil.copyfile(bad_zip, dest)
        return (str(dest), None)

    with (
        patch("banking77.api.main.urllib.request.urlretrieve", side_effect=_fake_bad_download),
        pytest.raises(ValueError, match="unsafe path"),
    ):
        _ensure_model_present(str(tmp_path / "empty_models"), model_url="https://example.com/bad.zip")
