"""Send 5 example requests against the local FastAPI inference server."""

from __future__ import annotations

import json
import os
import urllib.request

BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

SAMPLES = [
    "My physical card still hasn't arrived after two weeks.",
    "Why was I charged an extra fee on my international ATM withdrawal?",
    "I lost my phone and someone might access my banking app.",
    "How do I activate my brand new contactless debit card?",
    "What is the current USD to EUR exchange rate?",
]


def main() -> None:
    print(f"Testing API at {BASE_URL}...\n")
    for idx, text in enumerate(SAMPLES, 1):
        req = urllib.request.Request(
            f"{BASE_URL}/predict",
            data=json.dumps({"text": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        print(
            f"{idx}. \"{text}\"\n"
            f"   -> label={payload['label']} (conf={payload['confidence']:.4f}, latency={payload['latency_ms']} ms)"
        )


if __name__ == "__main__":
    main()
