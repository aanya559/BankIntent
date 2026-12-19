# Error Analysis & Explainability (`distilbert_lr5e5_ep5_bs32`)

> Every number, example, and confusion pair below is read directly from `results/calibration.json`, `results/top_confusions.csv`, `results/transformer_per_class.csv`, `results/errors.csv`, and `results/explain/explanations_summary.json`.

---

## 1. Overall Test-Set Error & Calibration Summary
- **Held-out test set:** `3,080` examples (`40` per class across `77` intents)
- **Test accuracy / macro-F1:** `0.9208` / `0.9208` (`results/transformer_metrics.json`)
- **Total errors:** `244` / `3,080` (`7.92%` error rate)
- **Expected Calibration Error (ECE, 10 bins):** **`0.0173`** (`results/calibration.json`)
- **Mean confidence (correct vs wrong):** **`0.9407`** vs **`0.6616`**
- **High-confidence bin `[0.9, 1.0]`:** `2,539` predictions (`82.4%` of test set) at **`98.15%` accuracy** (avg confidence `0.9702`) — strong calibration means a confidence threshold can safely route ambiguous queries to human agents or a clarifying prompt.

---

## 2. Hardest vs Easiest Classes (`results/transformer_per_class.csv`)

### Lowest 5 Classes by F1
| Intent | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `topping_up_by_card` | `0.7949` | `0.7750` | **`0.7848`** | 40 |
| `declined_card_payment` | `0.7347` | `0.9000` | **`0.8090`** | 40 |
| `balance_not_updated_after_bank_transfer` | `0.8205` | `0.8000` | **`0.8101`** | 40 |
| `pending_transfer` | `0.8611` | `0.7750` | **`0.8158`** | 40 |
| `verify_my_identity` | `0.8095` | `0.8500` | **`0.8293`** | 40 |

### Perfect 1.0000 F1 Classes
- `apple_pay_or_google_pay` (`40/40`)
- `atm_support` (`40/40`)
- `passcode_forgotten` (`40/40`)

---

## 3. Top Confusion Pairs (`results/top_confusions.csv`)

| True Label | Predicted Label | Count | Underlying Cause |
|---|---|---:|---|
| `why_verify_identity` | `verify_my_identity` | 7 | Semantic overlap around identity verification (plus 3 reverse errors = 10 bidirectional) |
| `card_payment_not_recognised` | `compromised_card` | 5 | Unrecognised charges imply possible card fraud |
| `get_disposable_virtual_card` | `getting_virtual_card` | 5 | Near-synonymous virtual card acquisition intents |
| `fiat_currency_support` | `exchange_via_app` | 5 | Asking "Can I exchange currencies?" blurs support vs action |
| `card_delivery_estimate` | `card_arrival` | 4 | Bidirectional confusion (4 each way = 8 total) on ETA vs missing card |
| `pin_blocked` | `change_pin` | 4 | Queries like "reset/reactivate my PIN" overlap with PIN changes |
| `declined_transfer` | `declined_card_payment` | 4 | Generic "declined online" phrasing omits payment rail |
| `transfer_into_account` | `topping_up_by_card` | 4 | Colloquial "top up my card" mixes funding intents |

---

## 4. High-Confidence Error Patterns (`results/errors.csv`)
Inspecting the top misclassifications shows three distinct error modes:
1. **Genuinely Ambiguous User Queries:**
   - `"Where do I find the exchange rate?"` (`true=exchange_charge`, `pred=exchange_rate`, `conf=0.9839`) — label noise in the benchmark dataset itself.
   - `"My transfer is pending."` (`true=balance_not_updated_after_bank_transfer`, `pred=pending_transfer`, `conf=0.9813`) — query literally states `pending_transfer`.
   - `"When will I get my card?"` (`true=card_arrival`, `pred=card_delivery_estimate`, `conf=0.9523`) — both intents are plausible without context.
2. **Fine-Grained Payment-Rail Overlap:**
   - `"My card is just not working at this time."` (`true=virtual_card_not_working`, `pred=card_not_working`, `conf=0.9750`) — missing the word "virtual".
   - `"What are the fees for top-ups?"` (`true=top_up_by_bank_transfer_charge`, `pred=top_up_by_card_charge`, `conf=0.9702`) — unspecified funding method.
3. **Subword Fragility to Typos (`results/robustness.json`):**
   - Under 5% character-level typos (`char_typos_5pct`), DistilBERT macro-F1 dropped **`17.67` points** (`0.9208 -> 0.7441`), slightly steeper than TF-IDF's **`13.88`-point** drop (`0.8903 -> 0.7515`), because WordPiece fragments misspelled keywords into unfamiliar subword tokens.

---

## 5. SHAP Token-Attribution Evidence (`results/explain/explanations_summary.json`)
SHAP explanations saved in `results/explain/` (`.png`, `.html`, and JSON summaries) confirm sensible attribution on both correct and incorrect cases:
- **Correct:** `"I ordered a card but it has not arrived. Help please!"` → `card_arrival` (`0.8620`) driven by `card` (`+0.3697`), `arrived` (`+0.3375`), `not` (`+0.1427`).
- **Correct:** `"My card has not arrived yet."` → `card_arrival` (`0.9804`) driven by `card` (`+0.4680`), `arrived` (`+0.2224`), `yet` (`+0.2134`).
- **Error:** `"How long does a card delivery take?"` (`true=card_arrival`, `pred=card_delivery_estimate`, `0.9425`) driven by `long` (`+0.4292`), `delivery` (`+0.3072`), `take` (`+0.1377`) — the model follows clear ETA phrasing even where the gold label says `card_arrival`.
- **Error:** `"How do I know when my card will arrive?"` (`true=card_arrival`, `pred=card_delivery_estimate`, `0.8862`) driven by `arrive` (`+0.3041`), `will` (`+0.2318`), `when` (`+0.0647`).

---

## 6. Actionable Improvements
1. **Confidence-Gated Clarification:** Because the model is well-calibrated (`ECE=0.0173`), route predictions below `0.70` confidence (or where top-2 margin < `0.15`) to a disambiguating follow-up question (e.g., physical vs virtual card, bank transfer vs card top-up).
2. **Typo-Augmented Fine-Tuning:** Train with 5–10% random character-level noise or a fast pre-inference spell-checker to recover the `17.67`-point drop on `char_typos_5pct`.
3. **Label-Noise Review / Hierarchical Grouping:** Merge or co-supervise near-duplicate pairs (`card_arrival` / `card_delivery_estimate`, `why_verify_identity` / `verify_my_identity`) and audit ambiguous gold labels in `results/errors.csv`.
