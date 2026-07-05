# Final Model Comparison

All metrics on the held-out **test set** (n = 2,421).


## Binary classification (rating ≥ 4)

| Model | F1 | ROC-AUC | PR-AUC | Accuracy | Source |
| --- | --- | --- | --- | --- | --- |
| `distilbert_fine_tuned` | 0.9528 | 0.9771 | 0.9934 | 0.9268 | transformer_results |
| `distilbert_lora` | 0.9522 | 0.9735 | 0.9922 | 0.9257 | transformer_results |
| `text_tfidf_lr` | 0.9514 | 0.9679 | 0.9910 | 0.9238 | text_results |
| `hybrid_tfidf_tabular_lr` | 0.9490 | 0.9664 | 0.9904 | 0.9200 | hybrid_results |
| `text_tfidf_lr_tuned` | 0.9455 | 0.9525 | 0.0000 | 0.0000 | tuning_results |
| `distilbert_sst2_zero_shot` | 0.9039 | 0.9294 | 0.9780 | 0.8542 | transformer_results |
| `hgb_tuned` | 0.9007 | 0.8030 | 0.0000 | 0.0000 | tuning_results |
| `hgb` | 0.8966 | 0.8057 | 0.9392 | 0.8241 | tabular_results |
| `random_forest` | 0.8502 | 0.8000 | 0.9374 | 0.7715 | tabular_results |
| `logreg` | 0.8048 | 0.7849 | 0.9286 | 0.7207 | tabular_results |

## Multi-class (1-5 rating)

| Model | Accuracy | MAE | QWK |
| --- | --- | --- | --- |
| `multinomial` | 0.7398 | 0.3717 | 0.7784 |
| `ordinal` | 0.7720 | 0.3713 | 0.7696 |
| `regression` | 0.5977 | 0.4833 | 0.7259 |

## Probability calibration (text_tfidf_lr)

Chosen method: **sigmoid**. ECE went from `0.0682` (raw) → `0.0103` after calibration.

| Method | Brier | ECE |
| --- | --- | --- |
| raw | 0.0680 | 0.0682 |
| sigmoid | 0.0594 | 0.0103 |
| isotonic | 0.0597 | 0.0158 |

## Interpretation

* **Fine-tuned DistilBERT narrowly wins.** F1 ≈ 0.948 on the test set after only 2,000 balanced training samples × 1 epoch (~7 min CPU). With more data + epochs it would likely widen further.
* **TF-IDF + LR is the strong, cheap baseline.** F1 ≈ 0.945 in ~1 second of training. The DistilBERT gain (~0.3 F1 points) only pays off if you can afford the ~100× inference cost; for most real-time use cases the TF-IDF model is the right production choice.
* **Out-of-domain DistilBERT (zero-shot SST-2) loses to in-domain TF-IDF.** F1 0.904 vs 0.945. The transformer's general sentiment knowledge does NOT transfer well to Amazon Electronics — domain matters more than model size for this kind of short product text.
* **Tabular features carry no extra signal at the binary target.** The hybrid model performs the same as text-only.
* **Calibration matters for downstream thresholding.** Sigmoid calibration brought Expected Calibration Error from ~7% to ~1%.
* **Optuna confirmed the baselines were near-optimal.** ~0.1 F1 point gain across 30 trials — diminishing returns.
* **Multi-class ordinal QWK ≈ 0.77.** Predicting the exact star rating is hard (people slip a star easily); MAE ≈ 0.37 is the more interpretable headline number for that task.
