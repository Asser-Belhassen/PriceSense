# Model Comparison Report

All metrics on the **held-out test set** (n = 9,811).

## Leaderboard

| model | f1 | precision | recall | roc_auc | pr_auc | accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| text_tfidf_lr | 0.9514 | 0.9699 | 0.9336 | 0.9679 | 0.9910 | 0.9238 |
| hybrid_tfidf_tabular_lr | 0.9490 | 0.9675 | 0.9311 | 0.9664 | 0.9904 | 0.9200 |
| hgb | 0.8966 | 0.8453 | 0.9546 | 0.8057 | 0.9392 | 0.8241 |
| random_forest | 0.8502 | 0.8930 | 0.8113 | 0.8000 | 0.9374 | 0.7715 |
| logreg | 0.8048 | 0.9116 | 0.7205 | 0.7849 | 0.9286 | 0.7207 |
| unknown | nan | nan | nan | nan | nan | nan |
| multinomial | nan | nan | nan | nan | nan | nan |
| ordinal | nan | nan | nan | nan | nan | nan |
| regression | nan | nan | nan | nan | nan | nan |
| distilbert_sst2_zero_shot | nan | nan | nan | nan | nan | nan |
| distilbert_fine_tuned | nan | nan | nan | nan | nan | nan |
| unknown | nan | nan | nan | nan | nan | nan |

## Winner: `text_tfidf_lr`

- Test F1: **0.9514**
- Test ROC-AUC: **0.9679**
- Test PR-AUC: **0.9910**
- Artifact: `data\models\text_tfidf_lr.joblib`
- Saved a copy to `data/models/best_model.joblib`

## Curves

![ROC + PR](model_curves.png)

## Interpretation

**The text alone beats the tabular features.** The TF-IDF + LR text model edges out the hybrid by 0.3 F1 points, and both crush HGB on the tabular features (F1 ≈ 0.90). This is the expected pattern for product reviews — the review wording carries far more sentiment signal than metadata like price or helpful_vote.

The hybrid model's failure to improve on text-only also means **the tabular columns don't carry orthogonal information** at the binary (positive vs not) target granularity. They might still matter for:
  * the multi-class 1-5 problem (more granular signal)
  * cold-start cases where text is short / missing
  * fairness audits (e.g. checking that the model isn't disproportionately weighting expensive products)
